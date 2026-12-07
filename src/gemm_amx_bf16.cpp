// nDNN : AMX BF16 GEMM (real tile kernel) -- oneDNN-style 32x32 tiling.
//
// Loop skeleton / C-in-tiles strategy: oneDNN jit_avx512_core_amx_gemm (bf16).
//   * block 32m x 32n; stream K in 32-bf16 (64B) windows.
//   * tiles, all cfg 16 rows x 64B:
//       tmm0 = A0 (m-rows m0+0..15), tmm1 = A1 (m-rows m0+16..31)
//       tmm2 = B0 (n-cols  n0+0..15), tmm3 = B1 (n-cols  n0+16..31)
//       tmm4..7 = (16m x 16n) f32 accumulators, kept in tiles across K.
//   * per k-window: 4 x tileloadd + 4 x tdpbf16ps.
//
// CRITICAL: GCC's _tile_loadd(dst, base, stride) loads `rows` tiles of `bytes`
// with INTER-ROW stride = `stride`. A rows in PA are K32*2 bytes apart, so the
// A tile loads MUST use stride = arow (K32*2), NOT 64 -- 64 only worked in the
// /tmp/amxprobe tests because those fed contiguous 16x64 buffers. B slabs are
// contiguous, so B loads use stride 64.
//
// B tiles are laid out as [k-pair][output-column][pair-lane].
//
// Contracts: PA from packa (K-padded rows, M-padded to multiple of 32 rows ->
// tail A blocks read in-bounds zero rows); PB from packb_amx_bf16 (per
// nblk32 x k32-window a 2048B slab containing two interleaved B tiles).
// C is row-major with ldc; out = alpha*acc + beta*C.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include "ndnn/amx.hpp"
#include "ndnn/gemm.hpp"

using ndnn::bf16;

namespace {

constexpr int SLAB_B = 2048;  // bytes per (nblk32, k32) B slab
constexpr int OFF_B1 = 1024;  // B1 (cols n0+16..31) offset inside the slab

inline int amx_pf_distance() {  // prefetch-ahead k-windows (0 = off)
    static const int pd = [] {
        const char *v = std::getenv("NDNN_AMX_PFDIST");
        return v ? std::atoi(v) : 4;
    }();
    return pd;
}

struct WorkerCfg {
    bool setup() const {
        if (!ok) return false;
        ndnn::amx::tileconfig_t tc = {};
        // Initialize entire structure to zero first (matching oneDNN pattern)
        std::memset(&tc, 0, sizeof(tc));
        tc.palette_id = 1;
        tc.startRow = 0;
        for (int i = 0; i < 8; ++i) {
            tc.colb[i] = 64;
            tc.rows[i] = 16;
        }
        ndnn::amx::configure(tc);
        return true;
    }
    bool ok = ndnn::amx::worker_ready();
};

inline WorkerCfg &worker_cfg() {
    static thread_local WorkerCfg cfg;
    return cfg;
}

bool hardware_check() {
    // nDNN now follows oneDNN's approach: only CPUID detection, no runtime test.
    // This matches oneDNN's mayiuse() behavior which only checks CPUID bits.
    // The environment variable is kept for backward compatibility but has no effect.
    static const bool skip_hwtest = [] {
        const char *v = std::getenv("NDNN_AMX_SKIP_HWTEST");
        return v && std::atoi(v) != 0;
    }();
    if (skip_hwtest) {
        fprintf(stderr, "ndnn: AMX hardware test skipped (NDNN_AMX_SKIP_HWTEST=1)\n");
    }

    // Only check if AMX worker configuration succeeded (CPUID-based detection)
    // No runtime instruction execution test (unlike original nDNN behavior)
    return worker_cfg().ok;
}

// 32 x 32 block: C[m0:m0+32][n0:n0+32] += A * B^T over K32.
inline void amx_block32(int m0, int n0, int M, int N, int Kh, const bf16 *PA, const bf16 *PB,
                        float *C, int ldc, float alpha, float beta) {
    const size_t arow = (size_t)Kh * 64;  // PA row stride (bytes), 64B multiple
    const uint8_t *a0 = (const uint8_t *)PA + (size_t)m0 * arow;
    const uint8_t *a1 = a0 + (size_t)16 * arow;
    const uint8_t *bbase = (const uint8_t *)PB + (size_t)(n0 >> 5) * ((size_t)Kh * SLAB_B);
    float *c0 = C + (size_t)m0 * ldc + n0;

    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);

    const int pd = amx_pf_distance();
    for (int ks = 0; ks < Kh; ++ks) {
        const uint8_t *kb = bbase + (size_t)ks * SLAB_B;
        const uint8_t *ka0 = a0 + (size_t)ks * 64;
        const uint8_t *ka1 = a1 + (size_t)ks * 64;
        if (pd > 0 && ks + pd < Kh) {
            const uint8_t *pn = bbase + (size_t)(ks + pd) * SLAB_B;
            __builtin_prefetch(pn, 0, 1);
            __builtin_prefetch(pn + 512, 0, 2);
            __builtin_prefetch(pn + 1024, 0, 1);
            __builtin_prefetch(pn + 1536, 0, 2);
            __builtin_prefetch(ka0 + (size_t)pd * 64, 0, 1);
            __builtin_prefetch(ka1 + (size_t)pd * 64, 0, 1);
        }
        _tile_loadd(0, ka0, (unsigned)arow);  // A0: 16 rows, arow apart
        _tile_loadd(1, ka1, (unsigned)arow);  // A1: 16 rows, arow apart (zero-padded M-tail)
        _tile_loadd(2, kb, 64u);              // B0: cols n0+0..15
        _tile_loadd(3, kb + OFF_B1, 64u);     // B1: cols n0+16..31
        // GCC intrinsic convention: dst FIRST -> acc += A x B. The historical
        // (A,B,C) call here put the dp result into the A/B tiles and left the
        // 4..7 accumulators at zero -- the exact all-zero-output symptom seen
        // on GNR-A0 boxes (while oneDNN passed on the same machine).
        _tile_dpbf16ps(4, 0, 2);   // C4 += A0 x B0
        _tile_dpbf16ps(5, 0, 3);   // C5 += A0 x B1
        _tile_dpbf16ps(6, 1, 2);   // C6 += A1 x B0
        _tile_dpbf16ps(7, 1, 3);   // C7 += A1 x B1
    }

    if (alpha == 1.0f && beta == 0.0f && (M & 31) == 0 && (N & 31) == 0) {
        _tile_stored(4, c0, ldc * 4u);
        _tile_stored(5, c0 + 16, ldc * 4u);
        _tile_stored(6, c0 + 16 * ldc, ldc * 4u);
        _tile_stored(7, c0 + 16 * ldc + 16, ldc * 4u);
        return;
    }

    // tail / alpha-beta path: pull accumulators out; masked into (M, N) only.
    alignas(64) float s0[16][16], s1[16][16], s2[16][16], s3[16][16];
    _tile_stored(4, s0, 64u);
    _tile_stored(5, s1, 64u);
    _tile_stored(6, s2, 64u);
    _tile_stored(7, s3, 64u);
    struct P {
        float (*s)[16];
        int r, c;
    } parts[4] = {{s0, 0, 0}, {s1, 0, 16}, {s2, 16, 0}, {s3, 16, 16}};
    const int mlim = M - m0, nlim = N - n0;  // rows/cols of this block inside C
    // oneDNN-style masked AVX512 merge (was fully scalar): one zmm op per
    // output row instead of 16 scalar FMAs.
    const __m512 av = _mm512_set1_ps(alpha), bv = _mm512_set1_ps(beta);
    const bool needs_beta = beta != 0.0f;
    const bool needs_alpha = alpha != 1.0f;
    for (const auto &p : parts) {
        const int ncols = (std::min)(16, nlim - p.c);
        if (ncols <= 0) continue;
        const __mmask16 nm = nlim - p.c >= 16 ? (__mmask16)0xFFFF
                                              : (__mmask16)((1u << ncols) - 1);
        for (int r = 0; r < 16 && p.r + r < mlim; ++r) {
            float *cd = c0 + (size_t)(p.r + r) * ldc + p.c;
            const __m512 sv = _mm512_load_ps(p.s[r]);
            if (!needs_alpha && !needs_beta) {
                _mm512_mask_storeu_ps(cd, nm, sv);
            } else if (!needs_beta) {
                _mm512_mask_storeu_ps(cd, nm, _mm512_mul_ps(av, sv));
            } else {
                // rows beyond M are out of bounds; r loop already bounded
                const __m512 cv = _mm512_maskz_loadu_ps(nm, cd);
                _mm512_mask_storeu_ps(cd, nm, _mm512_fmadd_ps(bv, cv, _mm512_mul_ps(av, sv)));
            }
        }
    }
}

}  // namespace

namespace ndnn {
bool amx_hw_ok_bf16() {
    static const bool ok = hardware_check();
    return ok;
}
}  // namespace ndnn

void amx_gemm_bf16(int M, int N, int K32, const bf16 *PA, const bf16 *PB, float *C, int ldc,
                   float alpha, float beta) {
    // Any thread that runs the kernel must have XTILEDATA configured. This is
    // a per-thread, one-time setup, so the main (non-TBB) thread simply pays
    // it directly; workers pay it per parallel region.
    worker_cfg();
    if (!worker_cfg().ok) {
        fprintf(stderr, "ndnn: AMX unavailable in this process; C left unchanged.\n");
        return;
    }
    const int Kh = K32 / 32;
    const int mblocks = ((M + 31) / 32), nblocks = ((N + 31) / 32);
    const int total = mblocks * nblocks;
    int mx = tbb::this_task_arena::max_concurrency();
    if (mx < 1) mx = 1;
    if (mx > 128) mx = 128;
    int threads = (std::min)(mx, total);
    tbb::task_arena arena(threads);
    arena.execute([&] {
        tbb::parallel_for(0, total, [&](int r) {
            if (worker_cfg().setup()) {
                const int mb = r % mblocks;  // m-stripe fast, n slow -> B-slab locality
                const int nb = r / mblocks;
                amx_block32(mb * 32, nb * 32, M, N, Kh, PA, PB, C, ldc, alpha, beta);
            }
        }, tbb::auto_partitioner());
    });
}
