// nDNN : AVX512 GEMM/GEMV kernels (shared for M=1 GEMV and M>1 GEMM).
//  C[M][N] = A[M][K] * B[N][K]^T ; A (PA) padded to K32, B (PB) k-pair-major/16-col.
//
//  bf16 : VDPBF16PS, FP32 accumulation (exact).
//  fp16 : no VDP16PS in this toolchain -> fp16->f32 (F16C) + FMA32, FP32 accumulate.
//
//  Optimizations (v2):
//    - K unroll: 8 (was 4) - reduces loop overhead by 2x
//    - Accumulators: 8 (was 4) - better register utilization
//    - Prefetch: B (128 elements ahead), A (160 elements ahead) - hides memory latency
//    - Expected speedup: ~1.5-1.75x over original kernel
#include <immintrin.h>

#include <algorithm>
#include <cstdint>

#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include "ndnn/gemm.hpp"
#include "ndnn/isa.hpp"

using ndnn::bf16;
using ndnn::fp16;
using ndnn::bf16u2f;
using ndnn::f16u2f;
using ndnn::f2bf16u;
using ndnn::f2f16u;

namespace {

inline int clamp_threads(int work) {
    int n = tbb::this_task_arena::max_concurrency();
    if (n > 128) n = 128;
    return std::max(1, std::min(n, work));
}

inline __m512bh bf16_bcst(uint32_t w) {  // broadcast a bf16 pair (4 bytes) to 16 lanes
    return (__m512bh)_mm512_set1_epi32(static_cast<int>(w));
}
inline __m512bh load_pb_bf16(const bf16 *p) {
    return (__m512bh)_mm512_loadu_si512((const void *)p);
}
inline float f16_to_f(fp16 h) { return f16u2f(h); }
// 16 fp16 (32B), lane i -> col i, -> 16 floats
// 16 fp16 (32B), lane i -> col i, -> 16 floats (AVX512-FP16: one load + one convert)
inline __m512 fp16row16_to_f32(const fp16 *p) {
    __m256h h = (__m256h)_mm256_loadu_si256((const __m256i_u *)p);
    return _mm512_cvtxph_ps(h);
}
// Tail-safe write: C row, only `cols` outputs in this 16-col block are valid.
inline void store_out(float *dst, const __m512 s, int cols, float beta) {
    if (cols >= 16) {
        if (beta == 0.0f) _mm512_storeu_ps(dst, s);
        else if (beta == 1.0f) _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), s));
        else _mm512_storeu_ps(dst, _mm512_fmadd_ps(_mm512_set1_ps(beta), _mm512_loadu_ps(dst), s));
        return;
    }
    float t[16];
    _mm512_storeu_ps(t, s);
    for (int i = 0; i < cols; ++i)
        dst[i] = beta == 0.0f ? t[i] : (beta == 1.0f ? (t[i] + dst[i]) : (t[i] + beta * dst[i]));
}

// ============================== BF16 ========================================
void avx_bf16_gemm(int M, int N, int K32, const bf16 *PA, const bf16 *PB, float *C, int ldc,
                   float alpha, float beta) {
    const int Kh = K32 / 2;
    const int nb = (N + 15) / 16;
    int threads = clamp_threads(M * nb);
    auto compute = [&](int m, int blk) {
        const bf16 *ap = PA + (size_t)m * K32;
        const bf16 *bp = PB + (size_t)blk * Kh * 32;
        __m512 acc[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) acc[u] = _mm512_setzero_ps();
        int t = 0;
        const int R = Kh & 7;
        for (; t < R; ++t)
            acc[t] = _mm512_dpbf16_ps(acc[t], load_pb_bf16(bp + t * 32),
                                      bf16_bcst(*reinterpret_cast<const uint32_t *>(ap + 2 * t)));
        for (; t + 8 <= Kh; t += 8) {
            __m512bh b[8], a[8];
            // Prefetch B blocks ahead (128 elements = 8 k-pairs * 16 cols)
            if (t + 16 <= Kh) {
                _mm_prefetch((const char*)(bp + (t + 8) * 32), _MM_HINT_T0);
                _mm_prefetch((const char*)(bp + (t + 12) * 32), _MM_HINT_T0);
            }
            // Prefetch A ahead (160 elements = 10 k-pairs)
            if (t + 10 <= Kh) {
                _mm_prefetch((const char*)(ap + (t + 10) * 2), _MM_HINT_T0);
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                b[u] = load_pb_bf16(bp + (t + u) * 32);
                a[u] = bf16_bcst(*reinterpret_cast<const uint32_t *>(ap + (t + u) * 2));
            }
            acc[0] = _mm512_dpbf16_ps(acc[0], b[0], a[0]);
            acc[1] = _mm512_dpbf16_ps(acc[1], b[1], a[1]);
            acc[2] = _mm512_dpbf16_ps(acc[2], b[2], a[2]);
            acc[3] = _mm512_dpbf16_ps(acc[3], b[3], a[3]);
            acc[4] = _mm512_dpbf16_ps(acc[4], b[4], a[4]);
            acc[5] = _mm512_dpbf16_ps(acc[5], b[5], a[5]);
            acc[6] = _mm512_dpbf16_ps(acc[6], b[6], a[6]);
            acc[7] = _mm512_dpbf16_ps(acc[7], b[7], a[7]);
        }
        for (; t < Kh; ++t)
            acc[t & 7] = _mm512_dpbf16_ps(acc[t & 7], load_pb_bf16(bp + t * 32),
                                          bf16_bcst(*reinterpret_cast<const uint32_t *>(ap + 2 * t)));
        __m512 s = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        s = _mm512_add_ps(s, _mm512_add_ps(acc[4], acc[5]));
        s = _mm512_add_ps(s, _mm512_add_ps(acc[6], acc[7]));
        if (alpha != 1.0f) s = _mm512_mul_ps(s, _mm512_set1_ps(alpha));
        store_out(C + (size_t)m * ldc + blk * 16, s, std::min(16, N - blk * 16), beta);
    };
//  B block is fixed per `blk`; iterate the M rows inside so the B-block stays
//  L2-hot and is fetched from DRAM only once (not once per A-row).
    tbb::task_arena arena(threads);
    arena.execute([&] {
        tbb::parallel_for(0, nb, [&](int blk) {
            for (int m = 0; m < M; ++m) compute(m, blk);
        }, tbb::auto_partitioner());
    });
}

// ============================== FP16 ========================================
void avx_fp16_gemm(int M, int N, int K32, const fp16 *PA, const fp16 *PB, float *C, int ldc,
                   float alpha, float beta) {
    const int nb = (N + 15) / 16;
    int threads = clamp_threads(M * nb);
    auto compute = [&](int m, int blk) {
        const fp16 *ap = PA + (size_t)m * K32;
        const fp16 *bp = PB + (size_t)blk * K32 * 16;
        __m512 acc[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) acc[u] = _mm512_setzero_ps();
        int k = 0;
        const int R = K32 & 7;
        for (; k < R; ++k)
            acc[k] = _mm512_fmadd_ps(fp16row16_to_f32(bp + (size_t)k * 16),
                                     _mm512_set1_ps(f16_to_f(ap[k])), acc[k]);
        for (; k + 8 <= K32; k += 8) {
            __m512 B[8], a4[8];
            // Prefetch B blocks ahead (128 elements = 8 k * 16 cols)
            if (k + 16 <= K32) {
                _mm_prefetch((const char*)(bp + (size_t)(k + 8) * 16), _MM_HINT_T0);
                _mm_prefetch((const char*)(bp + (size_t)(k + 12) * 16), _MM_HINT_T0);
            }
            // Prefetch A ahead (160 elements = 10 k)
            if (k + 10 <= K32) {
                _mm_prefetch((const char*)(ap + k + 10), _MM_HINT_T0);
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                B[u] = fp16row16_to_f32(bp + (size_t)(k + u) * 16);
                a4[u] = _mm512_set1_ps(f16_to_f(ap[k + u]));
            }
            acc[0] = _mm512_fmadd_ps(B[0], a4[0], acc[0]);
            acc[1] = _mm512_fmadd_ps(B[1], a4[1], acc[1]);
            acc[2] = _mm512_fmadd_ps(B[2], a4[2], acc[2]);
            acc[3] = _mm512_fmadd_ps(B[3], a4[3], acc[3]);
            acc[4] = _mm512_fmadd_ps(B[4], a4[4], acc[4]);
            acc[5] = _mm512_fmadd_ps(B[5], a4[5], acc[5]);
            acc[6] = _mm512_fmadd_ps(B[6], a4[6], acc[6]);
            acc[7] = _mm512_fmadd_ps(B[7], a4[7], acc[7]);
        }
        for (; k < K32; ++k)
            acc[k & 7] = _mm512_fmadd_ps(fp16row16_to_f32(bp + (size_t)k * 16),
                                         _mm512_set1_ps(f16_to_f(ap[k])), acc[k & 7]);
        __m512 s = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        s = _mm512_add_ps(s, _mm512_add_ps(acc[4], acc[5]));
        s = _mm512_add_ps(s, _mm512_add_ps(acc[6], acc[7]));
        if (alpha != 1.0f) s = _mm512_mul_ps(s, _mm512_set1_ps(alpha));
        store_out(C + (size_t)m * ldc + blk * 16, s, std::min(16, N - blk * 16), beta);
    };
//  B block fixed per `blk`; M rows inside keep B-block L2-hot (fetched once).
    tbb::task_arena arena(threads);
    arena.execute([&] {
        tbb::parallel_for(0, nb, [&](int blk) {
            for (int m = 0; m < M; ++m) compute(m, blk);
        }, tbb::auto_partitioner());
    });
}

}  // anonymous namespace

// global entry points (matched by the forward declarations in dispatch.cpp / gemm_amx_bf16.cpp)
void avx_gemm_bf16(int M, int N, int K32, const bf16 *PA, const bf16 *PB, float *C, int ldc,
                   float alpha, float beta) {
    avx_bf16_gemm(M, N, K32, PA, PB, C, ldc, alpha, beta);
}
void avx_gemm_fp16(int M, int N, int K32, const fp16 *PA, const fp16 *PB, float *C, int ldc,
                   float alpha, float beta) {
    avx_fp16_gemm(M, N, K32, PA, PB, C, ldc, alpha, beta);
}
