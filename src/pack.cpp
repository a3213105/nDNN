// nDNN : weight/activation packing.
//   bf16 PB: per 16-col block, per k-pair t, 16 dwords: (B[n][2t],B[n][2t+1])   (VDPBF16PS)
//   fp16 PB: per 16-col block, per k, 16 halfs:  B[n][k]                        (convert+FMA)
//   PA    : A zero-padded to K32 = ceil(K/32)*32 (row-major M x K32)
#include <cstdint>
#include <cstring>
#include <tbb/parallel_for.h>


#include "ndnn/gemm.hpp"

using ndnn::bf16;
using ndnn::fp16;
using ndnn::kpad;

namespace {
void packb_bf16_impl(int N, int K, const bf16 *B_rm, uint32_t *pd, int K32) {
    const int nb = (N + 15) / 16, Kh = K32 / 2;
    for (int nblk = 0; nblk < nb; ++nblk) {
        const int n0 = nblk * 16;
        for (int t = 0; t < Kh; ++t) {
            uint32_t *row = pd + (size_t)(nblk * Kh + t) * 16;
            for (int i = 0; i < 16; ++i) {
                const int n = n0 + i;
                uint32_t lo = 0, hi = 0;
                if (n < N) {
                    const uint16_t *r = reinterpret_cast<const uint16_t *>(B_rm + (size_t)n * K);
                    if (2 * t < K) lo = r[2 * t];
                    if (2 * t + 1 < K) hi = r[2 * t + 1];
                }
                row[i] = lo | (hi << 16);
            }
        }
    }
}
void packb_fp16_impl(int N, int K, const fp16 *B_rm, uint16_t *dst, int K32) {
    const int nb = (N + 15) / 16;
    const uint16_t *b = reinterpret_cast<const uint16_t *>(B_rm);
    for (int nblk = 0; nblk < nb; ++nblk) {
        const int n0 = nblk * 16;
        for (int k = 0; k < K32; ++k) {
            uint16_t *row = dst + (size_t)(nblk * K32 + k) * 16;
            for (int i = 0; i < 16; ++i) {
                const int n = n0 + i;
                row[i] = (n < N && k < K) ? b[(size_t)n * K + k] : 0;
            }
        }
    }
}
void packa_impl(int M, int K, const void *A_rm, void *dst, int K32) {
    const int M32 = (M + 31) & ~31;  // zero every row the AMX tail tile may read
    std::memset(dst, 0, (size_t)M32 * K32 * 2);
    const uint16_t *a = (const uint16_t *)A_rm;
    uint16_t *o = (uint16_t *)dst;
    // oneDNN parallelizes its repack (tensor-pack) phase; a per-thread K32-row
    // memset+copy strip is order-independent, so do the same here instead of a
    // single-threaded pass over the full M x K matrix.
    const int mm = M;
    if (mm > 8)
        tbb::parallel_for(
            0, mm, [&](int m) {
                std::memcpy(o + (size_t)m * K32, a + (size_t)m * K, (size_t)K * 2);
            }, tbb::auto_partitioner());
    else
        for (int m = 0; m < mm; ++m)
            std::memcpy(o + (size_t)m * K32, a + (size_t)m * K, (size_t)K * 2);
}
}  // namespace

namespace ndnn {
size_t packb_bf16_bytes(int N, int K) {
    int K32 = kpad(K);
    return (size_t)((N + 15) / 16) * (K32 / 2) * 64;  // 16 dwords (64 B) per (16-col, k-pair)
}
size_t packb_fp16_bytes(int N, int K) {
    int K32 = kpad(K);
    return (size_t)((N + 15) / 16) * K32 * 16 * 2;  // 16 halfs (32 B) per (16-col, k)
}
size_t packa_bytes(int M, int K) {
    const int M32 = (M + 31) & ~31;  // 32-row tail pad (AMX tile loads the over rows)
    return (size_t)M32 * kpad(K) * 2;
}

void packb_amx_bf16_impl(int N, int K, const bf16 *B_rm, bf16 *dst, int K32) {
    const int nblocks = (N + 31) / 32;
    const int kh = K32 / 32;
    tbb::parallel_for(0, nblocks, [&](int nb) {
        for (int ks = 0; ks < kh; ++ks) {
            bf16 *slab = dst + ((size_t)nb * kh + ks) * 1024;
            for (int half = 0; half < 2; ++half)
                for (int pair = 0; pair < 16; ++pair)
                    for (int col = 0; col < 16; ++col)
                        for (int lane = 0; lane < 2; ++lane) {
                            const int n = nb * 32 + half * 16 + col;
                            const int k = ks * 32 + pair * 2 + lane;
                            slab[half * 512 + pair * 32 + col * 2 + lane] =
                                (n < N && k < K) ? B_rm[(size_t)n * K + k] : 0;
                        }
        }
    }, tbb::auto_partitioner());
}
size_t packb_amx_bf16_bytes(int N, int K) {
    int K32 = kpad(K);
    return (size_t)((N + 31) / 32) * (K32 / 32) * 2048;  // 32 cols x 32 k x 2B per slab
}

void packb_bf16(int N, int K, const bf16 *B_rm, void *dst) {
    packb_bf16_impl(N, K, B_rm, (uint32_t *)dst, kpad(K));
}
void packb_fp16(int N, int K, const fp16 *B_rm, void *dst) {
    packb_fp16_impl(N, K, B_rm, (uint16_t *)dst, kpad(K));
}
void packb_amx_bf16(int N, int K, const bf16 *B_rm, void *dst) {
    packb_amx_bf16_impl(N, K, B_rm, (bf16 *)dst, kpad(K));
}
void packa(int M, int K, const void *A_rm, void *dst) { packa_impl(M, K, A_rm, dst, kpad(K)); }
}  // namespace ndnn
