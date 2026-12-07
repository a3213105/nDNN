// nDNN : dedicated GEMV for the AMX packed layout (bf16 / fp16).
//
// oneDNN does the same thing (src/cpu/x64/brgemm/brgemv_ir.cpp): M==1 is a
// pure B-streaming problem, so it never goes through the AMX tile kernel --
// it rides AVX512 FMA directly on the packed B. Theold nDNN route pushed M==1
// through the 32x32 AMX block kernel: every tdpbf16ps wasted 15/16 MACs and
// each A tile load touched a different cache line per row (stride = K row).
//
// PB uses the same K-pair-interleaved layout as the AMX tile kernel.
#include <algorithm>
#include <immintrin.h>
#include <tbb/parallel_for.h>


#include <cstdint>

#include "ndnn/gemm.hpp"

using ndnn::bf16;
using ndnn::fp16;

namespace {

// bf16→f32 is a 16-bit left shift per element. A 64B row holds 32 bf16 in 16
// dwords as [b2j | b2j+1]; hence:
//   even = row << 16,  odd = row & 0xFFFF0000  (no conversion instruction needed)
inline void split_eo_bf16(__m512i v, __m512 &even, __m512 &odd) {
    even = _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));                 // k 0,2,4..
    odd = _mm512_castsi512_ps(_mm512_and_si512(v, _mm512_set1_epi32(      // k 1,3,5..
                             (int)0xFFFF0000u)));
}
inline void split_eo_fp16(__m512i v, __m512 &even, __m512 &odd) {
    even = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(v));
    odd = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(v, 16)));
}

// ndnn::bf16 and ndnn::fp16 are both uint16_t bit patterns, so dispatch on a
// bool (P16 = true for half precision) rather than the element type.
template <bool P16>
inline void split_eo(__m512i v, __m512 &even, __m512 &odd) {
    if constexpr (P16) split_eo_fp16(v, even, odd);
    else split_eo_bf16(v, even, odd);
}

template <bool P16>
void amx_gemv_impl(int N, int K32, const void *PA, const void *PB, float *C, float alpha,
                   float beta) {
    const int nblocks = (N + 31) / 32;
    const int Kh = K32 / 32;
    const uint16_t *arow = (const uint16_t *)PA;
    const uint8_t *pb = (const uint8_t *)PB;

    tbb::parallel_for(0, nblocks, [&](int nb) {
        const uint8_t *slab = pb + (size_t)nb * Kh * 2048;
        __m512 acc[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};

        for (int ks = 0; ks < Kh; ++ks) {
            const uint8_t *s = slab + (size_t)ks * 2048;
            for (int pair = 0; pair < 16; ++pair) {
                const uint16_t *a = arow + (size_t)ks * 32 + pair * 2;
                const float even = P16 ? ndnn::f16u2f(a[0]) : ndnn::bf16u2f(a[0]);
                const float odd = P16 ? ndnn::f16u2f(a[1]) : ndnn::bf16u2f(a[1]);
                const __m512 a_even = _mm512_set1_ps(even), a_odd = _mm512_set1_ps(odd);
                for (int half = 0; half < 2; ++half) {
                    __m512 b_even, b_odd;
                    split_eo<P16>(_mm512_loadu_si512(s + half * 1024 + pair * 64), b_even, b_odd);
                    acc[half] = _mm512_fmadd_ps(a_odd, b_odd,
                                               _mm512_fmadd_ps(a_even, b_even, acc[half]));
                }
            }
        }

        float *cb = C + (size_t)nb * 32;
        const int nlim = N - nb * 32;
        for (int half = 0; half < 2; ++half) {
            const int count = (std::min)(16, nlim - half * 16);
            if (count <= 0) continue;
            const __mmask16 mask = count == 16 ? (__mmask16)0xffff : (__mmask16)((1u << count) - 1);
            __m512 out = _mm512_mul_ps(_mm512_set1_ps(alpha), acc[half]);
            if (beta != 0.0f)
                out = _mm512_fmadd_ps(_mm512_set1_ps(beta),
                                      _mm512_maskz_loadu_ps(mask, cb + half * 16), out);
            _mm512_mask_storeu_ps(cb + half * 16, mask, out);
        }
    }, tbb::auto_partitioner());
}

}  // namespace

// PA: packed A (row 0 = A zero-padded to K32), PB: AMX slab pack (packb_amx_*).
// Precision-specific wrappers keep the trait plumbing out of dispatch.cpp.
void amx_gemv_bf16(int N, int K32, const void *PA, const void *PB, float *C, float alpha,
                   float beta) {
    amx_gemv_impl<false>(N, K32, PA, PB, C, alpha, beta);
}
void amx_gemv_fp16(int N, int K32, const void *PA, const void *PB, float *C, float alpha,
                   float beta) {
    amx_gemv_impl<true>(N, K32, PA, PB, C, alpha, beta);
}
