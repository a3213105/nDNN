// nDNN - small bf16/fp16 GEMM/GEMV library (AMX + AVX512 + FP32 path).
//
// types.hpp : low-level 16-bit element handling (scalars + vector conversion).
//
// An element is stored as its raw 16-bit pattern. The exact interpretation
// (bfloat16 vs half-precision float) is given by the `prec` at the call site.
// Using the raw 16-bit representation keeps the hot path in pure 2-byte
// loads/stores and matches the layout the VNNI / AMX instructions expect.
#pragma once

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace ndnn {

using bf16 = uint16_t;  // 16-bit bfloat16 bit pattern
using fp16 = uint16_t;  // 16-bit half-precision bit pattern

enum class prec { bf16 = 0, fp16 = 1 };

// ---------------------------------------------------------------------------
// Scalar conversion (test data builder + reference + tails). Round-to-nearest.
// ---------------------------------------------------------------------------
inline uint16_t f2bf16u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + (((u >> 16) & 0x1u));  // round-to-nearest-even
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16u2f(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

#pragma GCC push_options
#pragma GCC target("f16c")  // scalar f32<->f16 converters use F16C; safe in any TU that calls them
inline uint16_t f2f16u(float f) {
    __m128i hh = _mm_cvtps_ph(_mm_set_ss(f), 0x83);  // RTE, no-exc
    return static_cast<uint16_t>(static_cast<int>(_mm_extract_epi16(hh, 0)));
}
inline float f16u2f(uint16_t h) {
    __m128i hv = _mm_set_epi32(0, 0, 0, static_cast<int>(h));
    __m128 f = _mm_cvtph_ps(hv);
    return _mm_cvtss_f32(f);
}
#pragma GCC pop_options

// NOTE: 16-wide AVX512 vector conversion helpers (__m256h / __m512bh / __m512)
// intentionally live with the kernels in src/ (built with -mavx512*), so this
// header stays includable from baseline TUs via only F16C + SSE scalars.

}  // namespace ndnn
