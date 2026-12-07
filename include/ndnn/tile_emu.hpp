// nDNN : scalar AMX-tile EMULATION layer (build-time: -DNDNN_AMX_EMU=1).
//
//     Purpose: validate the AMX kernel's tiling, data layout and tail masking
//     NUMERICALLY on hardware whose AMX datapath is unavailable/broken
//     (e.g. Granite Rapids A0 stepping, where tiledp returns 0 or ldtilecfg
//     GPFs). The kernel code is UNCHANGED - the x86 tile intrinsics are
//     replaced by these compilable scalar equivalents via macros.
//
//     Only the geometry the kernels use is modeled: 8 tiles, each up to
//     16 rows x 64 bytes. dp accumulators are 16x16 f32; source tiles
//     (bf16/fp16) are 16x32 16-bit lanes.
#pragma once

#include <cstdint>
#include <cstring>

#ifdef NDNN_AMX_EMU

namespace ndnn {
namespace tile_emu {

struct state {
    // per tile: 16 rows x 64 bytes raw lane storage, cfg geometry, one f32
    // accumulator cache. bf16/fp16 dp share the same raw layout.
    alignas(64) uint8_t data[8][16][64];
    uint8_t rows[8] = {};
    uint16_t colb[8] = {};
};
// thread_local: the real tiles are per-hardware-thread state, and the nDNN
// kernels run blocks in parallel across OpenMP threads - a shared static
// state here would cross-contaminate concurrent blocks.
inline state &s() {
    static thread_local state st;
    return st;
}

inline void loadconfig(const void *cfg) {
    const uint8_t *c = (const uint8_t *)cfg;
    // tileconfig_t layout: palette_id(1) + startRow(1) + reserved(14) + colb[16](32) + rows[16](16)
    // colb starts at offset 16, rows starts at offset 48
    for (int i = 0; i < 8; ++i) {
        uint16_t cb;
        memcpy(&cb, c + 16 + 2 * i, 2);
        s().colb[i] = cb;
        s().rows[i] = c[48 + i];
    }
}
inline void tile_zero(int t) { memset(s().data[t], 0, sizeof(s().data[t])); }
inline void tile_loadd(int t, const void *base, unsigned stride) {
    // Load tile data based on configured rows and columns
    for (int r = 0; r < s().rows[t]; ++r)
        memcpy(s().data[t][r], (const uint8_t *)base + (size_t)r * stride, s().colb[t]);
}
inline void tile_stored(int t, void *base, unsigned stride) {
    // Store tile data based on configured rows and columns
    for (int r = 0; r < s().rows[t]; ++r)
        memcpy((uint8_t *)base + (size_t)r * stride, s().data[t][r], s().colb[t]);
}

inline uint16_t lane_be(int t, int row, int lane) {
    uint16_t v;
    memcpy(&v, &s().data[t][row][2 * lane], 2);
    return v;  // bf16 bit pattern == fp16 bit pattern memory-wise
}
inline float lane_bf16_f(int t, int row, int lane) {
    uint32_t bits = (uint32_t)lane_be(t, row, lane) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
inline float lane_fp16_f(int t, int row, int lane) {
    // IEEE half decode (RNE not needed for stored values; exact decode)
    uint16_t h = lane_be(t, row, lane);
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) bits = ((sign << 31) | (man << 13));  // zero/subnormal (f32 sub ~ ok)
    else if (exp == 0x1f) bits = ((sign << 31) | (0xffu << 23) | (man << 13));
    else {
        int e = (int)exp - 15 + 127;
        if (e <= 0) bits = (sign << 31) | (man >> 9);  // flush; dp tests use normals
        else bits = ((sign << 31) | ((uint32_t)e << 23) | (man << 13));
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

inline void dp16(int c, int a, int b, bool bf) {
    // B tile rows are K pairs, with two adjacent lanes per output column.
    // Accumulates into existing tile data (not zero-initialized)
    for (int i = 0; i < s().rows[c] && i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            float acc;
            memcpy(&acc, &s().data[c][i][4 * j], 4);
            float sum = 0.0f;
            for (int k = 0; k < 32; ++k) {
                float av = bf ? lane_bf16_f(a, i, k) : lane_fp16_f(a, i, k);
                float bv = bf ? lane_bf16_f(b, k / 2, 2 * j + k % 2)
                              : lane_fp16_f(b, k / 2, 2 * j + k % 2);
                sum += av * bv;
            }
            acc += sum;  // one fp32 add per dp call (single rounding), as AVX512 bf16 dp
            memcpy(&s().data[c][i][4 * j], &acc, 4);
        }
    }
}
inline void dpbf16ps(int c, int a, int b) { dp16(c, a, b, true); }
inline void dpfp16ps(int c, int a, int b) { dp16(c, a, b, false); }
// kernel helper used in tails (kept as no-op; kernel doesn't touch it in emu)
inline void tile_release() {}

}  // namespace tile_emu
}  // namespace ndnn

// Redirect the intrinsics used by the AMX kernels to the emulator.
#undef _tile_loadconfig
#undef _tile_release
#undef _tile_zero
#undef _tile_loadd
#undef _tile_stored
#undef _tile_dpbf16ps
#undef _tile_dpfp16ps
#undef _tile_dpib16ps
#define _tile_loadconfig(cfg) ndnn::tile_emu::loadconfig(cfg)
#define _tile_release() ndnn::tile_emu::tile_release()
#define _tile_zero(t) ndnn::tile_emu::tile_zero(t)
#define _tile_loadd(t, b, s) ndnn::tile_emu::tile_loadd(t, b, s)
#define _tile_stored(t, b, s) ndnn::tile_emu::tile_stored(t, b, s)
#define _tile_dpbf16ps(c, a, b) ndnn::tile_emu::dpbf16ps(c, a, b)
#define _tile_dpfp16ps(c, a, b) ndnn::tile_emu::dpfp16ps(c, a, b)
#define _tile_dpib16ps(c, a, b) /* unused */

#endif  // NDNN_AMX_EMU
