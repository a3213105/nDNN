// nDNN : AMX helpers - init guard, tileconfig, and constexpr tile-op wrappers.
// Self-contained port of the standard Intel AMX-tile programming pattern.
//
// IMPORTANT: every task that touches the tiles must call amx_worker_ready()
// first (per worker thread). Otherwise the worker may lack XTILEDATA access and
// `tilezero` faults with SIGILL.
#pragma once

#include <cstdint>
#include <cstring>

#ifdef NDNN_AMX_EMU
// Scalar tile emulation (see tile_emu.hpp): no XTILEDATA, no tilecfg.
#include "ndnn/tile_emu.hpp"

namespace ndnn {
namespace amx {
inline bool init_one() { return true; }
inline bool worker_ready() { return true; }
struct tileconfig_t {
    uint8_t palette_id;
    uint8_t startRow;
    uint8_t reserved[14];
    uint16_t colb[16];
    uint8_t rows[16];
};
inline void configure(const tileconfig_t &tc) { _tile_loadconfig(&tc); }
inline void release() { _tile_release(); }
}  // namespace amx
}  // namespace ndnn
#else

#include <immintrin.h>

// arch_prctl bits (from <as m/prctl.h>)
#include <sys/syscall.h>
#include <unistd.h>
#include <asm/prctl.h>  // canonical ARCH_GET/REQ_XCOMP_PERM
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif
#ifndef XFEATURE_MASK_XTILEDATA
#define XFEATURE_MASK_XTILEDATA (1ul << XFEATURE_XTILEDATA)
#endif

namespace ndnn {
namespace amx {

// Enable XTILEDATA for the current (worker) thread; true on success.
inline bool init_one() {
    unsigned long bitmask = 0;
    long status = ::syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
    if (0 != status) return false;
    if (bitmask & XFEATURE_MASK_XTILEDATA) return true;
    status = ::syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
    if (0 != status) return false;
    status = ::syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
    return (0 == status) && ((bitmask & XFEATURE_MASK_XTILEDATA) != 0);
}

// TBB/OpenMP worker helper: run init once, idempotent.
inline bool worker_ready() {
    static thread_local const bool ok = init_one();
    return ok;
}

// 64-byte tile-config buffer, layout compatible with the ISA LDXTILECFG input:
//   byte 0   : palette id (CFGPALETTE)
//   byte 1   : startRow (must be 0 for standard AMX)
//   bytes 2-15: reserved
//   bytes 16-47 : 16 x uint16 sub-matrix width (SUBMWOID), in 16-byte units? we
//                store the byte-count and let the proven _tile_loadconfig use it.
//   bytes 48-63 : 16 x uint8 sub-matrix height (SUBCHID).
#pragma pack(push, 1)
struct tileconfig_t {
    uint8_t palette_id;
    uint8_t startRow;
    uint8_t reserved[14];
    uint16_t colb[16];  // width per tile (bytes)
    uint8_t rows[16];   // height per tile
};
#pragma pack(pop)

// tile index (compile-time) 0..7
struct tile_t {
    constexpr tile_t(int index) : index_(index) {}
    constexpr int getIndex() const { return index_; }
    const int index_;
};

inline void configure(const tileconfig_t &tc) { _tile_loadconfig(&tc); }
inline void release() { _tile_release(); }

// NOTE: the raw GCC intrinsics `_tile_loadd/_tile_stored/_tile_zero/_tile_dpbf16ps`
// take COMPILE-TIME LITERAL tile indices (0..7) because the register name is built
// by string concatenation in the asm template. Kernels therefore call them directly
// with literal indices, e.g.:  _tile_dpbf16ps(2, 0, 1);

}  // namespace amx
}  // namespace ndnn

#endif  // NDNN_AMX_EMU
