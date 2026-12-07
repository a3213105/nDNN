// nDNN : CPU feature detection (runtime, via Xbyak::util::Cpu, matching oneDNN).
#pragma once

#include <cstdint>

#if defined(__x86_64__)
#if !defined(XBYAK64)
#define XBYAK64
#endif
#if !defined(XBYAK_NO_OP_NAMES)
#define XBYAK_NO_OP_NAMES
#endif
#include <xbyak.h>
#include <xbyak_util.h>
#endif

namespace ndnn {
namespace isa {

#if defined(__x86_64__)
// Helper function to get CPU instance (matching oneDNN pattern)
inline const Xbyak::util::Cpu &cpu() {
    const static Xbyak::util::Cpu cpu_;
    return cpu_;
}
#endif

// AMX-FP16 is CPUID.7.1:EAX[21].
inline bool cpu_has_amx_fp16() {
#if defined(__x86_64__)
    return cpu().has(Xbyak::util::Cpu::tAMX_FP16);
#else
    return false;
#endif
}

struct caps {
    bool amx_tile = false;
    bool amx_bf16 = false;
    bool amx_fp16 = false;  // Granite Rapids only
    bool amx_int8 = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512vnni = false;
    bool avx512bf16 = false;
    bool avx512fp16 = false;

    static caps detect() {
        caps c;
#if defined(__x86_64__)
        using namespace Xbyak::util;
        const Cpu &cpu = isa::cpu();
        c.avx512f = cpu.has(Cpu::tAVX512F);
        c.avx512bw = cpu.has(Cpu::tAVX512BW);
        c.avx512vl = cpu.has(Cpu::tAVX512VL);
        c.avx512vnni = cpu.has(Cpu::tAVX512_VNNI);
        c.avx512bf16 = cpu.has(Cpu::tAVX512_BF16);
        c.avx512fp16 = cpu.has(Cpu::tAVX512_FP16);
        c.amx_tile = cpu.has(Cpu::tAMX_TILE);
        c.amx_bf16 = cpu.has(Cpu::tAMX_BF16);
        c.amx_int8 = cpu.has(Cpu::tAMX_INT8);
        c.amx_fp16 = cpu_has_amx_fp16();
#endif
        return c;
    }
};

inline const caps &get() {
    static const caps detected = caps::detect();
    return detected;
}

inline bool amx_bf16() { return get().amx_tile && get().amx_bf16; }
inline bool amx_fp16() { return get().amx_tile && get().amx_fp16; }
inline bool avx512bf16() { return get().avx512bf16; }
inline bool avx512fp16() { return get().avx512fp16; }

}  // namespace isa
}  // namespace ndnn
