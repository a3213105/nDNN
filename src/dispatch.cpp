// nDNN : backend dispatch, scalar fallback, helpers.
#include <cstdlib>

#include "ndnn/gemm.hpp"
#include "ndnn/isa.hpp"

// vendor-provided kernels
void avx_gemm_bf16(int M, int N, int K32, const ndnn::bf16 *PA, const ndnn::bf16 *PB, float *C,
                   int ldc, float alpha, float beta);
void avx_gemm_fp16(int M, int N, int K32, const ndnn::fp16 *PA, const ndnn::fp16 *PB, float *C,
                   int ldc, float alpha, float beta);
void amx_gemm_bf16(int M, int N, int K32, const ndnn::bf16 *PA, const ndnn::bf16 *PB, float *C,
                   int ldc, float alpha, float beta);
void amx_gemm_fp16(int M, int N, int K32, const ndnn::fp16 *PA, const ndnn::fp16 *PB, float *C,
                   int ldc, float alpha, float beta);
// M==1 fast path (brgemv-style, oneDNN src/cpu/x64/brgemm/brgemv_ir.cpp): AVX512
// FMA straight on the AMX packed layout -- the 32x32 tile kernel wastes 15/16
// of its MACs on M=1. Same PA/PB packed buffers as the gemm path.
void amx_gemv_bf16(int N, int K32, const void *PA, const void *PB, float *C, float alpha,
                   float beta);
void amx_gemv_fp16(int N, int K32, const void *PA, const void *PB, float *C, float alpha,
                   float beta);

namespace ndnn {

int kpad(int K) { return (K + 31) & ~31; }
const char *backend_name(int b) {
    switch (b) {
        case AUTO: return "AUTO";
        case AVX512: return "AVX512";
        case AMX: return "AMX";
        default: return "SCALAR";
    }
}

static bool amx_disabled() {  // NDNN_AMX_OFF=1: force AVX512 (isolation runs)
    static const bool off = std::getenv("NDNN_AMX_OFF") != nullptr;
    return off;
}

bool amx_hw_ok_bf16();
bool amx_hw_ok_fp16();

bool amx_available(prec p) {
    if (amx_disabled()) return false;
#ifdef NDNN_AMX_EMU
    (void)p;
    return true;
#else
    const isa::caps C = isa::get();
    if (!C.amx_tile) return false;
    if (p == prec::bf16) return C.amx_bf16 && amx_hw_ok_bf16();
    return C.amx_fp16 && amx_hw_ok_fp16();
#endif
}

// NDNN_AMX_GEMV=0 routes AUTO M==1 to the AVX512 backend and its B layout.
static bool amx_gemv_enabled() {
    static const bool on = [] {
        const char *v = std::getenv("NDNN_AMX_GEMV");
        return v ? std::atoi(v) != 0 : true;
    }();
    return on;
}

int auto_backend(prec p, int M, int N, int K) {
    (void)N; (void)K;
    if (amx_disabled()) return AVX512;
    if (M == 1 && amx_gemv_enabled()) {  // GEMV: both precisions, hw permitting
        if (amx_available(p)) return AMX;
    }
    if (M >= 8 && amx_available(p)) return AMX;
    return AVX512;
}

void gemm_bf16(int M, int N, int K, const bf16 *PA, const bf16 *PB, float *C, int ldc, int backend,
               float alpha, float beta) {
    int K32 = kpad(K);
    int be = backend;
    if (be == SCALAR) be = AVX512;  // SCALAR is an AVX alias (test uses a raw FP64 oracle)
    if (be == AUTO) be = auto_backend(prec::bf16, M, N, K);
    if (be == AMX && (amx_disabled() || !amx_available(prec::bf16))) be = AVX512;
    if (be == AMX && M == 1) amx_gemv_bf16(N, K32, PA, PB, C, alpha, beta);
    else if (be == AMX) amx_gemm_bf16(M, N, K32, PA, PB, C, ldc, alpha, beta);
    else avx_gemm_bf16(M, N, K32, PA, PB, C, ldc, alpha, beta);
}

void gemm_fp16(int M, int N, int K, const fp16 *PA, const fp16 *PB, float *C, int ldc, int backend,
               float alpha, float beta) {
    int K32 = kpad(K);
    int be = backend;
    if (be == SCALAR) be = AVX512;
    if (be == AUTO) be = auto_backend(prec::fp16, M, N, K);
    if (be == AMX && (amx_disabled() || !amx_available(prec::fp16))) be = AVX512;
    if (be == AMX && M == 1) amx_gemv_fp16(N, K32, PA, PB, C, alpha, beta);
    else if (be == AMX) amx_gemm_fp16(M, N, K32, PA, PB, C, ldc, alpha, beta);
    else avx_gemm_fp16(M, N, K32, PA, PB, C, ldc, alpha, beta);
}

void gemv_bf16(int N, int K, const bf16 *PA, const bf16 *PB, float *C, int backend,
               float alpha, float beta) {
    gemm_bf16(1, N, K, PA, PB, C, N, backend, alpha, beta);
}

void gemv_fp16(int N, int K, const fp16 *PA, const fp16 *PB, float *C, int backend,
               float alpha, float beta) {
    gemm_fp16(1, N, K, PA, PB, C, N, backend, alpha, beta);
}

size_t packb_bytes(prec p, int N, int K) {
    return p == prec::bf16 ? packb_bf16_bytes(N, K) : packb_fp16_bytes(N, K);
}
void packb(prec p, int N, int K, const void *B_rm, void *dst) {
    if (p == prec::bf16) packb_bf16(N, K, (const bf16 *)B_rm, dst);
    else packb_fp16(N, K, (const fp16 *)B_rm, dst);
}
void gemm(prec p, int M, int N, int K, const void *PA, const void *PB, float *C, int ldc,
          int backend, float alpha, float beta) {
    if (p == prec::bf16) gemm_bf16(M, N, K, (const bf16 *)PA, (const bf16 *)PB, C, ldc, backend,
                                   alpha, beta);
    else gemm_fp16(M, N, K, (const fp16 *)PA, (const fp16 *)PB, C, ldc, backend, alpha, beta);
}

}  // namespace ndnn
