// nDNN : public GEMM/GEMV API.
//
//   C[M][N] = A[M][K] * B[N][K]^T      (row-major; B is weights with K-contiguous rows)
//   C is FP32, row-major with leading dimension ldc.
//
// Data must be pre-packed (persistent) with packa()/packb(), whose cost is
// amortized and excluded from the timed kernel - the same convention oneDNN
// uses for its weight reorder.
#pragma once

#include <cstddef>

#include "ndnn/isa.hpp"
#include "ndnn/types.hpp"

namespace ndnn {

enum Backend { AUTO = 0, AVX512 = 1, AMX = 2, SCALAR = 3 };
const char *backend_name(int backend);

// ---- Packed layouts --------------------------------------------------------
// PB (K-pair-major, 16-column blocks): PB[nblk][t][i] = (B[n0+i][2t],B[n0+i][2t+1])
//   nblk = col block of 16 (n0 = nblk*16), t = k-pair in [0, K32/2), i = 0..15
size_t packb_bf16_bytes(int N, int K);
void packb_bf16(int N, int K, const bf16 *B_rm, void *dst);
size_t packb_fp16_bytes(int N, int K);
void packb_fp16(int N, int K, const fp16 *B_rm, void *dst);

// PB_AMX (B matrix for the AMX kernels, bf16 AND fp16): per (nblk32,
// k32-window) one 2048-byte slab, split into two 16-column tiles, each laid out
// as [k-pair][column][pair lane] for tileloadd. The packer is a
// bit-copy, so it is layout-identical for bf16 and fp16; packb_amx_fp16 is an
// alias for readability at fp16 call sites.
size_t packb_amx_bf16_bytes(int N, int K);
void packb_amx_bf16(int N, int K, const bf16 *B_rm, void *dst);
inline size_t packb_amx_fp16_bytes(int N, int K) { return packb_amx_bf16_bytes(N, K); }
inline void packb_amx_fp16(int N, int K, const fp16 *B_rm, void *dst) {
    packb_amx_bf16(N, K, (const bf16 *)B_rm, dst);
}

// PA: A zero-padded in K to K32 = ceil(K/32)*32 (row-major M x K32); the row
// count is padded to a multiple of 32 (packa_bytes accounts for it) so the
// AMX kernel's tail-block tile loads hit in-bounds, all-zero rows.
size_t packa_bytes(int M, int K);
void packa(int M, int K, const void *A_rm, void *dst);  // A_rm is bf16|fp16 per prec
int  kpad(int K);

// ---- Compute ---------------------------------------------------------------
// backend: AUTO/AVX512/AMX/SCALAR. alpha/beta applied on C. The PB encoding
// depends on the backend: either precision + AMX -> PB_AMX
// (packb_amx_bf16/packb_amx_fp16); AVX512 -> precision-specific packb_*.
// M==1 uses the GEMV path and the same AMX packing when AMX is selected.
void gemm_bf16(int M, int N, int K, const bf16 *PA, const bf16 *PB, float *C, int ldc,
               int backend, float alpha = 1.0f, float beta = 0.0f);
void gemm_fp16(int M, int N, int K, const fp16 *PA, const fp16 *PB, float *C, int ldc,
               int backend, float alpha = 1.0f, float beta = 0.0f);

// ---- GEMV ------------------------------------------------------------------
// Packed GEMV is the M=1 specialization of the same kernel. AUTO selects AMX
// when available; NDNN_AMX_GEMV=0 disables AMX GEMV dispatch.
void gemv_bf16(int N, int K, const bf16 *PA, const bf16 *PB, float *C, int backend,
               float alpha = 1.0f, float beta = 0.0f);
void gemv_fp16(int N, int K, const fp16 *PA, const fp16 *PB, float *C, int backend,
               float alpha = 1.0f, float beta = 0.0f);

// ---- Convenience -----------------------------------------------------------
size_t packb_bytes(prec p, int N, int K);
void   packb(prec p, int N, int K, const void *B_rm, void *dst);
void   gemm(prec p, int M, int N, int K, const void *PA, const void *PB, float *C, int ldc,
            int backend, float alpha = 1.0f, float beta = 0.0f);

// Auto backend selection (documented heuristic). amx_available honors NDNN_AMX_OFF.
int auto_backend(prec p, int M, int N, int K);
bool amx_available(prec p);

}  // namespace ndnn
