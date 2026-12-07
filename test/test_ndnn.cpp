// nDNN : correctness test. Compares the AVX/AUTO (and AMX-alias) results against a
// raw FP64 reference computed over the stored bf16/fp16 input values.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "ndnn/gemm.hpp"

using namespace ndnn;

static int g_pass = 0, g_fail = 0;

// true (fp64) result for one element from the stored integer bit-patterns
template <typename T>
static double ref_elem(const T *A, const T *B, int K, int m, int n, bool bf16) {
    double s = 0.0;
    for (int k = 0; k < K; ++k) {
        float a = bf16 ? bf16u2f(A[(size_t)m * K + k]) : f16u2f(A[(size_t)m * K + k]);
        float b = bf16 ? bf16u2f(B[(size_t)n * K + k]) : f16u2f(B[(size_t)n * K + k]);
        s += (double)a * (double)b;
    }
    return s;
}

template <typename T>
static void run_case(bool isbf, int M, int N, int K, int backend,
                     float alpha = 1.0f, float beta = 0.0f) {
    const char *pnm = isbf ? "bf16" : "fp16";
    const prec p = isbf ? prec::bf16 : prec::fp16;
    std::mt19937 rng(1000 + M * 131 + N * 7 + K + (isbf ? 1 : 0));
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    std::vector<T> A((size_t)M * K), B((size_t)N * K);
    for (auto &x : A) x = isbf ? (T)f2bf16u(d(rng)) : (T)f2f16u(d(rng));
    for (auto &x : B) x = isbf ? (T)f2bf16u(d(rng)) : (T)f2f16u(d(rng));


    int K32 = kpad(K);
    (void)K32;
    const int eff = (backend == AUTO) ? auto_backend(p, M, N, K) : backend;
    const bool amxpb = backend == AUTO ? (eff == AMX)
                                      : (backend == AMX && amx_available(p));
    std::vector<char> PA(packa_bytes(M, K)),
                     PB(amxpb ? packb_amx_bf16_bytes(N, K) : packb_bytes(p, N, K));
    packa(M, K, A.data(), PA.data());
    if (amxpb) {
        if (p == prec::bf16) packb_amx_bf16(N, K, (const bf16 *)B.data(), PB.data());
        else packb_amx_fp16(N, K, (const fp16 *)B.data(), PB.data());
    } else {
        packb(p, N, K, B.data(), PB.data());
    }
    const int ldc = M == 1 ? N : N + 3;
    const float initial = beta == 0.0f ? -1e9f : 0.75f;
    std::vector<float> C((size_t)M * ldc, initial);

    if (M == 1) {
        if (isbf) gemv_bf16(N, K, (const bf16 *)PA.data(), (const bf16 *)PB.data(), C.data(), backend, alpha, beta);
        else gemv_fp16(N, K, (const fp16 *)PA.data(), (const fp16 *)PB.data(), C.data(), backend, alpha, beta);
    } else if (isbf) {
        gemm_bf16(M, N, K, (const bf16 *)PA.data(), (const bf16 *)PB.data(), C.data(), ldc, backend, alpha, beta);
    } else {
        gemm_fp16(M, N, K, (const fp16 *)PA.data(), (const fp16 *)PB.data(), C.data(), ldc, backend, alpha, beta);
    }

    double maxerr = 0.0, maxref = 0.0;
    bool finite = true;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double r = alpha * ref_elem<T>(A.data(), B.data(), K, m, n, isbf) + beta * initial;
            finite = finite && std::isfinite(C[(size_t)m * ldc + n]);
            double e = std::fabs((double)C[(size_t)m * ldc + n] - r);
            maxerr = std::max(maxerr, e);
            maxref = std::max(maxref, std::fabs(r));
        }
    double tol = 2e-2 + 2e-4 * (double)std::max(1.0, std::sqrt((double)K));
    bool ok = finite && maxerr <= tol;
    for (int m = 0; m < M; ++m)
        for (int n = N; n < ldc; ++n) ok = ok && C[(size_t)m * ldc + n] == initial;
    if (ok) ++g_pass; else ++g_fail;
        printf("%-5s M=%-3d N=%-4d K=%-4d be=%-5s alpha=%.2g beta=%.2g maxerr=%.4g maxref=%.4g  %s\n", pnm, M, N, K,
            backend_name(backend), alpha, beta, maxerr, maxref, ok ? "PASS" : "FAIL");
}

int main() {
    int Ms[] = {1, 3, 8, 16, 32, 64};
    int Ns[] = {1, 7, 16, 37, 64, 4096};
    int Ks[] = {8, 32, 40, 97, 1024, 4096};

    printf("=== nDNN correctness: bf16 (AVX512) ===\n");
    for (int m : Ms) for (int n : Ns) for (int k : Ks) run_case<bf16>(true, m, n, k, AVX512);

    printf("=== nDNN correctness: fp16 (AVX512) ===\n");
    for (int m : Ms) for (int n : Ns) for (int k : Ks) run_case<fp16>(false, m, n, k, AVX512);

    printf("=== nDNN correctness: AUTO backend (selects AMX/AVX) ===\n");
    for (int m : Ms) for (int n : Ns) for (int k : Ks) run_case<bf16>(true, m, n, k, AUTO);
    for (int m : Ms) for (int n : Ns) for (int k : Ks) run_case<fp16>(false, m, n, k, AUTO);

    printf("=== nDNN correctness: AMX backend forced (falls back to AVX512 w/o hw) ===\n");
    for (int m : Ms) for (int n : Ns) for (int k : Ks) run_case<bf16>(true, m, n, k, AMX);
    for (int m : Ms) for (int n : Ns) for (int k : Ks) run_case<fp16>(false, m, n, k, AMX);

    printf("=== nDNN correctness: alpha/beta ===\n");
    for (int backend : {AVX512, AUTO, AMX})
        for (int m : {1, 3, 32, 33})
            for (int n : {32, 37}) {
                run_case<bf16>(true, m, n, 40, backend, 0.5f, 2.0f);
                run_case<fp16>(false, m, n, 40, backend, 0.5f, 2.0f);
            }

#if defined(__x86_64__) && !defined(NDNN_AMX_EMU)
    if (amx_available(prec::bf16)) {
        asm volatile("tilerelease" ::: "memory");
        run_case<bf16>(true, 32, 32, 32, AMX);
    }
    if (amx_available(prec::fp16)) {
        asm volatile("tilerelease" ::: "memory");
        run_case<fp16>(false, 32, 32, 32, AMX);
    }
#endif

    printf("\nSUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
