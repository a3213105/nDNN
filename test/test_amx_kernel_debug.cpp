#include <iostream>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <asm/prctl.h>

#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif
#ifndef XFEATURE_MASK_XTILEDATA
#define XFEATURE_MASK_XTILEDATA (1ul << XFEATURE_XTILEDATA)
#endif

#pragma pack(push, 1)
struct tileconfig_t {
    uint8_t palette_id;
    uint8_t startRow;
    uint8_t reserved[14];
    uint16_t colb[16];
    uint8_t rows[16];
};
#pragma pack(pop)

int main() {
    std::cout << "Step 1: Enable XTILEDATA" << std::endl;
    unsigned long bitmask = 0;
    syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
    if (!(bitmask & XFEATURE_MASK_XTILEDATA)) {
        syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
    }
    std::cout << "XTILEDATA enabled" << std::endl;

    std::cout << "Step 2: Configure tiles" << std::endl;
    tileconfig_t tc = {};
    std::memset(&tc, 0, sizeof(tc));
    tc.palette_id = 1;
    tc.startRow = 0;
    for (int i = 0; i < 8; ++i) {
        tc.colb[i] = 64;
        tc.rows[i] = 16;
    }
    _tile_loadconfig(&tc);
    std::cout << "Tiles configured" << std::endl;

    std::cout << "Step 3: Allocate matrices" << std::endl;
    const int M = 32, N = 32, K = 32;
    const int ldc = 64;
    uint16_t *A = new uint16_t[M * K * 2];
    uint16_t *B = new uint16_t[K * N];
    float *C = new float[M * ldc];
    std::cout << "Matrices allocated" << std::endl;

    std::cout << "Step 4: Initialize matrices" << std::endl;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < K; ++j) {
            A[i * K * 2 + j * 2] = 0x3f80;
        }
    }
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < N; ++j) {
            B[i * N + j] = 0x3f80;
        }
    }
    std::memset(C, 0, M * ldc * sizeof(float));
    std::cout << "Matrices initialized" << std::endl;

    std::cout << "Step 5: Zero accumulators" << std::endl;
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
    std::cout << "Accumulators zeroed" << std::endl;

    std::cout << "Step 6: Main K loop" << std::endl;
    const size_t arow = (size_t)K * 64;
    const uint8_t *a0 = (const uint8_t *)A;
    const uint8_t *a1 = a0 + (size_t)16 * arow;
    const uint8_t *bbase = (const uint8_t *)B;
    float *c0 = C;

    for (int ks = 0; ks < K; ++ks) {
        std::cout << "  ks = " << ks << std::endl;
        const uint8_t *kb = bbase + (size_t)ks * 2048;
        const uint8_t *ka0 = a0 + (size_t)ks * 64;
        const uint8_t *ka1 = a1 + (size_t)ks * 64;

        std::cout << "    Loading tiles..." << std::endl;
        _tile_loadd(0, ka0, (unsigned)arow);
        _tile_loadd(1, ka1, (unsigned)arow);
        _tile_loadd(2, kb, 64u);
        _tile_loadd(3, kb + 1024, 64u);
        std::cout << "    Tiles loaded" << std::endl;

        std::cout << "    Computing dot products..." << std::endl;
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
        std::cout << "    Dot products computed" << std::endl;
    }

    std::cout << "Step 7: Store results" << std::endl;
    _tile_stored(4, c0, ldc * 4u);
    _tile_stored(5, c0 + 16, ldc * 4u);
    _tile_stored(6, c0 + 16 * ldc, ldc * 4u);
    _tile_stored(7, c0 + 16 * ldc + 16, ldc * 4u);
    std::cout << "Results stored" << std::endl;

    std::cout << "Step 8: Check results" << std::endl;
    bool pass = true;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float expected = 32.0f;
            float error = std::abs(C[i * ldc + j] - expected);
            if (error > 0.001f) {
                std::cerr << "FAIL: C[" << i << "][" << j << "] = " << C[i * ldc + j] 
                          << ", expected " << expected << ", error = " << error << std::endl;
                pass = false;
            }
        }
    }

    if (pass) {
        std::cout << "PASS: 32x32x32 GEMM correct" << std::endl;
    } else {
        std::cout << "FAIL: 32x32x32 GEMM incorrect" << std::endl;
    }

    delete[] A;
    delete[] B;
    delete[] C;

    _tile_release();
    return pass ? 0 : 1;
}
