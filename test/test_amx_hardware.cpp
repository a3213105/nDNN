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
    // Enable XTILEDATA
    unsigned long bitmask = 0;
    long status = syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
    if (status != 0) {
        std::cerr << "Failed to get XCOMP_PERM" << std::endl;
        return 1;
    }
    if (!(bitmask & XFEATURE_MASK_XTILEDATA)) {
        status = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
        if (status != 0) {
            std::cerr << "Failed to enable XTILEDATA" << std::endl;
            return 1;
        }
    }

    // Configure tiles
    tileconfig_t tc = {};
    std::memset(&tc, 0, sizeof(tc));
    tc.palette_id = 1;
    tc.startRow = 0;
    for (int i = 0; i < 8; ++i) {
        tc.colb[i] = 64;
        tc.rows[i] = 16;
    }
    _tile_loadconfig(&tc);

    // Test simple dot product: [1,1,...,1] dot [1,1,...,1] = 32
    uint16_t a[16][32];  // 16 rows x 32 cols
    uint16_t b[16][32];  // 16 rows x 32 cols
    float c[16][16];     // 16 rows x 16 cols

    // Initialize A and B with 1.0 (bf16 representation)
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 32; ++j) {
            a[i][j] = 0x3f80;  // bf16 1.0
            b[i][j] = 0x3f80;  // bf16 1.0
        }
    }

    // Initialize C to 0
    std::memset(c, 0, sizeof(c));

    // Load tiles
    _tile_loadd(0, a, 64);  // A: 16 rows, 64 bytes apart
    _tile_loadd(1, b, 64);  // B: 16 rows, 64 bytes apart
    _tile_zero(2);          // C: zero accumulator

    // Compute dot product
    _tile_dpbf16ps(2, 0, 1);  // C += A * B^T

    // Store result
    _tile_stored(2, c, 64);

    // Check result: each element should be 32.0
    bool pass = true;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            float expected = 32.0f;
            float error = std::abs(c[i][j] - expected);
            if (error > 0.001f) {
                std::cerr << "FAIL: c[" << i << "][" << j << "] = " << c[i][j] 
                          << ", expected " << expected << ", error = " << error << std::endl;
                pass = false;
            }
        }
    }

    if (pass) {
        std::cout << "PASS: All elements correct" << std::endl;
    } else {
        std::cout << "FAIL: Some elements incorrect" << std::endl;
    }

    _tile_release();
    return pass ? 0 : 1;
}
