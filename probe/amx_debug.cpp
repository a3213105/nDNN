// nDNN : AMX 硬件检查调试程序
#include <cstdio>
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

// bf16 转换函数
inline float bf16u2f(uint16_t u) {
    uint32_t f = ((uint32_t)u) << 16;
    return *reinterpret_cast<float*>(&f);
}

// AMX 初始化
inline bool amx_init_one() {
    unsigned long bitmask = 0;
    long status = ::syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
    if (0 != status) {
        printf("amx_init_one: ARCH_GET_XCOMP_PERM failed (status=%ld)\n", status);
        return false;
    }
    if (bitmask & XFEATURE_MASK_XTILEDATA) {
        printf("amx_init_one: XTILEDATA already enabled (bitmask=0x%lx)\n", bitmask);
        return true;
    }
    status = ::syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
    if (0 != status) {
        printf("amx_init_one: ARCH_REQ_XCOMP_PERM failed (status=%ld)\n", status);
        return false;
    }
    status = ::syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
    if (0 != status) {
        printf("amx_init_one: second ARCH_GET_XCOMP_PERM failed (status=%ld)\n", status);
        return false;
    }
    bool ok = (bitmask & XFEATURE_MASK_XTILEDATA) != 0;
    printf("amx_init_one: XTILEDATA enabled=%s (bitmask=0x%lx)\n", ok ? "yes" : "no", bitmask);
    return ok;
}

// 配置 tile
inline bool amx_configure() {
    struct tileconfig_t {
        uint8_t palette_id;
        uint8_t reserved[15];
        uint16_t colb[16];
        uint8_t rows[16];
    } tc = {};
    tc.palette_id = 1;
    for (int i = 0; i < 8; ++i) {
        tc.colb[i] = 64;
        tc.rows[i] = 16;
    }
    _tile_loadconfig(&tc);
    printf("amx_configure: tileconfig loaded\n");
    return true;
}

// 硬件检查
bool hardware_check() {
    printf("\n=== hardware_check ===\n");

    // 初始化 AMX
    if (!amx_init_one()) {
        printf("hardware_check: AMX init failed\n");
        return false;
    }

    // 配置 tile
    if (!amx_configure()) {
        printf("hardware_check: AMX configure failed\n");
        return false;
    }

    // 准备测试数据
    alignas(64) uint16_t a[16][32] = {};
    alignas(64) uint16_t b[16][32] = {};
    alignas(64) float c[16][16] = {};

    constexpr uint16_t av[] = {0x3f80, 0x3f00, 0xbf80, 0x4000};  // 1.0, 0.5, -1.0, 2.0
    constexpr uint16_t bv[] = {0x4000, 0x3f80, 0x3f00, 0x3e80};  // 2.0, 1.0, 0.5, 0.25

    for (int i = 0; i < 16; ++i)
        for (int k = 0; k < 32; ++k) {
            a[i][k] = av[(i + 2 * k) & 3];
            b[i][k] = bv[(i + k) & 3];
        }

    printf("hardware_check: test data prepared\n");

    // 执行 AMX 计算
    printf("hardware_check: executing AMX instructions...\n");
    _tile_zero(4);
    _tile_loadd(0, a, 64u);
    _tile_loadd(2, b, 64u);
    _tile_dpbf16ps(4, 0, 2);
    _tile_stored(4, c, 64u);
    printf("hardware_check: AMX instructions executed\n");

    // 验证结果
    printf("hardware_check: verifying results...\n");
    int errors = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            float expected = 0.0f;
            for (int k = 0; k < 32; ++k)
                expected += bf16u2f(a[i][k]) * bf16u2f(b[j][k]);

            if (c[i][j] != expected) {
                if (errors < 10) {
                    printf("hardware_check: ERROR at [%d][%d]: got %.6f, expected %.6f\n",
                           i, j, c[i][j], expected);
                }
                errors++;
            }
        }
    }

    if (errors == 0) {
        printf("hardware_check: SUCCESS (all 256 results correct)\n");
    } else {
        printf("hardware_check: FAILED (%d errors out of 256)\n", errors);
    }

    return errors == 0;
}

int main() {
    printf("=== nDNN AMX Hardware Check Debug ===\n");

    bool ok = hardware_check();

    printf("\n=== Summary ===\n");
    printf("AMX hardware check: %s\n", ok ? "PASS" : "FAIL");

    return ok ? 0 : 1;
}