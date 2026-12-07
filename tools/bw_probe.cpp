// DRAM read-BW probe. Pin externally: numactl --membind=0 taskset -c 0-31
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <immintrin.h>
#include <omp.h>

int main(int argc, char **argv) {
    long long size_mb = argc > 1 ? std::atoll(argv[1]) : 1024;
    size_t bytes = (size_t)size_mb << 20;
    std::vector<uint8_t> buf(bytes, 1);

    int t = omp_get_max_threads();
    size_t chunk = bytes / (size_t)t / 64 * 64;
    double sink = 0;

    auto run = [&]() {
        double x = 0.0;
#pragma omp parallel
        {
            size_t beg = (size_t)omp_get_thread_num() * chunk, end = beg + chunk;
            for (size_t i = beg; i + 64 <= end; i += 64) {
                uint64_t w[8];
#pragma GCC unroll 8
                for (int q = 0; q < 8; q++)
                    w[q] = *reinterpret_cast<const uint64_t *>(buf.data() + i + q * 8);
                x += (double)(w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[4] ^ w[5] ^ w[6] ^ w[7]);
            }
        }
        sink += x;
    };
    run();
    auto a = std::chrono::steady_clock::now();
    const int R = 10;
    for (int r = 0; r < R; r++) run();
    auto b = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(b - a).count();
    printf("BW_read=%.1f GB/s (t=%d, iter_bytes=%zu)\n", (double)bytes * R / sec / 1e9, t, bytes);
    (void)sink;
    return 0;
}
