// nDNN : ISA feature probe (prints the strategy table used by README/auto_backend).
#include <cstdio>
#include <initializer_list>
#include "ndnn/gemm.hpp"
#include "ndnn/isa.hpp"
using namespace ndnn;
int main() {
    const isa::caps c = isa::get();
    printf("avx512  f=%d bw=%d vl=%d vnni=%d bf16=%d fp16=%d\n", c.avx512f, c.avx512bw, c.avx512vl,
           c.avx512vnni, c.avx512bf16, c.avx512fp16);
    printf("amx     tile=%d bf16=%d fp16=%d int8=%d\n", c.amx_tile, c.amx_bf16, c.amx_fp16,
           c.amx_int8);
    printf("amx usable bf16=%d fp16=%d\n", amx_available(prec::bf16),
           amx_available(prec::fp16));
    for (int m : {1, 4, 8, 16, 32, 64})
        printf("  auto_backend bf16 M=%d N=4096 K=4096 -> %s\n", m,
               backend_name(auto_backend(prec::bf16, m, 4096, 4096)));
    for (int m : {1, 8, 32})
        printf("  auto_backend fp16 M=%d N=4096 K=4096 -> %s\n", m,
               backend_name(auto_backend(prec::fp16, m, 4096, 4096)));
    return 0;
}
