// oneDNN primitive-desc availability & verbose-overhead probe.
#include <cstdio>
#include <cstring>
#include <chrono>
#include <unordered_map>

#include "dnnl.hpp"
#include <tbb/tbb.h>

using namespace dnnl;

static int try_pd(int M, int N, int K, bool isbf) {
    const memory::data_type dt = isbf ? memory::data_type::bf16 : memory::data_type::f16;
    memory::desc s{{{ M, K }}, dt, memory::format_tag::any};
    memory::desc w{{{ N, K }}, dt, memory::format_tag::any};
    memory::desc d{{{ M, N }}, memory::data_type::f32, memory::format_tag::any};
    const engine eng(engine::kind::cpu, 0);
    try {
        matmul::primitive_desc mmd(eng, s, w, d, primitive_attr(), false);
        return 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "  err(%dx%dx%d %s): %s\n", M, N, K, isbf ? "bf16" : "fp16", e.what());
        return 0;
    }
}

int main(int argc, char **argv) {
    bool bench_mode = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    if (!bench_mode) {
        int Ms[] = {1, 4, 32};
        int Ns[] = {4096, 6144, 8192, 10000, 11008, 12288, 16384, 20000, 32000, 44992};
        int Ks[] = {4096, 8192};
        for (bool isbf : {true, false})
            for (int M : Ms)
                for (int N : Ns)
                    for (int K : Ks)
                        printf("%s %d %d %d -> %s\n", isbf ? "bf16" : "fp16", M, N,
                               K, try_pd(M, N, K, isbf) ? "OK" : "FAIL");
        return 0;
    }
    // bench_mode: 32t, M in {1,8,32} at 4096x4096; measure mean_us per call
    const int t = 32;
    const stream s_keep(engine(engine::kind::cpu, 0));
    (void)s_keep;
    for (int M : {1, 8, 32}) {
        memory::desc md_s{{{ M, 4096 }}, memory::data_type::bf16, memory::format_tag::any};
        memory::desc w{{{ 4096, 4096 }}, memory::data_type::bf16, memory::format_tag::any};
        memory::desc d{{{ M, 4096 }}, memory::data_type::f32, memory::format_tag::any};
        const engine eng(engine::kind::cpu, 0);
        const stream s(eng);
        matmul::primitive_desc mmd(eng, md_s, w, d, primitive_attr(), false);
        memory sc(mmd.src_desc(), eng), wc(mmd.weights_desc(), eng), dc(mmd.dst_desc(), eng);
        std::unordered_map<int, memory> args;
        args[DNNL_ARG_SRC] = sc;
        args[DNNL_ARG_WEIGHTS] = wc;
        args[DNNL_ARG_DST] = dc;
        matmul pr(mmd);
        // warm
        tbb::task_arena ar(t);
        {
            ar.execute([&] {
                for (int i = 0; i < 30; i++) pr.execute(s, args);
            });
        }
        auto a = std::chrono::steady_clock::now();
        {
            ar.execute([&] {
                for (int i = 0; i < 200; i++) pr.execute(s, args);
            });
        }
        auto b = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(b - a).count() / 200;
        printf("M=%d mean=%.1f us\n", M, us);
    }
    return 0;
}
