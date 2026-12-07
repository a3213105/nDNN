// nDNN vs oneDNN : bf16/fp16 GEMV (M=1) & GEMM micro-benchmark on Sapphire Rapids.
//
// Fairness contract (both sides pay for setup OUTSIDE the timed loop, so steady-state
// compute is compared like-for-like):
//   nDNN   : pack A (pad K->32) + B (k-pair 16-col) once, then time the pre-packed kernel.
//   oneDNN : build the matmul primitive_desc with format_tag::any (its optimal permute)
//            and reorder the raw A/B into the concrete layout once, then time
//            primitive.execute. Both run inside an arena/thread cap of `--t`.
//   GFLOPS = 2*M*N*K / mean_us * 1e-3.
//
// Usage:
//   compare_onednn [--t 32] [--bf16] [--fp16] [--iters min] [--csv out.csv]
//       [N,K:M1,M2,...] ...
//   Run pinned to one NUMA node with numactl; OMP_NUM_THREADS must equal --t.
//   Optional: DNNL_MAX_CPU_ISA (e.g. AVX512_CORE_BF16 / AVX512_CORE_F16) to cap
//   oneDNN's ISA; DNNL_VERBOSE=1 DNNL_VERBOSE_FILE=... to log oneDNN instruction isas.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "dnnl.hpp"
#include "ndnn/gemm.hpp"

#include <tbb/tbb.h>
#include <omp.h>

using namespace dnnl;
using namespace ndnn;

// ------------------------------- helpers -------------------------------------
static long long now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Cap oneDNN's ISA via DNNL_MAX_CPU_ISA (int isa bits or name). 0xe7=avx512_core_bf16
// (no AMX), 0x1ef=avx10_1_512/avx512_core_fp16 (no AMX-bf16/fp16), default: all.
static void set_max_isa() {
    const char *v = getenv("DNNL_MAX_CPU_ISA");
    if (!v || !*v) return;
    cpu_isa t;
    if (strcasecmp(v, "avx512_core_bf16") == 0)
        t = cpu_isa::avx512_core_bf16;
    else if (strcasecmp(v, "avx512_core_fp16") == 0)
        t = cpu_isa::avx512_core_fp16;
    else if (strchr(v, 'x') || isdigit((unsigned char)v[0]))
        t = (cpu_isa)std::strtol(v, nullptr, v[0] == '0' ? 16 : 10);
    else
        return;
    if (t != cpu_isa::isa_default) set_max_cpu_isa(t);
    int eff = (int)get_effective_cpu_isa();
    fprintf(stderr, "[oneDNN] max_isa_req=%s effective=0x%x amx=%s bf16_512=%s\n", v, eff,
            eff >= 0x22f ? "on" : "off", eff >= 0xe7 ? "on" : "off");
}

// Time the callable: 1 mid warmup (exercised twice), 1 timed probe, then
// median-of-rounds.  Rounds = 4, iters chosen so each round is ~target_us.
// Returns {"us", "gf", "median_us"} semantics via out params.
template <typename F>
static double bench_loop(F f, int min_iter, long long target_us, double &median_us,
                         long long &total_probe) {
    f();
    f();
    long long pa = now_us();
    f();
    long long pb = now_us();
    int iters = (int)std::llround((double)target_us / std::max(pb - pa, 1LL));
    iters = std::max(min_iter, std::min(iters, 500));
    std::vector<long long> rounds;
    for (int r = 0; r < 4; ++r) {
        long long a = now_us();
        for (int i = 0; i < iters; ++i) f();
        long long b = now_us();
        rounds.push_back(b - a);
    }
    std::nth_element(rounds.begin(), rounds.begin() + rounds.size() / 2, rounds.end());
    long long med = rounds[rounds.size() / 2];
    long long tot = 0;
    for (auto x : rounds) tot += x;
    median_us = (double)med / iters;
    total_probe = (pb - pa) / iters;
    return (double)tot / (4 * iters);
}

struct Hold {  // keep buffers alive while loop captures them
    std::vector<uint16_t> A, B;
    std::vector<char> PA, PB;
    std::vector<float> C;
};

// ------------------------------- nDNN ----------------------------------------
static double bench_ndnn(int M, int N, int K, int min_iter, int t, bool isbf,
                         int backend, double &median_us, std::string &be_tag) {
    const prec p = isbf ? prec::bf16 : prec::fp16;
    std::mt19937 rng(1234 + M * 7 + N + K * 3 + (isbf ? 0 : 1));
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    Hold h;
    h.A.resize((size_t)M * K);
    h.B.resize((size_t)N * K);
    for (auto &x : h.A) x = isbf ? f2bf16u(d(rng)) : f2f16u(d(rng));
    for (auto &x : h.B) x = isbf ? f2bf16u(d(rng)) : f2f16u(d(rng));
    int eff = (backend == AUTO) ? auto_backend(p, M, N, K) : backend;
    be_tag = backend == AUTO ? std::string("AUTO->") + backend_name(eff)
                             : std::string(backend_name(eff));
    h.PA.resize(packa_bytes(M, K));
    // AMX uses the 32x32 tile layout for both 16-bit precisions.
    const bool amxpb = backend == AUTO ? (eff == AMX)
                                      : (backend == AMX && amx_available(p));
    h.PB.resize(amxpb ? packb_amx_bf16_bytes(N, K) : packb_bytes(p, N, K));
    packa(M, K, h.A.data(), h.PA.data());
    if (amxpb && isbf) packb_amx_bf16(N, K, h.B.data(), h.PB.data());
    else if (amxpb) packb_amx_fp16(N, K, h.B.data(), h.PB.data());
    else packb(p, N, K, h.B.data(), h.PB.data());
    h.C.assign((size_t)M * N, 0.f);
    long long probe;
    double mean =
        bench_loop([&] { gemm(p, M, N, K, h.PA.data(), h.PB.data(), h.C.data(), N, backend); },
                   min_iter, 300000, median_us, probe);
    (void)t;  // nominal; omp threads come from OMP_NUM_THREADS
    return mean;
}

// ------------------------------ oneDNN ---------------------------------------
struct OD {
    matmul::primitive_desc mmd;
    memory src_c, wgt_c, dst_c;
    matmul pr;
    std::unordered_map<int, memory> args;
};

static double bench_onednn(int M, int N, int K, int min_iter, int t, bool isbf,
                           double &median_us) {
    const memory::data_type dt = isbf ? memory::data_type::bf16 : memory::data_type::f16;
    std::mt19937 rng(1234 + M * 7 + N + K * 3 + (isbf ? 7 : 13));
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<uint16_t> A((size_t)M * K), B((size_t)N * K);
    for (auto &x : A) x = isbf ? f2bf16u(d(rng)) : f2f16u(d(rng));
    for (auto &x : B) x = isbf ? f2bf16u(d(rng)) : f2f16u(d(rng));

    const engine eng(engine::kind::cpu, 0);
    const stream s(eng);
    memory::desc src_any_md{{{ M, K }}, dt, memory::format_tag::any};
    // oneDNN >=3.12-ish matmul expects the weight tensor in logical dims [K, N]
    // (dst[dims[1]] must match weights[dims[1]]). Our raw weights are stored
    // [N, K] row-major; expose that layout to oneDNN via strides (K outer,
    // stride 1 -> the transpose of the stored B, semantically B'[k][n]=B[n][k])
    // so that dst = A * B' == A * B^T. No physical copy needed.
    const int64_t wgdims_[2] = {K, N}, wgstr_[2] = {1, (int64_t)K};
    const std::vector<int64_t> wgdims(wgdims_, wgdims_ + 2), wgstr(wgstr_, wgstr_ + 2);
    memory::desc wgt_any_md(wgdims, dt, memory::format_tag::any);
    memory::desc dst_any_md{{{ M, N }}, memory::data_type::f32, memory::format_tag::any};
    OD od;
    try {
        od.mmd = matmul::primitive_desc(eng, src_any_md, wgt_any_md, dst_any_md,
            primitive_attr(), false /*allow_empty*/);
    } catch (const std::exception &e) {
        fprintf(stderr, "oneDNN: no matmul for M=%d N=%d K=%d %s: %s\n", M, N, K,
               isbf ? "bf16" : "fp16", e.what());
        median_us = -1;
        return -1.0;
    }
    od.src_c = memory(od.mmd.src_desc(), eng);
    od.wgt_c = memory(od.mmd.weights_desc(), eng);
    od.dst_c = memory(od.mmd.dst_desc(), eng);
    {  // reorder raw -> concrete (setup, excluded from timing)
        memory src_raw(memory::desc{{{ M, K }}, dt, memory::format_tag::ab}, eng, A.data());
        memory wgt_raw(memory::desc(wgdims, dt, wgstr), eng, B.data());
        const reorder::primitive_desc rsp(src_raw, od.src_c);
        const reorder::primitive_desc rwp(wgt_raw, od.wgt_c);
        reorder(rsp).execute(s, src_raw, od.src_c);
        reorder(rwp).execute(s, wgt_raw, od.wgt_c);
    }
    od.pr = matmul(od.mmd);
    od.args[DNNL_ARG_SRC] = od.src_c;
    od.args[DNNL_ARG_WEIGHTS] = od.wgt_c;
    od.args[DNNL_ARG_DST] = od.dst_c;
    long long probe;
    double mean = bench_loop([&] {
        if (t <= 1) {
            od.pr.execute(s, od.args);
        } else {
            tbb::task_arena a(t);
            a.execute([&] { od.pr.execute(s, od.args); });
        }
    }, min_iter, 300000, median_us, probe);
    return mean;
}

// ------------------------------- driver --------------------------------------
static void parse_shapes(const std::string &spec, int &N, int &K, std::vector<int> &Ms) {
    auto comma = spec.find(',');
    auto colon = spec.find(':');
    N = std::atoi(spec.c_str());
    K = std::atoi(spec.c_str() + comma + 1);
    Ms.clear();
    for (size_t i = colon + 1;;) {
        size_t j = spec.find(',', i);
        int v = std::atoi(spec.c_str() + i);
        Ms.push_back(v);
        if (j == std::string::npos) break;
        i = j + 1;
    }
}

int main(int argc, char **argv) {
    int t = 32, min_iter = 20;
    bool need_bf16 = true, need_fp16 = false;
    std::vector<std::string> shapes;
    std::string csvfile;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--t") t = std::atoi(argv[++i]);
        else if (a == "--iters") min_iter = std::atoi(argv[++i]);
        else if (a == "--bf16") { need_bf16 = true; need_fp16 = false; }
        else if (a == "--fp16") { need_fp16 = true; need_bf16 = false; }
        else if (a == "--csv") csvfile = argv[++i];
        else shapes.push_back(a);
    }
    omp_set_num_threads(t);
    set_max_isa();
    if (shapes.empty()) {  // default suite
        shapes = {"4096,4096:1,2,8,32,64", "11008,4096:1,8,32", "8192,8192:1,8,32,64"};
    }

    FILE *csv = stdout;
    bool have_csv = false;
    if (!csvfile.empty()) {
        csv = fopen(csvfile.c_str(), "w");
        have_csv = true;
        fprintf(csv, "t,prec,M,N,K,ndnn_backend,ndnn_us,ndnn_gf,onednn_us,onednn_gf,od_us_over_nd_us\n");
    }
    fprintf(stdout,
            "\n=== nDNN vs oneDNN | t=%d min-iter=%d | OMP_NUM_THREADS=%s DNNL_MAX_CPU_ISA=%s ===\n",
            t, min_iter, getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "(unset)",
            getenv("DNNL_MAX_CPU_ISA") ? getenv("DNNL_MAX_CPU_ISA") : "(unset-AMX-on)");

    for (int s = 0; s < (int)shapes.size(); ++s) {
        int N = 0, K = 0;
        std::vector<int> Ms;
        parse_shapes(shapes[s], N, K, Ms);
        for (int idx = 0; idx < 2; ++idx) {
            bool isbf = (idx == 0);
            bool want = isbf ? need_bf16 : need_fp16;
            if (!want) continue;
            const char *pc = isbf ? "bf16" : "fp16";
            const long long target_us = 200000;  // ~0.2-0.3s per measurement
            (void)target_us;
            for (int M : Ms) {
                double nd_med, od_med;
                std::string be_tag;
                double nd = bench_ndnn(M, N, K, min_iter, t, isbf, AUTO, nd_med, be_tag);
                double od = (getenv("SKIP_OD") && getenv("SKIP_OD")[0])
                                ? -1.0
                                : bench_onednn(M, N, K, min_iter, t, isbf, od_med);
                if (od < 0) od_med = -1.0;
                double gf_nd = nd > 0 ? 2.0 * M * N * K / nd / 1e3 : 0;
                double gf_od = od > 0 ? 2.0 * M * N * K / od / 1e3 : 0;
                double ratio = (nd > 0 && od > 0) ? od / nd : -1;  // <1 => nDNN faster
                printf("  [%c] M=%4d N=%5d K=%5d  %-14s ndnn %9.3fus %8.1fGF | onednn %9.3fus %8.1fGF | od/nd x%.3f | med %.2f/%.2f us\n",
                        isbf ? 'B' : 'F', M, N, K, be_tag.c_str(), nd, gf_nd, od, gf_od, ratio,
                        nd_med, od_med);
                if (csv != stdout)
                    fprintf(csv, "%d,%s,%d,%d,%d,%s,%.3f,%.2f,%.3f,%.2f,%.4f\n", t, pc, M, N,
                            K, be_tag.c_str(), nd, gf_nd, od, gf_od, ratio);
            }
        }
    }
    if (csv != stdout) fclose(csv);
    return 0;
}
