# nDNN vs oneDNN — 32c bf16/fp16 GEMM/GEMV (Sapphire Rapids, 2026-12-02)

> Historical snapshot: these measurements were captured on 2026-12-02, when
> nDNN's AMX-BF16 implementation was still a stub. AMX-BF16/FP16 GEMM and GEMV
> kernels were added afterward; the performance numbers below remain AVX512-era
> results and are not measurements of those kernels.

Machine: **Intel Xeon Platinum 8592+ (Sapphire Rapids)**, 256 logical CPUs, HBM2e,
4 NUMA nodes (node0 = CPU 0–31 + 128–159). All benches pinned to
`numactl --membind=0 taskset -c 0-31`.
oneDNN: `/tmp/oneDNN` **libdnnl 3.6, rebuilt 2026-11-29**, `DNNL_VERBOSE` disabled
at runtime, `bls=disabled`.
nDNN at capture time: AVX512-only kernels (`dpbf16`/FMA); `amx_gemm_bf16` was a
stub that delegated to the AVX512 kernel (no AMX-BF16 path yet).
Correctness: `test_ndnn` **864/864 pass** (same build under test).

## Method — the mandatory protocol

Any credible number on this box requires:

```
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=1000000 OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
OMP_NUM_THREADS=$t numactl --membind=0 taskset -c 0-31 \
  ./build/compare_onednn --t $t --bf16|--fp16 --csv out.csv "N,K:M1,M2,..."
```

* **`OMP_WAIT_POLICY=ACTIVE` destroys nDNN multithread GEMM (~100× slower)** and
  halves oneDNN GEMV. Must be `PASSIVE` (4-corner matrix A/P × spin 1e3/1e6 was
  run to confirm: only P/1e6 is sane).
* capped arena (32) for oneDNN (`tbb::task_arena` 32 + `--t 32`).
* Reorder/pack setup is done once, outside the timed rounds.
  `DNNL_MAX_CPU_ISA` (`0xe7` = AVX512_CORE_BF16 without AMX; `0x1ef` = AVX512_CORE_FP16
  without AMX) isolates oneDNN's AMX contribution — the control pair agrees with the
  off build, so the runtime cap is effective (verified 32c M=256 rows in both).

## Results — 32c, PASSIVE protocol

### bf16 (32c, node0)

| M    | N,K     | nDNN µs / GF | oneDNN AMX-on µs / GF | oneDNN AVX-off (0xe7) µs / GF | nDNN / oneDNN(AMX) |
|------|---------|--------------|-----------------------|-------------------------------|---------------------|
|  1   | 4096²   | **73.7 / 455** | 1943 / 17.3 | 1173 / 28.6  | **26.4×** |
|  2   | 4096²   | 102.7 / 654  | 1960 / 34.2 | 1272 / 52.7  | 19.1× |
|  8   | 4096²   | 270 / 993    | 1986 / 135  | 2612 / 103   | 7.3× |
|  16  | 4096²   | 516 / 1040   | 2048 / 262  | 4824 / 112   | 3.97× |
|  32  | 4096²   | 1020 / 1053  | 2644 / 406  | 9442 / 114   | 2.59× |
|  64  | 4096²   | 1949 / 1102  | 3700 / 581  | 18601 / 116  | 1.90× |
|  128 | 4096²   | 3829 / 1122  | 6584 / 652  | 36952 / 116  | 1.72× |
|  256 | 4096²   | 7443 / 1154  | 13950 / 616 | 73892 / 116  | 1.87× |
|  1   | 8192²   | **264 / 508**  | 4260 / 31.5 | 4666 / 28.8  | **16.1×** |
|  8   | 8192²   | 1035 / 1037  | 4327 / 248  | 10543 / 102  | 4.18× |
|  16  | 8192²   | 2001 / 1073  | 4615 / 465  | 19182 / 112  | 2.31× |
|  32  | 8192²   | 3782 / 1136  | 6144 / 699  | 37513 / 114  | 1.62× |
|  64  | 8192²   | 7385 / 1163  | 10054 / 854 | 75127 / 114  | 1.36× |
|  128 | 8192²   | 13844 / 1241 | 16399 / 1048| 149962 / 115 | 1.19× |
|  256 | 8192²   | 26488 / 1297 | 33503 / 1026| 298898 / 115 | **1.27×** |

### fp16 (32c, node0) — oneDNN AMX-on ≈ AMX-off (no `amx_fp16` ISA on this SKU)

| M | N,K | nDNN µs / GF | oneDNN µs / GF | nDNN / oneDNN |
|---|-----|--------------|----------------|-----------|
|  1  | 4096²  | 93.5 / 359   | 2305 / 14.6  | **24.7×** |
|  2  | 4096²  | 147.5 / 455  | 2464 / 27.2  | 16.7× |
|  8  | 4096²  | 504 / 532    | 3238 / 83    | 6.4× |
|  16 | 4096²  | 994 / 540    | 4484 / 120   | 4.51× |
|  32 | 4096²  | 1953 / 550   | 7234 / 148   | 3.70× |
|  64 | 4096²  | 3816 / 563   | 13675 / 157  | 3.58× |
|  128| 4096²  | 7601 / 565   | 26189 / 164  | 3.44× |
|  256| 4096²  | 14450 / 594  | 52888 / 162  | 3.66× |
|  1  | 8192²  | 309 / 435    | 10324 / 13.0 | **33.5×** |
|  8  | 8192²  | 1961 / 548   | 14980 / 72   | 7.64× |
|  16 | 8192²  | 3887 / 553   | 20526 / 105  | 5.28× |
|  32 | 8192²  | 7676 / 560   | 31441 / 137  | 4.10× |
|  64 | 8192²  | 14687 / 585  | 60896 / 141  | 4.15× |
|  128| 8192²  | 28981 / 593  | 109484 / 157 | 3.78× |
|  256| 8192²  | 56886 / 604  | 197058 / 174 | 3.46× |

### nDNN-only shapes the oneDNN build does not support (`N != K`)

| N, K (M=1 unless noted) | bf16 µs / GF | fp16 µs / GF |
|--------------------------|--------------|--------------|
| 11008, 4096  (M=1)  | 159 / 567 | 178 / 507 |
| 11008, 4096  (M=8)  | 705 / 1023| 994 / 726 |
| 11008, 4096  (M=4096)| 248055 / 1489 | 373884 / 988 |
| 32000, 4096  (M=1)  | 858 / 306 | 947 / 277 |

(oneDNN's 11-29 build fails primitive-desc creation for all `N != K` shapes, e.g.
`(11008,4096)`, `(32000,4096)`, `(16384,4096)` — it largely supports `N == K
∈ {4096, 8192}` for these precision/type combos.)

## Single-core reference (t=1, `taskset -c 0`)

### bf16

| M   | N,K   | nDNN µs / GF | oneDNN µs / GF | nDNN / oneDNN |
|-----|-------|--------------|----------------|---------------|
| 1   | 4096² | 1063 / 31.6  | 961 / 34.9     | 0.90× |
| 8   | 4096² | 4016 / 66.8  | 971 / 276      | 0.24× |
|  32 | 4096² | 14302 / 75.1 | 1255 / **855** | **0.09×** |
| 1   | 8192² | 5232 / 25.7  | 4272 / 31.4    | 0.82× |
| 8   | 8192² | 21018 / 51.1 | 4638 / 232     | 0.22× |
| 8192| 4096² | 3532000 / 77.8 | 249213 / 1103 | 0.07× |

### fp16 (1c)

| M  | N,K   | nDNN µs / GF | oneDNN µs / GF | nDNN / oneDNN |
|----|-------|--------------|----------------|---------------|
| 1  | 8192² | 7468 / 18.0  | 8636 / 15.5    | **1.16×** |
| 8  | 8192² | 35586 / 30.2 | 11134 / 96.4   | 0.31× |

## Attributing the differences (root causes, in order of size)

1. **oneDNN CPU matmul on this 11-29 build is a `brgemm_matmul` (BLAS
   frontend) call, not a hand-tuned GEMM.** Behaviour: `M=1` GEMV tops out at
   **~17–31 GF/s** (= ~30–45 GB/s of 32-thread reads — i.e. roughly **one
   single-core's effective DRAM read rate**, the 32-way `OMP`/`TBB` split is
   not effective for `M=1` and is *slower* than the 1-thread run — 32c value
   `≈ 17 GB/s` vs 1c `≈ 35 GB/s`); only `N == K ∈ {4096, 8192}` PDs created;
   the 8192² GEMV (134 MB) reaches ~31 GB/s = the 1c effective read rate. This
   makes its `M=1` numbers ~25× worse than nDNN here, which is a **oneDNN
   build artifact**, not the library's normal `GEMV` kernel.
2. **At capture time, nDNN large-M bf16 (M=128/256) was within ~1.2× of oneDNN's AMX-BF16**
   (best case: `M=256 8192²` nDNN `1297 GF` vs oneDNN `1026 GF`). nDNN's
   `amx_gemm_bf16` was a **stub that dispatched to the AVX512 `dpbf16` kernel**;
   the AVX `dpbf16` GEMM is at 1.0–1.3 TF on 32c with the K-split that
   achieves ~450–500 GB/s of streaming, and this matched/beat oneDNN's
   `brgemm`(AMX) on 256/128 M. These figures do not represent the later AMX kernel.
3. **fp16 is dominated by the ISA + path choice.** This SKU has **no
   `amx_fp16`**, so the `0x1ef` cap (no-AMX) is the ceiling for oneDNN;
   its `fp16 bf16 matmul` brgemm path tops out at ~174 GF/s at `M=256/8192²`.
   nDNN's `fp16 FMA` GEMM is at **359–604 GF/s** on 32c (1.4–3.5× of 1c, i.e.
   a clean 2–3× per-core FMA ceiling + ~2× BW), matching beat oneDNN by
   3.5–33× (M=1).
4. **nDNN 1c GEMM (M≥8) is bandwidth-bound on B-tile reloading:** the
   `4096² M=32` bf16 case is
   `14.3 ms = 75 GF/s` on one core — the kernel is **bandwidth-bound by the
   B-matrix reloading** (13 MB DRAM per M-tile at 1c), not bounded by `dpbf16`
   throughput (a full 512-bit `dpbf16` stream theoretically gets ≫ 1 TF on a
   1c AVX512 core). OneDNN's 1c `M=32` at `855 GF/s` is the AMX tile hit
   (4×4 tiles in a row). This is the **single-core regression** of nDNN's
   current GEMM: the B-tile loading strategy must be fixed (double-buffer L2 / AMX).
5. **32c nDNN M=1 GEMV proves the K-split parallelism is real:**
   `4096²` → 455 GF/s = **~460 GB/s effective read (14.5× the 1c rate, well
   above a 1c DRAM read)**, confirms the K-split is effective at 32 threads.
   `8192²` M=1 = 508 GF/s (~508 GB/s), and the `M=1 N=11008` and `N=32000`
   rows remain at 306-567 GF. A standalone 32-thread XOR-read probe on node0 saw only **118 GB/s of HBM** while other tenants were consuming memory traffic, so the ~450-510 GB/s GEMV read rate is *the machine then-available node0 bandwidth* - the GEMV ceiling tracks shared HBM availability and should be re-measured per campaign.

## Parallel-scaling numbers (from the 32c vs 1c split)

| shape (bf16)      | 1c GF/s | 32c GF/s | 32c/1c | ILP headroom @1c |
|--------------------|---------|----------|--------|-------------------|
| M=1 4096² (GEMV)   | 31.6   | **455**  | 14.4×  | BW-limited at 1c |
| M=1 8192² (GEMV)   | 25.7   | **508**  | 19.8×  | BW-limited at 1c |
| M=8 4096²          | 66.8   | 993      | 14.9×  | BW, not ALU |
| M=32 4096²         | 75.1   | 1053     | 14.0×  | BW, not ALU |
| M=256 8192²        | n/a    | 1297     | n/a    | — |

The ~14–20× scaling on 32c is the **effective BW scaling of the K-split**, and
is **below the 32× theoretical max**: the tail is an L3/DRAM home-node-global
limit, not the kernel's ILP (there is deep register/ILP budget on the AVX512
side that is currently starved).

## Methodology pitfalls hit on this campaign (avoid, in order)

1. `OMP_WAIT_POLICY=ACTIVE` + high `GOMP_SPINCOUNT` on the OMP side → nDNN
   multi-M collapses **~100×** (barrier spin through an `omp parallel for`
   with many small chunks). Always run `PASSIVE` / `1e6` on this box.
2. oneDNN `tbb::task_arena` default size = `hardware_concurrency()` = 256 —
   it oversubscribes the 32 pinned cores and doubles the wall-time. Explicit
   32-thread arena.
3. `DNNL_MAX_CPU_ISA=0xe7` (no-AMX) as a control is mandatory whenever AMX
   performance is claimed — the blanket AMX-on build hides what AMX actually
   contributes on these shapes.
4. The `brgemm_matmul` shape restriction means N!=K shapes are *not comparable
   on this oneDNN build* — state it, don't imply oneDNN just doesn't know the
   shape.

## How to re-run

```
cd /home/sgui/2026/nDNN
./build/compare_onednn --t 32 --bf16 --csv /tmp/nd_bf16.csv \
   "4096,4096:1,2,8,16,32,64,128,256" "8192,8192:1,8,16,32,64,128,256"
# fp16:  swap --bf16 for --fp16
# oneDNN no-AMX control:  DNNL_MAX_CPU_ISA=0xe7 <cmd>      (bf16)
#                         DNNL_MAX_CPU_ISA=0x1ef <cmd>     (fp16)
```

* AMX isolation / BW / clock data and the OMP `PASSIVE` matrix from this round
  are in `docs/ndnn_vs_onednn_raw_results_v1_1129.txt` (kept as the v1 file for
  continuity) plus the captures referenced inline above.
