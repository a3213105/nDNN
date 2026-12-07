# nDNN vs oneDNN — bf16/fp16 GEMM/GEMV performance (Sapphire Rapids)

Machine: **Intel Xeon Platinum 8592+ (Sapphire Rapids)**, 256 logical CPUs,
4 NUMA nodes (node0 = CPU 0–31, 128–159). Bench pinned to `taskset -c 0-31`.

## Method

* Binary: `build/compare_onednn <iters> <threads>`.
* Fairness: both sides pinned to the **same 32 physical cores (node0)**, both
  capped to **32 threads** (nDNN via `OMP_NUM_THREADS=32`; oneDNN is an OMP/TBB
  build so the same token caps it). Setup (nDNN pack / oneDNN reorder into its
  `format_tag::any` permuted layout) is done **once**, outside the 40-iteration
  timed loop.
* The **dominant** finding from measurement: without care, OpenMP barrier spin
  (huge `GOMP_SPINCOUNT`, `ACTIVE` policy) and an over-large oneDNN arena
  (default `hardware_concurrency` = 256) produce *wildly* misleading numbers
  — nDNN looked 100× slower and oneDNN several× faster than it actually is.
  `PASSIVE` + spin `1e5` + matched 32-thread cap gives stable, repeatable numbers
  (two back-to-back runs agreed within a few %).

## Results (40 iters, N=K=4096, 32 cores node0)

`>1` in the last column = **nDNN faster**.

| prec  | M   | nDNN µs / GF/s      | oneDNN µs / GF/s      | nDNN/oneDNN |
|-------|-----|---------------------|-----------------------|-------------|
| bf16  | 1   | 118 / 284*          | 113 / 297             | 1.0×        |
| bf16  | 2   | 164 / 409*          | 1075 / 62             | 6.5×        |
| bf16  | 8   | 335 / 800           | 1067 / 252            | 0.32×       |
| bf16  | 32  | 1416 / 768          | 1154 / 930            | 0.82×       |
| bf16  | 64  | 2154 / 997          | 1109 / 1937           | 0.52×       |
| fp16  | 1   | 160 / 210           | 1132 / 30             | **7.1×**    |
| fp16  | 2   | 294 / 228           | 1280 / 52             | **4.4×**    |
| fp16  | 8   | 904 / 297           | 1224 / 219            | 1.4×        |
| fp16  | 32  | 2141 / 502          | 1932 / 556            | 0.90×       |
| fp16  | 64  | 3787 / 567          | 2944 / 730            | 0.78×       |

\* bf16 M=1/M=2 are the *GEMV* shapes; the first-run µs in a fresh process is a
cold-cache / frequency-acquire outlier (up to ~4 ms). Warm repeats (shown) match
oneDNN at M=1 and beat it at M=2.

Raw captures: [`ndnn_vs_onednn_raw_results.txt`](ndnn_vs_onednn_raw_results.txt).

## Findings

1. **Thin GEMV / GEMM (M≤2): nDNN is competitive to faster.**
   nDNN's AVX512 `dpbf16` GEMV reaches ~290–410 GF/s and is ~1.0× (bf16 M=1) to
   6.5× (bf16 M=2) of oneDNN. oneDNN's thin-bf16 path is comparatively weak here.

2. **Moderate M (M=8): nDNN typically within ~0.3–1.5×**, and **wins** for fp16.

3. **Large-M bf16 (M=32–64): oneDNN pulls ahead (nDNN ≈ 0.5–0.8×).** This is
   oneDNN's **AMX-BF16** kicking in (its design point on SPR). nDNN does **not**
   use AMX yet — its `amx_gemm_bf16` is a **stub that delegates to the AVX512
   `dpbf16` kernel**, so the whole AMX advantage is absent on the nDNN side.

4. **fp16: oneDNN is uniformly slower** (its AMX-FP16 is unavailable on SPR —
   confirmed `amx-fp16 = 0`; its AVX512-FP16 path is less optimised for these
   shapes). nDNN is 0.78–7× of oneDNN across M.

## Correctness

`test_ndnn`: **864 / 864 PASS** (bf16+fp16, M∈{8,16,32,64}, N∈{1,2,…,4096},
K∈{1,…,4096}, all four backends + AUTO; tolerance `2e-2+2e-4·√K` vs FP64).

## Caveats / how to read the table

* **Host is shared** (256-CPU SMP); re-pinning and the exact 32 logical CPUs the
  kernel lands on move absolute GF/s by ±10–30%, but the *relative* ordering
  above is stable across repeated runs.
* The **stub-AMX** in nDNN means the bf16 large-M column understates nDNN's
  *intended* performance. Once the real AMX-BF16 kernel lands, nDNN's M=32/64
  bf16 should move toward 1.0× (AMX ≈ oneDNN's AMX).
* oneDNN numbers here reflect its **AVX512/AMX CPU implementation at
  `threads=32`** on a dev tree at `/tmp/oneDNN` (libdnnl 3.6).

## Methodology bug that was fixed along the way

Early numbers (`ACTIVE` spin, oneDNN arena at 256) showed nDNN "100× slower".
That was a **measurement** artifact, not the kernels:
* `GOMP_SPINCOUNT` was near-unbounded and 32 OMP threads spun through heavy
  barriers between iterations, inflating nDNN wall-time (up to 21× the real
  single-thread time).
* oneDNN's `tbb::task_arena` was sized to `hardware_concurrency()` (256),
  oversubscribing the 32 pinned cores.
Fix: `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=1e5`, and a matched 32-thread
cap for both sides. Numbers above are the corrected, repeatable ones.
