# nDNN — bf16 / fp16 GEMV & GEMM micro-library (AMX + AVX512)

A small, self-contained C++20 library for matrix multiply at **bf16 / fp16**
(A precision-16 inputs → **float32** output), targeting **Intel Sapphire Rapids**
(Xeon 8592+) with a dispatch between:

* **AMX-BF16**  — tiled BF16 GEMM (`tdpbf16ps`) and AVX512 GEMV on the AMX layout
* **AMX-FP16**  — tiled FP16 GEMM (`tdpfp16ps`) and AVX512 GEMV on the AMX layout
* **AVX512-BF16 / AVX512-FP16** — `_mm512_dpbf16_ps` / `_mm512_cvtpb_ps` + FMA
* **AVX512** — fallback when AMX is unavailable or disabled

and a **oneDNN comparison** benchmark (links a local `libdnnl.so.3.6`).

> **Status:** AMX-BF16 and AMX-FP16 kernels are implemented. Dispatch checks CPU
> features and tile-state permission; it does not run a numeric self-check.
> Correctness is covered by native and scalar tile-emulation builds. The
> historical benchmark reports below measure the AVX512 implementation.

## Runtime ISA check on this machine

| ISA unit | Present? |
|---|---|
| `amx-tile` / `amx-bf16` / `amx-int8` | CPUID: yes |
| `amx-fp16` | CPUID: yes |
| `avx512f,bw,vl,vnni,bf16,fp16` | yes |

On a supported AMX system, AUTO selects AMX
for BF16/FP16 GEMM at `M>=8` and GEMV at `M==1`; other small-M GEMM shapes use
AVX512. AMX GEMV can be disabled with `NDNN_AMX_GEMV=0`; `NDNN_AMX_OFF=1`
disables AMX dispatch entirely.

AMX packed weights use two 16-column tiles per 32-column block, with each tile
laid out as `[k-pair][column][pair-lane]`. Weights packed by older versions
using the former row-major AMX layout must be repacked. Select the packing
format using `auto_backend()` or `amx_available()` before calling GEMM.

## Layout

```
include/ndnn/
  types.hpp       bf16/fp16 = uint16_t; scalar f<->half conversions (RNE)
  isa.hpp         isa::caps detect()  (amx_*, avx512*)  + capability getters
  amx.hpp         AMX init (arch_prctl XFEATURE), tile palette config
  gemm.hpp        GEMM/GEMV API, precision-specific AMX packers, auto_backend()
src/
  types.cpp       scalar conversions (f2bf16u uses RNE rounding)
  isa.cpp         capability init
  pack.cpp        A pad (kpad) + B 16-col k-pair pack (bf16) / per-k pack (fp16)
  gemm_avx.cpp    AVX512 bf16 (dpbf16) + fp16 (cvt+fma) GEMM, OpenMP-parallel
  gemm_amx_bf16.cpp  AMX-BF16 tiled GEMM
  gemm_amx_fp16.cpp  AMX-FP16 tiled GEMM
  gemm_amx_gemv.cpp  AVX512 GEMV on the AMX weight layout
  dispatch.cpp    kpad / backend_name / auto_backend / gemm / packb dispatch
bench/
  compare_onednn.cpp   nDNN-vs-oneDNN GEMM/GEMV benchmark
probe/
  isa_probe.cpp    print detected ISA + backend-choice table
test/
  test_ndnn.cpp    correctness vs FP64 reference (both precisions, GEMM and GEMV)
docs/              this report + raw benchmark output
```

## Build

```
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j8
```

`CMakeLists.txt` uses GCC for the ISA intrinsics. To select gcc-14 explicitly:

```
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_BUILD_TYPE=Release
```

The AVX512 and AMX TUs are compiled as
separate OBJECT libraries with their own `-m...` flags so they never leak into
baseline TUs:

* `ndnn_ov`  : `-mavx512f -mavx512bw -mavx512vl -mavx512bf16 -mavx512fp16 -mf16c -mfma`
* `ndnn_amx_ov`: `-mavx512f -mavx512bw -mavx512vl -mavx512bf16 -mamx-tile -mamx-bf16 -mamx-fp16`

Targets: `ndnn` (static), `test_ndnn`, `isa_probe`, `compare_onednn`.

## Correctness

```
taskset -c 0-31 ./test_ndnn
# native AMX requires CPU feature support and tile-state permission
```

The suite covers bf16/fp16, M in `{1,3,8,16,32,64}`, N in `{1,7,16,37,64,4096}`,
and K in `{8,32,40,97,1024,4096}`. `M=1` calls the explicit GEMV API. To exercise
AMX kernel logic without AMX hardware, configure with `-DNDNN_AMX_EMU=ON`; this
uses scalar tile emulation and is for correctness only, not performance.

Tolerance: `2e-2 + 2e-4*sqrt(K)` absolute error against an FP64 reference.

## Performance (nDNN vs oneDNN)

```
taskset -c 0-31 ./compare_onednn <iters> <threads>
```

Run on 32 pinned cores (NUMA node0), `OMP_NUM_THREADS=<threads>` for both sides.
Full results: `docs/ndnn_vs_onednn_report.md`.

**Highlights (32 cores, N=K=4096, bf16/fp16):**

| prec | M   | nDNN GF/s | oneDNN GF/s | nDNN/oneDNN |
|------|-----|-----------|-------------|-------------|
| bf16 | 8   | ~800      | ~1500       | ~0.5× |
| bf16 | 64  | ~997      | ~1900       | ~0.5×–0.8× |
| fp16 | 1–8 | 210–297   | 30–250      | **1.4×–7× (nDNN wins thin fp16)** |
| fp16 | 64  | ~567      | ~730        | ~0.78× |

These are historical AVX512-path measurements from before the AMX kernels were
implemented. They do not measure the current AMX kernels. See the report for
the original benchmark environment and full table.

## TODO

* L3-optimal 2D blocking for the AVX512 kernel (currently the B block stays
  L2-resident; a proper M×N tile would cut DRAM traffic further for large M).
