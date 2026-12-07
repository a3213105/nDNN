#!/bin/bash
# nDNN vs oneDNN 32c campaign - protocol: PASSIVE spin 1e6, node0 (taskset 0-31, membind 0), no DNNL_VERBOSE.
set -u
cd /home/sgui/2026/nDNN
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=1000000 OMP_PROC_BIND=close OMP_DYNAMIC=FALSE

S_FULL="4096,4096:1,2,8,16,32,64,128,256 8192,8192:1,8,16,32,64,128,256"
S_NDON="11008,4096:1,8 32000,4096:1"

run() { # tag t maxisa precArg envExtra shape...
  local tag=$1 t=$2 isa=$3 prec=$4 extra=$5; shift 5
  local vf=/tmp/nd_${tag}.csv vflog=/tmp/nd_${tag}.log
  : >"$vflog"
  env DNNL_MAX_CPU_ISA=$isa OMP_NUM_THREADS=$t $extra \
    numactl --membind=0 taskset -c 0-31 \
    ./build/compare_onednn --t "$t" "$prec" --csv "$vf" "$@" >"$vflog" 2>&1
  echo "DONE $tag rows=$(grep -c 'M=' "$vflog")"
}

echo "=== A: 32c bf16 AMX-on (control) ==="
run a32_bf16_amx 32 "" --bf16 "" $S_FULL
echo "=== B: 32c bf16 AMX-off (cap 0xe7) ==="
run a32_bf16_avx 32 0xe7 --bf16 "" $S_FULL
echo "=== C: 32c fp16 AMX-on ==="
run a32_fp16_amx 32 "" --fp16 "" $S_FULL
echo "=== D: 32c fp16 AMX-off (cap 0x1ef) ==="
run a32_fp16_avx 32 0x1ef --fp16 "" $S_FULL
echo "=== E: 32c nDNN-only GEMV heavy shapes (OD pd unsupported N!=K) ==="
run a32_nd_only 32 "" --bf16 "SKIP_OD=1" $S_NDON
run a32_nd_only_f 32 "" --fp16 "SKIP_OD=1" $S_NDON
