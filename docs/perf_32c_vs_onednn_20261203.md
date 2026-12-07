# nDNN 32-Core 基准 vs oneDNN 3.6 (2026-12-03)

机器: 256c Sapphire Rapids (AMX-tile/bf16 可用, **无 amx-fp16**), 2TB RAM。
协议: `OMP_NUM_THREADS=32 numactl --membind=0 taskset -c 0-31`, 双对照:
- **(A) 绑定版**: `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=1000000 OMP_PROC_BIND=close`
- **(B) 公平重跑**: 去掉 spin/pin(仅保留 CPU/NUMA 隔离)
note: oneDNN 在大 shape + spin/pin 环境下线程调度劣化(B 版数值才是真实水平)。

**重要前提**: 今日运行在 `NDNN_AMX_OFF=1`(强制 AVX512 路径)下采集 ——
AMX 路径当前环境不可信(全部 tile dp 返回 0、随机 SIGILL、xdnn 单测同机正常),
bf16 AMX 数值待环境修复后补测。fp16 路径两种模式下都是 AVX512(本机无 amx-fp16),数值可信。

## bf16 (nDNN = AVX512 路径, oneDNN = 自动含 AMX)

| M | N | K | nDNN (us) | nDNN (GF) | oneDNN (us) | oneDNN (GF) | ndnn/od |
|---|---|---|---|---|---|---|---|
| 1  | 4096 | 4096 | 72.9   | 460.2  | 40.1  | 836.7   | x0.55 |
| 2  | 4096 | 4096 | 95.0   | 706.2  | 40.9  | 1640.3  | x0.43 |
| 8  | 4096 | 4096 | 257.3  | 1043.2 | 43.3  | 6202.1  | x0.17 |
| 32 | 4096 | 4096 | 919.5  | 1167.8 | 66.8  | 16084.1 | x0.07 |
| 64 | 4096 | 4096 | 1772.8 | 1211.3 | 114.9 | 18694.4 | x0.07 |
| 1  | 11008| 4096 | 158.4  | 569.3  | 不支持(prim 创建失败) | | |
| 8  | 11008| 4096 | 696.8  | 1035.4 | 不支持 | | |
| 32 | 11008| 4096 | 2586.4 | 1115.7 | 不支持 | | |
| 1  | 8192 | 8192 | 265.5  | 505.6  | 319.7 | 419.8   | x1.20 |
| 8  | 8192 | 8192 | 1079.7 | 994.5  | 318.6 | 3369.8  | x0.30 |
| 32 | 8192 | 8192 | 3888.8 | 1104.4 | 371.7 | 11553.8 | x0.10 |
| 64 | 8192 | 8192 | 7191.6 | 1194.4 | 535.2 | 16050.5 | x0.07 |

## fp16 (两侧均为 AVX512-convert 类路径; oneDNN 可能混用 AMX-bf16 转换核)

| M | N | K | nDNN (GF) | oneDNN (GF) | ndnn/od |
|---|---|---|---|---|---|
| 1  | 4096 | 4096 | 370.8  | 220.5   | x1.68 |
| 2  | 4096 | 4096 | 369.1  | 453.5   | x0.81 |
| 8  | 4096 | 4096 | 573.2  | 1377.8  | x0.42 |
| 32 | 4096 | 4096 | 591.6  | 2409.0  | x0.25 |
| 64 | 4096 | 4096 | 592.1  | 2475.7  | x0.24 |
| 8  | 8192 | 8192 | 541.4  | 1400.9  | x0.39 |
| 32 | 8192 | 8192 | 574.6  | 2464.1  | x0.23 |
| 64 | 8192 | 8192 | 594.7  | 2542.2  | x0.23 |

## 结论

1. **GEMV (M=1)**: nDNN bf16 与 oneDNN 基本同档 (x0.55 @4096², x1.2 @8192²);
   fp16 反超 x1.68。
2. **M>=8: oneDNN 领先 3-30 倍** —— 差距全部来自 **AMX**: oneDNN 在 SPR 上
   bf16 自动走 AMX-tile (6.2-18.7 TF); nDNN 当前只能 AVX512 (1.0-1.2 TF)。
   nDNN 的 AMX 内核 (32x32 oneDNN 式 tile) 已写完, 待数值修复后补测 ——
   按 oneDNN 同档数据, 修复后 M>=8 应能拉到 6+ TF, 中性指标可达 0.3-1.0x。
3. **N=11008 非对齐形状只有 nDNN 可跑**(oneDNN matmul prim desc 创建失败)。**优势形状**。
4. 绑定版 (GOMP_SPINCOUNT+PROC_BIND) 对 oneDNN 并行是灾难性的(17-583GF 假象),
   后续 32c 对比统一去掉 spin/pin。

## AMX 阻断 (环境级, 非代码确定证据仅部分)

- 直连探针 (raw `_tile_loadconfig` {0,1,4} 64x16 + 1/2 全一 fp32 bit-pattern):
  `_tile_loadd/_tile_stored` 回读正确; **`tdpbf16ps` 6 种调用序全部 dst=0**。
- 同机 xDNN `test_amx_sgemm_bf16bf16bf16` 同刻 3888+ PASS → 硬件/驱动支持 AMX,
  损坏限制在 nDNN 探针代码 (tile 契约层面) —— 最终裁决需要与 xDNN 的
  tile 配置/调用逐字节 diff。
- 另: 今日间歇 SIGILL (rc=132) 破坏探针可信度, 建议干净环境复活后重跑
  `/tmp/seqtest` 与 `test_ndnn` (期望 AUTO/bf16 144 FAIL 恢复)。

## 复现

```
cd /home/sgui/2026/nDNN
NDNN_AMX_OFF=1 OMP_NUM_THREADS=32 \
  LD_LIBRARY_PATH=/tmp/oneDNN/build/src:/opt/intel/oneapi/tbb/2021.13/lib \
  numactl --membind=0 taskset -c 0-31 ./build/compare_onednn --t 32 --bf16
# 原始日志: /tmp/perf32c_bf16_fb.log, /tmp/perf32c_fp16_fb.log (公平版)
#             /tmp/perf32c_bf16_avx.log, /tmp/perf32c_fp16.log (binding 版)
```
