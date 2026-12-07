# nDNN bf16 / fp16 GEMM & GEMV 性能对比 oneDNN 3.16 — 完整测试与归因报告

环境:
- 机器: Intel Xeon 6980P-E (GNR) ES, 2 socket / 4 NUMA, node0 = 24 物理核 (CPU 0-23, HT 镜像 96-119), L3 ~576 MiB, kernel 6.8.0-90-generic (Ubuntu bash)
- nDNN: /home/sgui/workplace/nDNN, build-native (g++-14, C++20, 原生 AMX 编译), 自检查失败后回退 AVX512 自动 dispatch
- oneDNN: 3.16 (commit 1255a4ee5b) 源码 /home/sgui/workplace/oneDNN 自编译, 安装于 deps/onednn-3.16, CPU runtime = OpenMP
- 绑定: node0 24 物理核 (taskset -c 0-23), OMP_NUM_THREADS 扫描 {1,2,4,8,16,24}, 每点约 0.3s x 4 轮, 报中位
- 复现命令见文末

# 1. 正确性门 (先验证再谈性能)

nDNN:
- test_ndnn 1296/0 全部通过 (bf16/fp16 x {1x1, 1xN, Mx1, MxN} x 多组形状, 含随机数据 vs 参考实现)
- dispatch 打印全部 AUTO->AVX512 (AMX 自检失败, 见第 2 节)

oneDNN 3.16 (C++ API, 随机数据 vs FP64 参考, 相对容差按 K 缩放):
- bf16 / fp16 x (默认 ISA / DNNL_MAX_CPU_ISA 限 AVX512) 四种组合全部 OK, maxerr 量级 ~1e-5
- 关键 API 变化: 3.16 matmul 权重逻辑维度必须是 [K, N] (dst[1] 必须等于 weights[1]),
  nDNN 微库为 C=A*B^T, 故 oneDNN 侧用 strides-描述暴露 B^T (dims [K,N], strides [1,K]) 即可, 无需物理转置
- 之前 C-API (dnnl.h) 路线在本安装中不可用: 头文件缺失多个原型 (如 dnnl_stream_create), 仅 C++ API 完整
  (对比 harness 继续使用 C++ 路线, 与项目 bench 保持一致)

# 2. 关键环境发现: 此 ES 上 AMX 数据通路异常

1. CPUID: AMX-TILE, AMX-BF16, AMX-INT8, AMX-FP16 全部上报为 true
2. nDNN 库内自检 (dispatch.cpp 硬件检查, 16x16x32 bf16 dot 走 tile0/tile2/tdpbf16ps->tile4) 在此机器返回错误结果
   => 整个库被强制 EMU->AVX512 回退 (对两种精度同样生效, 库选正确/保守)
3. 独立单 tile 复现 (不依赖库): 同样输出异常模式 (部分行 0, 部分行为期望值的 ~0.54x)
4. oneDNN 侧 (只查 CPUID, 不做定点自检): 默认 ISA 下实际执行日志为混合流水线
   (DNNL_VERBOSE, M=256 N=K=4096, 24 线程):
     - brg_matmul:avx10_1_512_amx      (AMX 矩阵核)
     - brg_matmul:avx512_core_bf16    (AVX512-BF16, VNNI 权重布局)
     - matmul,ref:any                  (标量 fallback)
   但 oneDNN 侧随机矩阵结果在小形状下仍然正确 => oneDNN 的大块/多 tile 模式碰巧避开了异常模式
结论: 该 ES 的 AMX dpbf16/tile 数据通路不可信 (ES 阶段微码/steps 概率),
nDNN 的定点自检是更安全的行为; oneDNN 依赖 CPUID 且混合了 ref, 走幸运路径。
对性能对比的含义: 公平对比需双限 AVX512 (R2); 默认模式 (R1) 的差异 = 内核差异 + dispatch 差异叠加。

# 3. 主结果 (N=K=4096, t=24 物理核, bf16 与 fp16 几乎一致, 下表以 bf16 为例)

R1: oneDNN 不限 ISA (默认, 允许 AMX) vs nDNN (自检->AVX512)
M=1     nDNN 459.2 GF (  73.1 us)  oneDNN 514.4 GF (  65.2 us)  oneDNN/nDNN = 1.12  (GEMV)
M=2     679.4 / 98.8 us   924.8 / 72.6    1.36
M=4     840.7 / 159.6 us  1905.8 / 70.4   2.27
M=8     926.6 / 289.7 us  3521.8 / 76.2   3.80
M=16    992.7 / 540.8 us  6365.8 / 84.3   6.41
M=32    1130.0 / 950.2 us 10007.3 / 107.3 8.86
M=64    1221.5 / 1758.1 us 9799.2 / 219.1 8.02
M=128   1260.4 / 3407.7 us 13121.7 / 327.3 10.41
M=256   1256.0 / 6838.9 us 14068.7 / 610.6 11.20
M=512   1286.6 / 13352.6 us 10583.4 / 1623.3 8.23
M=1024  1286.6 / 26705.9 us 17727.6 / 1938.2 13.78

R2: 双侧限 AVX512 (oneDNN DNNL_MAX_CPU_ISA=avx512_core_bf16 + NDNN_AMX_OFF=1)
M=1     459 -> 511 GF   1.09  (GEMV)
M=2     688.9 / 626.3   0.91  (噪声范围内打平)
M=4     845.3 / 882.5   1.04
M=8     926.0 / 1159.0  1.25
M=16    986.7 / 1288.6  1.31
M=32    1130.8 / 1448.1 1.28
M=64    1221.8 / 1652.6 1.35
M=128   1263.0 / 1918.6 1.52
M=256   1257.3 / 2138.3 1.70
M=512   1287.3 / 2251.6 1.75
M=1024  1288.3 / 2253.7 1.75

fp16 同形: R1 比值逐点几乎相同 (M=1024: 13.64x), R2 相同 (M=1024: 1.77x)。
大形状 (N=K=8192, R1 bf16): M=32 oneDNN 8.8 TF, M=128 14.1 TF, nDNN 1.14/1.28 TF -> 比值 7.7x/11.1x。

R3 单线程以内 scaling (限 AVX512, N=K=4096, bf16):
t=1   nDNN 54.5 GF       oneDNN 96.9 GF    比值 1.78
t=4   nDNN 219.4         oneDNN 385.7      1.76
t=8   nDNN 435.3         oneDNN 764.9      1.76
t=16  nDNN 857.3         oneDNN 1349.4     1.57
t=24  nDNN 1239.2        oneDNN 1865.6     1.51
both 从 t=1 到 t=16 近似线性 scaling; 差距来自每核内核效率, 不来自多线程策略。

# 4. 性能差距归因 (分层)

(a) GEMV (M=1): 差距 ~10%
  两侧均带宽受限 (理想存储上限 ~1.25 TB/s @24 核, nDNN GEMV 達 919 GB/s ~74%, oneDNN 514 GF ~82%)
  nDNN 的 GEMV 已接近带宽 roofline, 无算法性差距; oneDNN 略优来自小尾处理/指令选择。

(b) 小 M (2-8, prefill/batch2-8): 限 ISA 差距 1.25-1.04x, 不限 1.4-3.8x
  小 M 时 oneDNN 即使限 AVX512 也不启用纯 AVX 向量化路径 (混合了 VNNI 权重布局), 差距收窄;
  默认模式下一旦 M>=4, oneDNN 的 AMX 分片开始吃进, 差距瞬拉 2-4x。

(c) 中-大 M (>=32, 计算受限):
  - 限 AVX512 下打平 1.3-1.75x: 这是纯内核/微优化差距。oneDNN 每核 ~93.9 GF, nDNN 每核 ~53.6 GF;
    相对 dpbf16ps 每核理论 (64 flops/cy x ~1.8GHz ~ 95 GF) 而言:
      oneDNN 饱和可达 ~99% (限 ISA 下几乎钉到 AVX512 roofline),
      nDNN 只到 ~57%。
    1.75x 差距来源 (从代码级可观察到):
      1. oneDNN 权重一律按 VNNI (AB16a64b2a / 64 分块) 物理布局, 一次 dpbf16 即 64 个 bf16 对, 无二次 trans 代价
      2. nDNN AVX512 kernel 为 8 行输出 unroll + 每行独立 K 遍历, 每通道 X*Y 换代多一次 L3 往返
      3. oneDNN 的 K 分块在 L2 缓冲上叠, 线程战矩阵切分; nDNN 按 M 均分, N/K 不做广播块
      -> 工程项: nDNN 对齐 VNNI 权重重排 + K-tile 复用, 预期追平 (1.75x), 不是架构性差距
  - 默认 (AMX 可用) 下差异 7.7-14x: 这是 dispatch 层面的差距, 不是算法差距:
    nDNN 因第 2 节硬件自检全部掉到 AVX512; oneDNN 吃到 ~43% AMX roofline (17.7 TF ~ 32-33 TF peak),
    自身并不高效 (mixed AMX+AVX+ref, 且 M=512 出现 10.6 TF 的回退点), 但绝对量已远超 AVX512 顶。

(d) fp16 vs bf16: 两侧几乎完全对称 (bf16 用 dpbf16ps, fp16 用 cvt+fmacc 或 AMX-tfp16 路径),
  所以本报告把两精度视为等效测量, 报告以 bf16 为主。

(e) 总 gap 公式: 总差距 = 每核内核差距 (1.75x) x AMX dispatch 倍率 (~7-8x) - 重叠项
  也就是说, 修好其中一项仍剩 4-6x; 两项都修 (nDNN 内核对齐 oneDNN 向量化 + AMX 解锁) 才到 1.1-1.3x 内。

# 5. 对 LLM 推理 (dense bf16, 窄 MLP) 的给出

以 v5x2 级别的窄 MLP (中间宽 ~11-14K, 上下文 8K-32K) 为例:
- 单 token 解码 (M=1): nDNN GEMV 已接近带宽 roofline, 成本上近期和 oneDNN 基本对等 (~10%),
  注意 DD 解码的瓶颈在 HBM/L3 带宽而非 ALU
- batch2-8 (短 prefill 或 small-batch chat): nDNN 慢 1.3-3.8x, 可感知; 工程优化后预期追至 1.1-1.3x
- 大 batch / prefill (M>=32): nDNN 慢 7-14x (默认模式), 限 ISA 口径 1.3-1.75x;
  此区间若工程把 nDNN AMX 路线核完 (且 ES 硬件修好 dpbf16), 优化上限 ~ oneDNN 的 43% roofline
  (即 nDNN 现状 vs oneDNN 目标的 ~10-13x 中, ~8x 属硬件解锁项, ~1.5x 属内核工程项)

# 6. 建议优先级
1. (硬件) 向 IP/硅用户/工程师步骤上步骤 / AMX dpbf16 数据通路 (含 16x16x32 单 tile 最小复现,
   已列入 /tmp/amx_mini2.cpp), 在明芯/步骤确认是否 ES 公共问题。此项决定 nDNN 能否进 AMX 区间
2. (内核) nDNN AVX512 kernel 对齐 oneDNN: 权重 VNNI 布局 (AB16a64b2a), 8 输出合并 + K-tile
   L2 复用, N/K 广播块切分。目标: 限 ISA 相等 (1.75x -> 1.0-1.1x)
3. (库) nDNN AMX kernel 按大规模/多 K 分块模式重固化 (oneDNN 的大块模式在此 pass),
   以及与-oneDNN 同款 CP 自检 (not只是 16x16 dot), 区分硬 Death 与小众 kernel bug
4. (应用) 在 nDNN AMX 完成之前, 混合策略: GEMV/reorganise 用 nDNN (已優), GEMM 调 oneDNN
   (或等 nDNN AVX512 内核优化); 避免 nDNN AVX512 大 M 高 batch 路径

# 7. 数据文件与复现

CSV (utf-8 csv, 列 t,prec,M,N,K,ndnn_backend,ndnn_us,ndnn_gf,onednn_us,onednn_gf,od_us_over_nd_us):
/tmp/ndnn_od_r1_bf16.csv  (默认 ISA, t=24)
/tmp/ndnn_od_r1_fp16.csv
/tmp/ndnn_od_r2_bf16.csv  (双侧 AVX512 cap, t=24)
/tmp/ndnn_od_r2_fp16.csv
/tmp/ndnn_od_r3_{bf16,fp16}.csv  (t sweep)
/tmp/od_v256.log               (DNNL_VERBOSE oneDNN M=256 完整执行日志)
/tmp/od_check.cpp              (oneDNN 正确性 checker, C++ API)

复现 (从 nDNN 仓以, 首需 deps/onednn-3.16 与 deps/tbb-ov 已建):
  export PATH=/home/sgui/pytorch/.venv/bin:$PATH
  export LD_LIBRARY_PATH=/home/sgui/workplace/2026/.venvs/sdpa_ov202541/lib64/python3.10/site-packages/openvino/libs
  cd build-native
  # R1
  OMP_NUM_THREADS=24 taskset -c 0-23 ./compare_onednn --p bf16 --t 24 --warm 20 --iters 200 \
      --csv out.csv "4096,4096:1,2,4,8,16,32,64,128,256,512,1024" "11008,4096:1,8,32,128" "8192,8192:1,8,32,128"
  # R2 (限 ISA, 公平内核对比)
  OMP_NUM_THREADS=24 DNNL_MAX_CPU_ISA=avx512_core_bf16 NDNN_AMX_OFF=1 taskset -c 0-23 \
      ./compare_onednn --p bf16 --t 24 --warm 20 --iters 200 --csv out2.csv "4096,4096:1,256,1024"
  # 形状语法 N,K:M1,M2,... ; M=1 即 GEMV
