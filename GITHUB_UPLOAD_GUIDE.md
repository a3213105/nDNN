# GitHub上传指南

## 1. 创建GitHub仓库

1. 访问 https://github.com/new
2. 创建新仓库，命名为 `nDNN`
3. 选择 Public 或 Private
4. **不要**初始化 README、.gitignore 或 LICENSE（这些已经存在）
5. 点击 "Create repository"

## 2. 添加远程仓库

```bash
cd /home/sgui/workplace/nDNN
git remote add origin https://github.com/YOUR_USERNAME/nDNN.git
```

将 `YOUR_USERNAME` 替换为你的GitHub用户名。

## 3. 推送到GitHub

```bash
git branch -M main
git push -u origin main
```

## 4. 验证上传

访问你的GitHub仓库页面，确认所有文件都已上传。

## 仓库结构

```
nDNN/
├── .gitignore              # Git忽略文件配置
├── CMakeLists.txt          # CMake构建配置
├── CONTRIBUTING.md         # 贡献指南
├── LICENSE                 # MIT许可证
├── README.md               # 项目说明文档
├── bench/                  # 性能基准测试
│   └── compare_onednn.cpp  # 与oneDNN性能对比
├── docs/                   # 文档目录
│   ├── ndnn_vs_onednn_*.md # 与oneDNN对比报告
│   ├── optimization_*.md    # 优化指南和报告
│   └── perf_32c_vs_onednn_*.md # 性能报告
├── include/ndnn/           # 头文件
│   ├── amx.hpp             # AMX相关定义
│   ├── gemm.hpp            # GEMM接口
│   ├── isa.hpp             # CPU特性检测
│   ├── tile_emu.hpp        # AMX模拟器
│   └── types.hpp           # 类型定义
├── probe/                  # 探测工具
│   ├── amx_config_probe.cpp # AMX配置探测
│   ├── amx_debug.cpp       # AMX调试工具
│   └── isa_probe.cpp       # ISA特性探测
├── src/                    # 源代码
│   ├── dispatch.cpp        # 后端分发
│   ├── gemm_amx_bf16.cpp   # AMX BF16 GEMM
│   ├── gemm_amx_fp16.cpp   # AMX FP16 GEMM
│   ├── gemm_amx_gemv.cpp   # AMX GEMV
│   ├── gemm_avx.cpp        # AVX512 GEMM
│   └── pack.cpp            # 矩阵打包
├── test/                   # 测试代码
│   ├── test_ndnn.cpp       # 主测试套件
│   ├── test_tileconfig.cpp # Tile配置测试
│   └── test_amx_*.cpp      # AMX硬件测试
└── tools/                  # 工具脚本
    ├── analyze.py          # 分析工具
    ├── bw_probe.cpp        # 带宽探测
    └── od_okay.cpp         # oneDNN兼容性检查
```

## 提交信息

初始提交包含：
- 39个文件
- 4954行代码
- 完整的AMX BF16/FP16 GEMM/GEMV实现
- 所有bug修复（VNNI布局、CPUID检测、alpha/beta处理等）
- 完整的测试套件（1346个测试用例）
- 文档和性能报告

## 后续开发

如果需要继续开发：

```bash
# 创建新分支
git checkout -b feature-name

# 进行修改
# ...

# 提交更改
git add .
git commit -m "描述你的更改"

# 推送到GitHub
git push origin feature-name
```

## 注意事项

1. 确保你有GitHub账户
2. 如果使用SSH密钥，将远程URL改为 `git@github.com:YOUR_USERNAME/nDNN.git`
3. 首次推送可能需要GitHub身份验证
4. 仓库已配置为MIT开源许可证