<div align="center">

# QCS8550 W8A16 Decoder Block

**面向 Qualcomm QCS8550 / SM8550（Hexagon v73 HTP）的单量化 Transformer Decoder Block 原生实现**

[核心特性](#核心特性) •
[量化路线](#支持硬件与量化路线) •
[快速开始](#快速开始) •
[性能基线](#实测性能基线) •
[仓库结构](#仓库结构) •
[验收与证据](#验收与证据归档) •
[工程规范](#工程规范与文档)

</div>

---

## 项目简介

本仓库实现运行在 Qualcomm QCS8550 / SM8550（Hexagon v73，HMX + HVX 128B）上的**单个量化 Decoder Block**，覆盖短 KV Decode（`L = 0..511`）、长 KV Decode（`L = 3968..4095`）与 `T512` Prefill + 1 步 Decode（消费已提交 KV）三种验证场景。

> **范围声明**：本仓库仅针对单个量化 Decoder Block 的原生 DSP/FastRPC 内核、数值契约与运行期稳定性，**不声称完整 LLM 模型的端到端 token 吞吐**，也不包含 QNN 图转换、GGML 或整模型生成工具。

---

## 核心特性

- **双路线严格隔离**：同一仓库并存默认动态路线（`dynamic_a16_v1`）与对齐 QNN 的固定编码路线（`qnn_aligned_fixed_a16_v1`），所有固定路线改动须通过 `dynamic_a16_v1` `114/114` 函数反汇编逐字节零回退检验。
- **HMX + HVX + DMA 协同流水**：
  - 7 路投影使用 HMX 整数矩阵乘 + 分平面 `Blocks32` 累加（拒绝全量 INT64 中间矩阵），配合 `CHUNK256` 生产者-消费者队列重叠 HMX 计算与 3-worker HVX 重量化。
  - 权重加载采用同步 DMA（`DMA_SYNC`）并遵循 `qurt_mem_cache_clean` 与完成静默契约。
  - 4-worker 并行激活打包（`ACTPAR`）+ `load_activation_rows` 全寄存器驻留（零 HVX 栈 spill）。
  - SwiGLU 与 QK 查表采用 `128B` 对齐 VTCM Gather LUT（`Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh`）与每 worker 独占 scratch。
- **事务化资源所有权与失败原子性**：`HMX -> Prefill -> Projector -> Block -> Session` 四层生命周期管理（`BUILDING / READY / CLEANUP_PENDING`），确保 `qurt_thread_join` 与 DMA 静默前不释放资源；失败调用绝不提交输出或推进 KV 长度。
- **独立 Scalar Oracle 与逐码验证**：保留独立参考实现、原始舍入/饱和与 fallback 契约，不通过放宽阈值换取加速。

---

## 支持硬件与量化路线

| 维度 | `dynamic_a16_v1`（默认动态路线） | `qnn_aligned_fixed_a16_v1`（对齐 QNN 固定编码路线） |
| --- | --- | --- |
| 目标硬件 | QCS8550 / SM8550（Hexagon v73，128B HVX + HMX） | QCS8550 / SM8550（Hexagon v73，128B HVX + HMX） |
| 权重 / 激活 | 逐输出通道 signed INT8 / 逐 token signed INT16 | 对齐 QNN 固定量化参数的 INT8 权重 / U16 激活 |
| KV Cache | FP32 | 固定量化编码（支持 KV Panel 排布） |
| 默认执行栈 | HMX 投影 + 预取 HVX Attention（`L>=64` 4-worker）+ 8-token Prefill 分块 + 4-worker FFN 量化 | `-DDECODER_BLOCK_FIXED_T512` 默认启用硬件原生 HVX 优化栈（`Blocks32` + `DMA_SYNC` + `ACTPAR` 寄存器驻留 + SwiGLU/RMS/RoPE/Softmax/AV/Input 无 Guard 原生 `qf32` + 4-worker 并行 Add/Commit） |
| 源码子树 | `src/dynamic/`、`tests/dynamic/`、`tools/dynamic/` | `src/fixed/`、`tests/fixed/`、`tools/fixed/` |

---

## 快速开始

### 1. 环境依赖

- **Qualcomm Hexagon SDK** `6.6.0.0`（含 Hexagon Tools `19.0.07` 与 Android NDK `r25c`）
- **Python** `3.8+`、`GCC/G++`、WSL 路径转换工具（`wslpath`）
- **真机运行**：已连接 QCS8550 设备，且须通过 `--transport TRANSPORT_ID` 显式指定设备（运行器拒绝隐式选设备）

### 2. 仓库检查与单元测试

```bash
# 校验三子树目录约束与文档规范
python3 tools/common/check_repository.py

# 运行全量宿主机/构建契约测试
bash tests/run_all.sh

# 运行固定路线核心 C 单元与故障注入测试
bash tests/fixed/unit/test_fixed_prefill_destroy.sh
bash tests/fixed/unit/test_fixed_decode_hmx.sh
bash tests/fixed/unit/test_fixed_qk_pipeline.sh
bash tests/fixed/unit/test_fixed_prefill.sh
```

### 3. 构建 DSP 与 Host 产物

所有生成物统一输出到 `build/`，源码目录保持干净：

```bash
# 1) 默认动态路线（dynamic_a16_v1）
bash scripts/build.sh build/default

# 2) 动态路线分段归因构建（--profile 仅用于分段归因，不作正式壁钟结论）
bash scripts/build.sh build/profile --profile

# 3) 动态路线 HVX 投影参考构建（显式 opt-in）
bash scripts/build.sh build/hvx-reference -DDECODER_BLOCK_LINEAR_HVX

# 4) 对齐 QNN 固定路线 T512 默认构建（仅需 3 个宏，MAX / TURBO 按需二选一）
bash scripts/build.sh build/fixed-t512-max \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 \
    -DDECODER_BLOCK_FIXED_T512 \
    -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX

bash scripts/build.sh build/fixed-t512-turbo \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 \
    -DDECODER_BLOCK_FIXED_T512 \
    -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO

# 5) 宿主机 C++ 参考程序（dynamic 路线）
g++ -std=c++17 -O2 -ffp-contract=off tools/dynamic/decoder_block_ref.cpp \
    -o build/decoder_block_ref
```

### 4. 准备输入与真机运行

大型权重与张量不入库，外部输入哈希登记在 `artifacts/input-sources.sha256` 与 `artifacts/manifest.sha256`：

```bash
# 生成设备输入镜像（自动校验全部可用 SHA-256）
python3 tools/dynamic/prepare_inputs.py MODEL_SAFETENSORS WEIGHT_DIRECTORY \
    ROPE_TABLE_F32 HIDDEN_DIRECTORY build/inputs

# Smoke 快速验证
python3 tools/common/run_device.py --transport TRANSPORT_ID --build build/default \
    --inputs build/inputs --output build/device-smoke --mode smoke
python3 tools/common/verify_bundle.py build/device-smoke

# Formal 正式采集（每场景 1 次预热 + 5 次记录重复）与验收汇总
python3 tools/common/run_device.py --transport TRANSPORT_ID --build build/default \
    --inputs build/inputs --output build/device-formal --mode formal
python3 tools/dynamic/run_reference.py build/inputs build/reference
python3 tools/common/summarize.py build/device-formal build/reference build/summary
```

固定路线宿主机参考（结果仅供参考，限制见 [contracts/fixed/qnn_aligned_numeric.md](./contracts/fixed/qnn_aligned_numeric.md)）：

```bash
python3 tools/fixed/qnn_candidates.py MODEL build/device-inputs/weights.bin build/qnn-candidates
python3 tools/fixed/run_qnn_reference.py build/device-inputs build/qnn-candidates \
    build/qnn-short --policy fp64_combined_half_away --scene short
```

---

## 实测性能基线

以下为 QCS8550 真机上 `qnn_aligned_fixed_a16_v1` **单 Decoder Block `T512` Prefill** 完整调用壁钟时间（`R9–R15` 为严格 `fp64` bit-exact 契约 `288/288 EXACT`，`Plan B` 及之后为硬件原生 HVX `qf32` 契约，可随时通过 `-DDECODER_BLOCK_FIXED_T512_STRICT` 切回严格参考栈）：

| 里程碑 | 关键优化栈 | MAX T512 P50 | TURBO T512 P50 | 精度契约与校验 |
| --- | --- | ---: | ---: | --- |
| R9 基线 | `COPY4` + `RMS_HVX_SUM` + `CHUNK256` + `FFN_GROUP=4` | `80.871 ms` | — | 严格 `fp64`（`288/288 EXACT`） |
| R10 | + `DMA_SYNC` 权重同步搬运 | `71.461 ms` | `79.822 ms` | 严格 `fp64`（`288/288 EXACT`） |
| R11 | + `ACTPAR` 4-worker 并行激活打包 | `68.975 ms` | — | 严格 `fp64`（`288/288 EXACT`） |
| R12 | + `SWIGLU_VTCM_LUT`（128B 对齐 VTCM Gather） | `62.107 ms` | `69.776 ms` | 严格 `fp64`（`288/288 EXACT`） |
| R14 | + `QK_VTCM_LUT` + 四层事务生命周期硬化 | `61.481 ms` | `69.039 ms` | 严格 `fp64`（`288/288 EXACT`） |
| R15 | + `COMMIT_OPT` 4-worker 并行提交 | `60.340 ms` | `67.310 ms` | 严格 `fp64`（`288/288 EXACT`） |
| R15 (`9f25497`) | 严格 `fp64` bit-exact 完整栈（`-DDECODER_BLOCK_FIXED_T512_STRICT`） | `59.952 ms` | `67.134 ms` | 严格 `fp64`（`288/288 EXACT`） |
| Plan B (`ef01dca`) | + 无 Guard 原生 `qf32`（SwiGLU/RMS/RoPE/Softmax/AV/Input）+ 并行 Add | `40.741 ms` | `46.198 ms` | 原生 `qf32`（`SNR 84.8–102.9 dB` / `cos > 0.999999998`） |
| **当前默认（`034f5fb`）** | **+ QK 4-row 128B HVX VTCM 打包 + Softmax 4-row 零 False Sharing + Input/KV HVX** | **`34.852 ms`** | **`38.362 ms`** *(单次 5 重复)* | **原生 `qf32`（相对 `ef01dca` 36/36 `0 diff`）** |

> **测量边界与诚实声明**：
> - 以上为单 Decoder Block 的真机单快照 `2×ABBA` 实测壁钟（`ADVISORY`：设备未锁频），**不代表完整模型吞吐**。
> - 默认 `-DDECODER_BLOCK_FIXED_T512` 已切换为硬件原生 HVX `qf32` 量化契约（`prefill.hidden_out.u16` `max_err = 2 ULP`、`SNR = 84.76 dB`），静态直接调用栈子计大幅降至 main **`3776 B / 8192 B`**、worker **`2184 B / 4096 B`**（外部 SDK/libc 符号运行期栈高水位仍为 `UNVERIFIED`）。
> - 详细历史数据与归因见 [docs/performance-baseline.md](./docs/performance-baseline.md) 及 `docs/fixed/review/`。

---

## 仓库结构

`src/`、`tools/`、`tests/`、`contracts/`、`docs/` 下的每个文件必须严格归属 `common/`、`dynamic/`、`fixed/` 三棵子树之一，由 `tools/common/check_repository.py` 强制校验：

```text
.
├── AGENTS.md                 # SM8550 NPU 工程约束与红线
├── .agents/                  # V0.4.0 自包含 7-Skill 体系、知识库与静态审计工具
├── scripts/
│   └── build.sh              # 统一 FastRPC 构建与构建身份记录脚本
├── src/
│   ├── common/               # 共用块 API、HVX 点积、IDL
│   ├── dynamic/              # dynamic_a16_v1 DSP / Host / RPC 实现
│   └── fixed/                # qnn_aligned_fixed_a16_v1 DSP / Host / RPC 实现
├── tools/
│   ├── common/               # run_device / verify_bundle / summarize / stack_audit / compare_disassembly
│   ├── dynamic/              # 动态路线输入准备与参考运行器
│   └── fixed/                # 固定路线宿主参考与 QNN 证据工具
├── tests/                    # 单元、构建契约、探针与 run_all.sh
├── contracts/                # 权重/激活/量化/验收契约定义
├── artifacts/                # 外部输入与归档 SHA-256 清单（不存大文件）
└── docs/                     # 架构、设计、性能基线与评审证据
```

---

## 验收与证据归档

`tools/common/summarize.py` 按 `contracts/dynamic/acceptance.json`（详见 [contracts/dynamic/acceptance.md](./contracts/dynamic/acceptance.md)）逐项判定结果包并生成 `verdict.tsv`，任一门禁不满足即非零退出（smoke 包不会通过正式验收）。

通过验收的结果包应归档至仓库外，并将清单行登记到 `artifacts/manifest.sha256` 后复验：

```bash
python3 tools/common/evidence.py pack build/device-formal build/summary ARCHIVE.tar.gz
python3 tools/common/evidence.py verify ARCHIVE.tar.gz build/reference
```

---

## 工程规范与文档

- 架构与设计：[docs/architecture.md](./docs/architecture.md) • [docs/design.md](./docs/design.md) • [docs/provenance.md](./docs/provenance.md)
- 性能与布局迁移：[docs/performance-baseline.md](./docs/performance-baseline.md) • [docs/common/layout-migration.md](./docs/common/layout-migration.md)
- NPU 工程红线与 Agent 体系：[AGENTS.md](./AGENTS.md) • [.agents/README.md](./.agents/README.md)
