# qnn_aligned_fixed_a16_v1 路线参数

本附录只记录 fixed 路线的差异参数；跨路线流程见 [../SKILL.md](../SKILL.md)。门值、阈值与开关清单以权威来源为准，本文是 2026-12-16 快照，**使用前重新核对**。

## 范围与标识

- 路线标识：`qnn_aligned_fixed_a16_v1`，必须显式传 `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16`；不带该开关时构建的是 dynamic 路线。
- 属于本路线：`src/fixed/`、`tools/fixed/`、`tests/fixed/`、`contracts/fixed/`、`docs/fixed/`。
- 共享代码：`src/common/`（`decoder_block.h`、`linear_hvx.c/.h`、`qcs_decoder_block.idl`）。两条路线是两个独立 DSP 程序（不同 `.so`），不是同一二进制内的运行时分支。
- 名称中的 "QNN-aligned" 表示逐张量对齐 QNN 在 HTP 上的执行结果，**不表示调用官方 QNN**。

## IDL 语义重载

两条路线共用同一 IDL（open/close/load/run/truncate/read_kv/write_kv）与同一 `decoder_block_response` 信封，但语义按路线重载：

| 方法 | dynamic | fixed |
| --- | --- | --- |
| `load(weight, constants)` | FP32 常量镜像（gamma/bias/RoPE 表） | QFX1 编码 profile（编码表 + 常量码值 + cos/sin 段） |
| `run(rows, hidden, y)` | `rows=1..512`，`y` 为 FP32 | 恒 `rows=1`，`y` 为 U16 码值 |
| `write_kv` | 恒返回 `DECODER_BLOCK_ARGUMENT`（占位） | 真实实现，写入归档的 U16 KV 前缀 |
| `read_kv` | 导出 FP32 KV | 导出 U16 码值 |
| `backend=2` | 表示 HMX 投影 | 表示 FIXED 路线本身 |

`backend` 的含义只能靠 `build-identity.txt` 的 `route` 字段区分，跨路线比较时必须同时记录 route。唯一共用的数据/算术接口点是 hidden 输入与 `decoder_linear_dot` 整数内核（`src/common/linear_hvx.c`）。

## 数值与编码

- 编码关系：`real = scale × (code + offset)`，激活逐张量 U16，KV 转 U8；量化边界冻结在图中。
- 投影权重为逐输出行 S8，激活为逐张量单值 encoding（`ENCODING_BYTES` 定长布局，换算核只接受单个 encoding）。
- 验收对 QNN 真机输出判定，门值从 [qnn_aligned_acceptance.json](../../../../contracts/fixed/qnn_aligned_acceptance.json) 与 [qnn_aligned_numeric.json](../../../../contracts/fixed/qnn_aligned_numeric.json) 读取，**不要求逐码一致**——这与 dynamic 对自身 CPU 参考的逐字节要求不同。
- 舍入策略、具名假设与限制见 [qnn_aligned_numeric.md](../../../../contracts/fixed/qnn_aligned_numeric.md)。

## 场景与性能状态

- 覆盖 short 与 long decode；fixed DSP 侧无 prefill 实现。T512 prefill 与后续 decode 的共用 KV 契约已裁定（容量 4096 + C4096 编码），见 [qnn-prefill-kv-contract](../../../../docs/fixed/specs/2026-12-10-qnn-prefill-kv-contract.md)。
- 性能目标状态以 [qnn_target.json](../../../../contracts/fixed/qnn_target.json) 为准：`balanced` 档的 short 与 long 已 `qualified: true` 并有 `baseline_ms`；`balanced` 的 prefill 与整个 `latency` 档仍 `PENDING`；两个档的 `allowed_gap` 均为 `null`，因此场景上限 `baseline_ms × (1 + allowed_gap)` 不可计算。已登记耗时仍为 ADVISORY（时钟未锁）。采集、复算与晋级流程见 [qnn-performance-collection](../../qnn-performance-collection/SKILL.md)。
- 正式采集配置冻结在 [qnn_collection.json](../../../../contracts/fixed/qnn_collection.json)，采集任务清单见 [qnn-target-collection.md](../../../../docs/fixed/qnn-target-collection.md)。

## 开关

权威来源是 `scripts/build.sh` 的 `case` 分支与 route 校验段。**该白名单在 2026-12-16 → 12-17 之间从 20 个扩到 39 个开关**，本文是 2026-12-17 快照，使用前必须重新读取脚本。

以下均带 `-DDECODER_BLOCK_FIXED` 前缀（`_T512_DUMP` / `_NEXT_DUMP` 带 `=1..17`）：

- 路线与归因：`-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16`、`--profile`
- T512 基础：`_T512`
- T512 AV：`_T512_AV_PREFIX`、`_T512_AV_BLOCK_LUT`、`_T512_AV_LUT_WIDE`（依赖 `_T512_AV_BLOCK_LUT`）、
  `_T512_AV_PANEL`、`_T512_KV_PANELS`
- T512 投影：`_T512_PROJ_PRECOMPUTE`、`_T512_PROJ_INTEGER`、`_T512_PROJ_CACHED`、`_T512_PROJ_DIRECT`、`_T512_PROJ_HVX`、`_T512_PROJ_DETAIL_PROFILE`
- T512 输入与并行：`_T512_INPUT_HVX`、`_T512_INPUT_PARALLEL`、`_T512_PARALLEL_ROWS`、`_T512_FFN_GROUP=[48]`
- T512 QK / softmax / SwiGLU：`_T512_QK_INTEGER`、`_T512_QK_BLOCK_LUT`、`_T512_SCORE_LUT`、
  `_T512_SOFTMAX_DIRECT_LOOKUP`、`_T512_SWIGLU_INTEGER`
- T512 RoPE：`_T512_ROPE_MAP`、`_T512_ROPE_INPLACE`、`_T512_ROPE_COS_INTEGER`、`_T512_ROPE_SIN_INTEGER`
- T512 dump：`_T512_DUMP`、`_NEXT_DUMP`
- 非 T512 投影与 QK：`_HMX_PROJ`、`_PROJ_FAST_CODE`、`_PROJ_MULTIPLIER_CACHE`、`_QK_FAST_CODE`、`_QK_UNROLL4`、`_QK_REDUCE4`、`_QK_HEADPAIR`、`_QK_PREFETCH`
- 非 T512 softmax / attention / 其他：`_SOFTMAX_LUT`、`_SOFTMAX_LUT_MAX_HVX`、`_SOFTMAX_FAST_CODE`、`_SOFTMAX_RECIP_SUM`、`_ATTN_SCALE_MASK_LUT`、`_ROPE_MUL_CACHE`、`_PERF_BURST`

脚本强制的依赖与互斥（违反即 `usage` 退出）：

- route 为 fixed 时，`profile` 数组只允许上列 fixed 开关、`-DDECODER_BLOCK_PROFILE` 与 route 开关；**dynamic 侧变体与 AB 开关一律不允许与 fixed 共存**。
- fixed 路线不得带 `-DDECODER_BLOCK_HMX` / `-DDECODER_BLOCK_LINEAR_HVX`。
- `_T512_AV_PREFIX`、`_T512_AV_BLOCK_LUT`、`_T512_AV_PANEL`、`_T512_PROJ_PRECOMPUTE`、`_T512_INPUT_HVX`、`_T512_SCORE_LUT`、`_T512_QK_INTEGER`、`_T512_SWIGLU_INTEGER`、`_T512_ROPE_MAP` 需 `_T512`。
- `_T512_PROJ_INTEGER` 需 `_T512_PROJ_PRECOMPUTE`；`_T512_PROJ_CACHED` 需 `_T512_PROJ_INTEGER`；`_T512_PROJ_HVX` 需 `_T512_PROJ_CACHED`。
- `_T512_PROJ_DIRECT` 与 `_T512_PARALLEL_ROWS` 需 `_T512` 且 `_T512_PROJ_CACHED`，且不得同时开 `_T512_PROJ_HVX` 或 `_T512_PROJ_DETAIL_PROFILE`。
- `_T512_INPUT_PARALLEL` 需 `_T512_PARALLEL_ROWS`；`_T512_KV_PANELS` 需 `_T512_AV_PREFIX`。
- `_T512_FFN_GROUP` 需 `_T512` 且不得开 `_T512_DUMP`。
- `_T512_PROJ_DETAIL_PROFILE` 需 `_T512_PROJ_PRECOMPUTE` 且 host 为 `profile.c`。
- `_T512_QK_BLOCK_LUT` 需 `_T512_QK_INTEGER`；`_T512_ROPE_INPLACE` 需 `_T512`；`_T512_ROPE_COS_INTEGER` 与 `_T512_ROPE_SIN_INTEGER` 需 `_T512_ROPE_MAP`。
- `_HMX_PROJ` 与 `_T512` 互斥，且与 `_PROJ_MULTIPLIER_CACHE` 互斥。
- `_SOFTMAX_FAST_CODE` 与 `_SOFTMAX_LUT_MAX_HVX` 需 `_SOFTMAX_LUT`；`_SOFTMAX_RECIP_SUM` 需 `_SOFTMAX_FAST_CODE`。
- `_QK_REDUCE4` 需 `_QK_UNROLL4`；`_QK_HEADPAIR` 需 `_QK_REDUCE4`。
- `_T512_DUMP` 与 `_NEXT_DUMP` 互斥，且都需 `_T512`。

构建侧差异：fixed 额外注入 `-DFIXED_THREADS`（只有 DSP 有 worker 线程，不是 host 开关）；`FIXED_T512` 时再加 `-DFIXED_PREFILL_SOFTMAX` 并编译 `fixed_prefill*.c`；`FIXED_T512` 或 `FIXED_HMX_PROJ` 时校验并链接 HexKL micro，`fixed_prefill_hmx.c` 以 `-mhmx` 编译。`build-identity.txt` 的 `performance_profile` 由 fixed 开关拼接（如 `regression_default_softmax_lut_qk_reduce4`），`FIXED_PERF_BURST` 时为 `qnn_burst_vote`。

## 构建隔离（强制）

fixed 路线的任何代码改动都必须保证 **dynamic 默认构建的反汇编产物与改动前逐字节一致**，用 `tools/common/compare_disassembly.py` 验证（对应测试 `common.unit.test_compare_disassembly`）。这是为了防止 fixed 的数值语义污染默认 dynamic 路线。该检查不在 `scripts/build.sh` 内，必须显式执行。

## 证据与归档

- 证据目录：`docs/fixed/evidence/`、`docs/fixed/plans/`、`docs/fixed/specs/`。
- 设备证据通过 `artifacts/qnn-evidence/<name>.tar.gz` 登记，并用 `tools/fixed/qnn_evidence.py verify` 校验身份与完整性；不在文档中直接粘贴原始输出。
- 归档与报告的对应关系以报告内登记的 SHA-256 与 `artifacts/manifest.sha256` 核对为准，不以文件名推断。

## 测试选择

从仓库根目录运行：`PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest <模块名>`。

| 变更 | 必须选择的验证 |
| --- | --- |
| `scripts/build.sh`、fixed 开关白名单或构建契约 | `common.test_build_contract`；涉及反汇编隔离时加 `common.unit.test_compare_disassembly` |
| fixed route 判定、契约导入 | `fixed.test_import_qnn_numeric_contract`、`fixed.unit.test_fixed_route` |
| DSP kernel（attention / softmax / QK / proj / RoPE / RMSNorm / SwiGLU） | `tests/fixed/unit/` 下对应 `.c` + `.sh`（如 `test_fixed_attention_lut.sh`、`test_fixed_softmax_lut.sh`、`test_fixed_qk_fast_code.sh`、`test_fixed_proj_multiplier_cache.sh`、`test_fixed_rmsnorm_exact.sh`、`test_fixed_next_swiglu_exact.sh`、`test_hvx_reduce4.sh`）；没有直接测试时新增回归测试 |
| 编码、线性层、QNN codec | `tests/fixed/unit/test_qnn_codec.sh`、`test_qnn_linear.cpp`、`test_fixed_kernels.cpp` |
| T512 prefill 内核与 HMX 生命周期 | `tests/fixed/unit/` 下以 `test_fixed_prefill` 开头的 `.sh` 用例，以及 `tests/fixed/unit/test_fixed_decode_hmx.sh` |
| RPC 服务、调用守卫、失败不提交 | `bash tests/fixed/integration/test_fixed_service.sh`；`tests/fixed/integration/test_fixed_call.c` 覆盖注入式失败场景 |
| T512 逐张量 dump 与 exact-code 比对 | `bash tests/fixed/integration/test_fixed_t512_sim.sh`、`fixed.unit.test_compare_fixed_t512` |
| runner / 设备传输行为 | `fixed.fake_adb.test_run_fixed`；T512 G2/G3 用 `fixed.fake_adb.test_t512_g2_run_device`、`test_t512_g3_run_device` |
| 证据打包与校验 | `fixed.unit.test_qnn_evidence`、`fixed.unit.test_qnn_evidence_use`、`fixed.unit.test_pack_qnn_evidence` |

`tests/fixed/probes/` 下的 `hmx_fixed_probe`、`t512_g2`、`t512_g3`、`t512_softmax` 是端到端证据流水线，需要 Hexagon SDK 与设备；无设备时用对应 `fake_adb` 用例覆盖 runner 行为。执行 shell 测试前先读脚本并检查副作用。

## 已知陷阱

- **不要把 fixed 的容差门套到 dynamic，也不要把 dynamic 的逐字节要求套到 fixed。** 两条路线的判定基准不同。
- **fixed 性能数字全部是 ADVISORY**，且 `qnn_target.json` 仍为 `null`；不得据此声称达成性能目标。
- **候选可能已被撤回。** 例如 gate/up 投影切 HMX 的候选未通过完整调用性能门，已从构建开关中撤回且不晋级默认；引用前先读对应 evidence 的结论状态。
- **KV 容量只接受 512 或 4096**，stateful 要求 `k_out`/`v_out` 与 `past_k`/`past_v` 一致；不要假设任意容量可用。
