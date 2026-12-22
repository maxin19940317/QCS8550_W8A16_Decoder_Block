# dynamic_a16_v1 路线参数

本附录只记录 dynamic 路线的差异参数；跨路线流程见 [../SKILL.md](../SKILL.md)。门值、阈值与开关清单以权威来源为准，本文是 2026-12-16 快照，**使用前重新核对**。

## 范围与标识

- 路线标识：`dynamic_a16_v1`，即 `scripts/build.sh` 不带 route 开关时的默认路线。
- 属于本路线：`src/dynamic/`、`tools/dynamic/`、`tests/dynamic/`、`contracts/dynamic/`、`docs/dynamic/`。
- 共享代码：`src/common/`（`decoder_block.h`、`linear_hvx.c/.h`、`qcs_decoder_block.idl`）。改动前先查 dynamic 调用方，并确认不破坏 fixed；两条路线是两个独立 DSP 程序，不在同一二进制内分支。

## 默认实现与显式变体

- 默认：HMX 投影 + 带预取的 HVX attention；默认构建链接 HexKL micro 并编译 `linear_hmx.c`。
- 显式 reference：`-DDECODER_BLOCK_LINEAR_HVX`（HVX 投影），与 `-DDECODER_BLOCK_HMX` 互斥，脚本会直接 `usage` 退出。
- 不得静默切换后端。构建失败或测试失败不能成为改变默认实现的理由。
- 并行触发阈值、worker 数、分块与调用语义以 `src/common/decoder_block.h` 的默认宏与 [调用契约](../../../../contracts/common/decoder_block.md) 为准，不在本附录复制数值。

## 数值约束

- INT8 逐输出通道权重 × INT16 逐 token 激活；接口传 FP32，KV 存 FP32。
- 保持既定 FP32 运算顺序与禁用 FMA 收缩（构建已带 `-fno-fast-math -ffp-contract=off`）。
- 量化取整在整数域进行；不得用 qf32 加法/乘法替代已裁定的整数域实现。
- 精确性优先：优化不得通过放宽验收门换取性能。K/V 与对照臂须逐字节一致。

## 开关

权威来源是 `scripts/build.sh` 的 `case` 分支；未列入白名单的 `-D` 开关会直接 `usage` 退出。2026-12-16 快照：

- 后端与性能档：`-DDECODER_BLOCK_HMX`、`-DDECODER_BLOCK_LINEAR_HVX`、`-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_{SVS_PLUS,NOM,TURBO,MAX}`
- attention：`-DDECODER_BLOCK_ATTN_{FORCE_SCALAR,NO_PREFETCH,HVX,PREFETCH,AB,AUDIT}`、`-DDECODER_BLOCK_ATTN_WORKERS={1,4}`、`-DDECODER_BLOCK_ATTN_PARALLEL_ROWS={1,64,256,1024}`
- FFN 与投影：`-DDECODER_BLOCK_MT_AB`、`-DDECODER_BLOCK_GATE_UP_WORKERS={1,2,4}`、`-DDECODER_BLOCK_DOWN_WORKERS={1,2,4}`、`-DDECODER_BLOCK_MT_COMBO_{GU,DN}={2,4}`、`-DDECODER_BLOCK_FFN_WORKERS={1,4}`、`-DDECODER_BLOCK_FFN_DECODE`、`-DDECODER_BLOCK_FF_AB`、`-DDECODER_BLOCK_FF_AUDIT`、`-DDECODER_BLOCK_FFN_HMX_TILE_FUSION`
- prefill：`-DDECODER_BLOCK_PF_AB`、`-DDECODER_BLOCK_PREFILL_BLOCK={1,8,32}`
- 精确路径：`-DDECODER_BLOCK_QNT_EXACT`、`-DDECODER_BLOCK_TAIL_EXACT`、`-DDECODER_BLOCK_RES_EXACT`
- T512：`-DDECODER_BLOCK_T512_ATTN_AB`、`-DDECODER_BLOCK_T512_ATTN_BATCH={1,2,3,4}`、`-DDECODER_BLOCK_T512_NORM_AB`、`-DDECODER_BLOCK_T512_ATTN_RECIP`、`-DDECODER_BLOCK_T512_QK16_AB`、`-DDECODER_BLOCK_T512_QK16_HMX`、`-DDECODER_BLOCK_T512_AV16_{SCALAR,HMX,TIMING,P16_HVX,FUSED_P16,SOFTMAX_DETAIL}`、`-DDECODER_BLOCK_T512_SWIGLU_{AB,HVX,RECIP}`、`-DDECODER_BLOCK_T512_SOFTMAX_HVX`、`-DDECODER_BLOCK_T512_PROJ_AB`、`-DDECODER_BLOCK_T512_PREFILL_64`、`-DDECODER_BLOCK_T512_PROJ_OPT={1,2}`、`-DDECODER_BLOCK_T512_PREP`、`-DDECODER_BLOCK_T512_ROPE_PAR`
- 归因：`--profile`（host 换成 `src/dynamic/host/profile.c`，并加 `-DDECODER_BLOCK_PROFILE`）

`*_AB` 开关通过 `expected` RPC 参数的 bits 16+ 按调用选臂，一次构建只允许一个 AB 开关；`*_AUDIT` 与 `DECODER_BLOCK_PROFILE` 会给 `struct decoder_block_response` 加字段，DSP 与 host 必须一起构建。

## 验收与证据

- 机器可读门：[acceptance.json](../../../../contracts/dynamic/acceptance.json)；字段说明见 [acceptance.md](../../../../contracts/dynamic/acceptance.md)。门值从契约读取，不在 Skill 中复制。
- 正式采集：formal 模式（预热与记录重复次数以契约为准）；smoke 不做统计，不能通过验收。
- 证据目录：`docs/dynamic/evidence/`、`docs/dynamic/plans/`；若新增规格文档，按仓库约定放在同级 `specs/`。
- 性能状态：冻结基线之外的时间标记 ADVISORY；正式结论必须绑定归档、输入哈希与 build identity。

## 测试选择

从仓库根目录运行：`PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest <模块名>`。

| 变更 | 必须选择的验证 |
| --- | --- |
| 默认宏、后端选择、promoted defaults | `dynamic.test_default_configuration` |
| `scripts/build.sh`、构建开关或构建契约 | `common.test_build_contract`；涉及默认配置时也运行 `dynamic.test_default_configuration` |
| Host RPC staging、响应信封、调用失败提交语义 | `bash tests/dynamic/integration/test_call_guard.sh` |
| `tools/common/run_device.py` 的动态行为、传输选择、输出收集或失败处理 | `dynamic.fake_adb.test_run_device` |
| `tools/dynamic/run_profile.py` 或 profile 输出 | `dynamic.fake_adb.test_run_profile`；共享 runner 行为变化时同时运行 `dynamic.fake_adb.test_run_device` |
| DSP kernel、调度、并行或数值逻辑 | 找到被改 kernel 的直接测试并运行对应 `tests/dynamic/unit/` 用例；没有直接测试时新增回归测试或说明无法验证的原因 |
| 验收契约、设备结果、性能报告 | 核对 `contracts/dynamic/acceptance.json` 与说明、build identity、输入/输出哈希；使用仓库对应的 bundle、summary、evidence 验证工具 |

不要用 `tests/run_all.sh` 代替 dynamic 专项测试：该脚本也运行 fixed 测试，且包含 fixed 测试目录清理操作。执行 shell 测试前先读脚本并检查副作用（例如 `test_call_guard.sh` 写入 `build/test_call_guard/`，目标已存在时不得覆盖）。

## 已知陷阱

- **formal 归档可能与当前默认实现不一致。** 引用 `artifacts/manifest.sha256` 中的 dynamic formal 归档做基线前，核对其 backend 号与 `build-identity.txt` 记录的投影实现；不一致时不得沿用为当前默认的基线，标为 `不确定` 并先建立新基线。
- **HMX 性能依赖投档。** HMX 构建需显式投 TURBO（core 与 bus 同档、关闭 DCVS）；不投票时 HMX 相对 HVX 可能更慢。比较两臂时必须记录 vote 与 DCVS 状态。
- **profile 与 wall 必须分离。** profile 只用于归因，wall 用无 profile 执行件测；分段边界变化时先重新定义互斥顶层区间。
- **HMX 资源失败不静默回退。** 资源获取失败返回 `DECODER_BLOCK_RESOURCE`，不得改成回退到 HVX。
