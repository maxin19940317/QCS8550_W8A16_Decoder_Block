# QCS8550 W8A16 Decoder Block

本仓库包含一个完整的单量化 Decoder Block，面向 QCS8550 / SM8550 的 Hexagon
v73。实现有意与历史研究仓库分离，使默认路线、契约和证据没有歧义。

该 Block 使用逐输出通道的有符号 INT8 权重和逐 token 的有符号 INT16 激活。已
晋级的默认组合为：七个投影使用 HMX 整数点积、QK/AV 使用带预取的 HVX、可见历史
达到 64 行时 attention 按头分给四个 worker、8 token 的 prefill 分块和并行的 prefill
FFN 量化。KV 仍以 FP32 存储。

支持的验证场景：

- 短 KV decode：长度 0 到 511；
- 长 KV decode：长度 3968 到 4095；
- 一次 T512 prefill，随后一步 decode 消费已提交的 KV。

## 仓库布局：两套方案

`src/`、`tools/`、`tests/`、`contracts/`、`docs/` 下的每个文件都只属于下面三棵子树之一，
`tools/common/check_repository.py` 会拒绝放在树外的文件。

| 子树 | 内容 |
| --- | --- |
| `dynamic/` | 默认的动态 A16 路线（`dynamic_a16_v1`）：HMX 投影、HVX attention；显式 HVX 投影参考构建及 HMX 探针位于 `tests/dynamic/probes/` |
| `fixed/` | 对齐 QNN 的固定 A16 路线（`qnn_aligned_fixed_a16_v1`）：独立的 DSP 程序、宿主、服务、宿主参考 `tools/fixed/qnn_fixed/`、QNN 证据工具与 HMX 探针 `tests/fixed/probes/` |
| `common/` | 两者共用：`src/common/`（块 API 头文件、HVX 点积、IDL）、`tools/common/`（运行器、结果包校验、汇总、证据）、`contracts/common/`（权重与激活格式） |

构建脚本 `scripts/build.sh` 按开关选择路线，`artifacts/` 与 `tests/run_all.sh` 在树外。
计划、设计稿和证据报告在 `docs/dynamic/`、`docs/fixed/`、`docs/common/`；`docs/*.md`
描述整个仓库。旧的平铺路径与新路径的对照见 `docs/common/layout-migration.md`。

## 环境要求

- Qualcomm Hexagon SDK `6.6.0.0`，Hexagon tools `19.0.07`；
- 该 SDK 自带的 Android NDK r25c；
- Python 3.8 或更高版本、GCC/G++ 和 WSL 路径转换工具；
- 设备运行需要显式指定 QCS8550 设备的 transport。

## 构建与测试

```bash
bash tests/run_all.sh
bash scripts/build.sh build/default
bash scripts/build.sh build/profile --profile
bash scripts/build.sh build/hvx-reference -DDECODER_BLOCK_LINEAR_HVX
bash scripts/build.sh build/fixed-hmx-decode \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_HMX_PROJ
```

`DECODER_BLOCK_FIXED_HMX_PROJ` 是 fixed-route 的显式 decode 投影实验构建，不改变默认实现；
其单元回归可用 `bash tests/fixed/unit/test_fixed_decode_hmx.sh` 运行。该选项与
`DECODER_BLOCK_FIXED_T512` 不可组合。当前板测输出与 HVX 逐字节一致，但 full P1 profile 约慢 4.51 倍；
它仅用于诊断，不代表性能复刻。详细数据见
[`qnn-aligned-fixed-p1-rerun-20261215.md`](./docs/common/evidence/qnn-aligned-fixed-p1-rerun-20261215.md)。

`DECODER_BLOCK_FIXED_T512_AV_PREFIX` 是需与 fixed T512 同时启用的实验开关，按 KV 组共享
AV 的整数前缀和；它不改变默认路径。单次逐码 smoke 和限制见
[`t512-av-prefix-smoke-20261216.md`](./docs/fixed/evidence/t512-av-prefix-smoke-20261216.md)。
七投影全尺寸分段探针及未分段生产投影对照见
[`t512-full-project-probe-20261216.md`](./docs/fixed/evidence/t512-full-project-probe-20261216.md)；
该探针不是整块计时或 HMX 硬件理论下限。
`DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE` 和 `DECODER_BLOCK_FIXED_T512_KV_PANELS`
是显式实验开关；后者还要求 `DECODER_BLOCK_FIXED_T512_AV_PREFIX`。权重复用探针、
逐码检查与完整调用的范围及限制见
[`t512-projection-reuse-panels-20261216.md`](./docs/fixed/evidence/t512-projection-reuse-panels-20261216.md)。
`DECODER_BLOCK_FIXED_T512_PROJ_INTEGER` 要求同时启用投影预计算；它仅在整数区间
能够证明双层舍入一致时使用快路径，否则回退原算法。实验结果和 T512 互斥分段见
[`t512-integer-requant-profile-20261216.md`](./docs/fixed/evidence/t512-integer-requant-profile-20261216.md)。
`DECODER_BLOCK_FIXED_T512_SCORE_LUT` 是另一个仅适用于 fixed T512 的显式实验开关，
以 128 KiB 的精确码表替换可见区 score 重定标与排布，不改变默认路径。
验证范围、真机结果及限制见
[`t512-score-lut-20261216.md`](./docs/fixed/evidence/t512-score-lut-20261216.md)。
`DECODER_BLOCK_FIXED_T512_QK_INTEGER` 是 fixed T512 的显式 QK 整数重定标候选；
无法证明逐码等价的码仍走原双层浮点舍入。实验范围及结果见
[`t512-qk-integer-20261216.md`](./docs/fixed/evidence/t512-qk-integer-20261216.md)。
`DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER` 是 fixed T512 的显式 SwiGLU 码域乘法候选，
舍入边界和不适用的输入回退原浮点路径；逐码及整块结果见
[`t512-swiglu-integer-20261216.md`](./docs/fixed/evidence/t512-swiglu-integer-20261216.md)。
`DECODER_BLOCK_FIXED_T512_ROPE_MAP` 是 fixed T512 的 RoPE 精确映射实验开关；
`DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER` 和 `DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER`
分别启用带回退的整数乘法，均要求同时启用映射开关，不改变默认路径。
验证范围、真机结果及限制见
[`t512-rope-integer-20261216.md`](./docs/fixed/evidence/t512-rope-integer-20261216.md)。
`DECODER_BLOCK_FIXED_T512_ROPE_INPLACE` 是 fixed T512 的显式原地 RoPE 候选，
只支持 row-major Q/K；逐码正确，但当前完整调用收益低于样本波动，未晋级默认。
ABBA 数据、分段归因与限制见
[`t512-rope-inplace-20261218.md`](./docs/fixed/evidence/t512-rope-inplace-20261218.md)。
`DECODER_BLOCK_FIXED_T512_PROJ_CACHED` 与 `DECODER_BLOCK_FIXED_T512_PROJ_HVX` 是
fixed T512 的显式投影重定标实验开关；后者依赖前者，均不改变默认路径。
验证范围、真机结果及限制见
[`t512-projection-hvx-20261216.md`](./docs/fixed/evidence/t512-projection-hvx-20261216.md)。

fixed-route 的长 KV attention 另有显式实验开关 `DECODER_BLOCK_FIXED_SOFTMAX_LUT` 和
`DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT`，均不改变默认构建。后者将已有 QK scale 与 mask 量化步骤预计算为
逐码等价查表；单测可用 `bash tests/fixed/unit/test_fixed_attention_lut.sh` 运行。两者组合的 P2 设备 A/B/A/B
观测到 23.29% P50 改善，但 HTP 时钟未锁且与 QNN 不是同步采样，仍为 ADVISORY；详见
[`qnn-aligned-fixed-p1-rerun-20261215.md`](./docs/common/evidence/qnn-aligned-fixed-p1-rerun-20261215.md)。

`DECODER_BLOCK_FIXED_QK_UNROLL4` 是 fixed-route 的显式 QK 四行展开实验，不改变默认构建。两轮 P2 ABBA
共 20 个样本观测到 1.16% P50 改善，逐码输出不变；新的 QNN burst 交错复测仍慢 32.52%，且 HTP 时钟未锁，
因此仍属 ADVISORY，详见同一份证据报告。

```bash
g++ -std=c++17 -O2 -ffp-contract=off tools/dynamic/decoder_block_ref.cpp \
    -o build/decoder_block_ref
```

所有生成文件都在 `build/` 下。默认构建启用已晋级的 HMX 投影路线；原四 worker HVX
投影只能通过 `-DDECODER_BLOCK_LINEAR_HVX` 显式构建。参考变体不会静默替换默认实现。

## 准备外部输入

大型模型和张量文件不存入 Git，可接受的哈希见 `artifacts/input-sources.sha256`
和 `artifacts/manifest.sha256`。

```bash
python3 tools/dynamic/prepare_inputs.py MODEL_SAFETENSORS WEIGHT_DIRECTORY \
    ROPE_TABLE_F32 HIDDEN_DIRECTORY build/inputs
```

hidden 目录包含 `hidden_short.f32` 和 `hidden_long.f32`。工具在校验全部可用哈希
后生成设备镜像，并从长序列派生 `hidden_next.f32`。

## 设备运行与汇总

```bash
python3 tools/common/run_device.py --transport TRANSPORT_ID --build build/default \
    --inputs build/inputs --output build/device-smoke --mode smoke
python3 tools/common/verify_bundle.py build/device-smoke

python3 tools/common/run_device.py --transport TRANSPORT_ID --build build/default \
    --inputs build/inputs --output build/device-formal --mode formal
python3 tools/dynamic/run_reference.py build/inputs build/reference
python3 tools/common/summarize.py build/device-formal build/reference build/summary
```

运行器拒绝隐式选择设备、本机与设备哈希不一致、输出缺失和完成标记缺失。
formal 模式每个场景做 1 次预热和 5 次记录重复。

## 验收

`tools/common/summarize.py` 按 `contracts/dynamic/acceptance.json` 判定结果包（说明见
`contracts/dynamic/acceptance.md`），逐项结果写入 `verdict.tsv`。任一项不满足即非零
退出，因此 smoke 结果包不会通过验收。锁频、温度上限、持续运行、功耗、降频和
模型质量记为 `NOT_MEASURED`。

通过验收的结果归档到仓库外，把打印出的清单行加入 `artifacts/manifest.sha256`，
再复验：

```bash
python3 tools/common/evidence.py pack build/device-formal build/summary ARCHIVE.tar.gz
python3 tools/common/evidence.py verify ARCHIVE.tar.gz build/reference
```

## 证据状态

迁移完成时，实现和关键 DSP 函数与固定来源提交在构建和反汇编层面等价；提交
`ee5770b` 起 attention 改为多线程，与来源实现不再相同；`6cc1386` 的晋级前 HVX 默认
构建已在契约设备上通过 formal。HMX 晋级依据、已测边界和待归档项见
`docs/dynamic/evidence/hmx-projection-probe.md`。由于时钟未锁定，所有时间数据仍为 ADVISORY。

## 固定编码路线的宿主参考

结果仅供参考（`NOT_READY`），限制见 `contracts/fixed/qnn_aligned_numeric.md`。`MODEL` 是清单
`source/model.safetensors` 登记的模型文件。

```bash
python3 tools/fixed/qnn_candidates.py MODEL build/device-inputs/weights.bin build/qnn-candidates
python3 tools/fixed/run_qnn_reference.py build/device-inputs build/qnn-candidates build/qnn-short     --policy fp64_combined_half_away --scene short
```
