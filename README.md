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
