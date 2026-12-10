# 验收门线契约

机器可读的门值在 `acceptance.json`，唯一判定入口是 `tools/common/summarize.py`。任一项
不满足时它以非零状态退出，逐项结果写入输出目录的 `verdict.tsv`。本文解释各项
含义；数值以 `acceptance.json` 为准。

## 判定项

| 项 | 通过条件 |
| --- | --- |
| `collection` | `formal` 模式：每场景 1 次预热加 5 次采样，4 个 worker |
| `bundle` | `tools/common/verify_bundle.py` 通过 |
| `device` | product 为 kalama、架构 aarch64，完整 fingerprint 和序列号 SHA-256 与 `acceptance.json` 一致 |
| `build` | 无变体开关的默认 HMX 构建；`build-identity.txt` 记录 `linear_hmx.c`，且源文件与其 `source_commit` 逐字节一致；执行件哈希一致 |
| `inputs` | 本机与设备侧哈希一致，数据文件与 `artifacts/manifest.sha256` 一致 |
| `reference` | CPU 参考由 `tools/dynamic/run_reference.py` 从清单内输入和当前参考源码生成 |
| `environment` | 运行前后的采集命令返回 0，且各含至少一条温度和一条 CPU 频率读数（读数不设门值） |
| `accuracy.<场景>` | `y` 与 `next_y` 每行 relative L2 ≤ 2e-4 且 max_abs ≤ 1e-3，超限行数 0 |
| `kv.<场景>` | K/V（含长 KV 的初始前缀和每次重复）与 CPU 参考逐字节一致 |
| `performance.<场景>` | 完整序列或整片 wall 的 p50 ≤ 基线 × 1.10 |

| 场景 | 基线 p50 | 上限 |
| --- | ---: | ---: |
| short | 3646.808 ms | 4011.489 ms |
| long | 1461.296 ms | 1607.426 ms |
| prefill | 1596.163 ms | 1755.779 ms |

参考行的范数为 0 时，relative L2 项改用绝对 L2，门值不变。调用记录异常
（覆盖、顺序、状态、动态后端号不是 2、worker 数、KV 长度、非有限值）直接失败，不生成结论。

## 设备证据归档

只有归档并登记的结果才能作为仓库的设备结论。`artifacts/manifest.sha256` 的条目分
五类，不接受其他路径：

| 条目 | 含义 |
| --- | --- |
| 裸文件名 | 动态路线的设备输入文件，动态路线只推送这一类 |
| `fixed/<文件名>` | 固定路线的设备输入，由 `tools/fixed/prepare_fixed_inputs.py` 生成 |
| `evidence/<文件名>` | 通过本仓库验收门的设备结果归档 |
| `source/<文件名>` | 只在宿主机使用的原始来源，不推送到设备 |
| `qnn-evidence/<文件名>` | QNN 原始证据归档，不经过本仓库 PASS 判定 |

`tools/common/evidence.py` 只处理 `evidence/`，不接受 `source/` 与 `qnn-evidence/`。归档文件
保存在仓库外。

`tools/fixed/qnn_evidence.py verify 归档文件` 只证明 `qnn-evidence/` 归档的身份和内部完整性
（登记哈希、成员安全、逐文件哈希、图和张量元数据，以及每个载荷到固定提交记录的身份链），
不判定任何数值。数值资格由后续
使用方显式裁定。

- `tools/common/evidence.py pack 结果包 判定目录 归档文件`：只接受总结论 `PASS` 的结果，
  生成可复现的归档并打印清单行，该行由人工加入清单；
- `tools/common/evidence.py verify 归档文件 参考目录`：要求归档哈希与清单一致，重新判定
  其中的结果包通过，且 `errors.tsv`、`timing.tsv`、`verdict.tsv` 与归档逐字节一致。

复验按当前契约和参考源码进行；二者改变后，旧归档可能不再通过。

## 门值依据

- 设备：2026-12-07 经用户确认，只读查询当时连接的设备，固定其完整 fingerprint
  （与 `57e6c0f` 归档 smoke 记录的一致）和序列号 SHA-256。仓库和结果包不保存
  序列号明文；归档 smoke 没有记录序列号，因此 `device` 项判失败。
- 精度：2026-12-07 用 CPU 参考比对提交 `57e6c0f` 的归档 smoke 输出，三场景
  `y` 的最大 relative L2 为 `6.23885e-05`、最大 max_abs 为 `2.16007e-04`，K/V
  逐字节一致。门值约为实测最大值的 3 到 5 倍。
- 性能：2026-12-07 经用户决定收紧。基线取提交 `ee5770b`（attention 按头分给四个
  worker）默认构建在契约设备上的 formal p50，允许回退 10%。设备未锁频，通过性能项
  只表示未超过该回退上限。该次结果在收紧前的门线（契约哈希以 `e2c563f3` 开头）下
  已通过；用它自身作基线后，它的性能项不构成独立验证。
- 收紧前的门线见提交 `ee5770b` 中的 `acceptance.json`。归档
  `46c7905-formal.tar.gz` 的长上下文和 prefill 耗时超过新上限，复验它须用该旧版
  契约。

## 未测项

锁频、温度上限、持续运行、功耗、降频和模型质量没有门值。`verdict.tsv` 将它们
记为 `NOT_MEASURED`，总结论 `PASS` 不覆盖这些项目。温度与 CPU 频率策略只作
记录。

## 路线

结果包的路线取自 `build-identity.txt` 的 `route` 和 `performance_profile` 字段：

- `dynamic_a16_v1`：当前默认 HMX 投影实现，按 `acceptance.json` 验收，后端号为 2，
  不得带任何 `-DDECODER_BLOCK_` 选项；原 HVX 投影实现只能用
  `-DDECODER_BLOCK_LINEAR_HVX` 构建，属于参考变体，不能通过默认验收；
- `qnn_aligned_fixed_a16_v1`：固定编码路线，按 `qnn_aligned_acceptance.json` 验收，只含
  short 和 long。`tools/common/summarize.py` 的参考参数为该契约指定的 QNN 证据归档，逐项判定
  身份、采集、设备、输入、环境、`numeric.<场景>.<张量>` 和 `repeat.<场景>`；耗时只写入
  `timing.tsv`，不设性能线。契约为 `NOT_READY` 时另记 `contract.not_ready`，总结论一律不
  通过。构建选项为 `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16`，不能与其他开关混用。

两个字段都缺失且不带 `-DDECODER_BLOCK_` 选项的旧结果包仍按 `dynamic_a16_v1`、
`regression_default` 解析，但后端号不是 2 或构建身份未记录 `linear_hmx.c` 时不能通过当前验收。
只记录其一或路线未知时 `build` 项判失败。

## QNN 对标目标

QNN 对标是独立于回归验收的性能目标，机器可读契约在 `qnn_target.json`，只适用于
`qnn_aligned_fixed_a16_v1`。`tools/common/summarize.py` 将结果写入 `targets.tsv`，按以下顺序
判定：

1. 结果路线与 `subject_route` 不同：`TARGET_NOT_APPLICABLE`；
2. 性能档、基线、三项资格（身份、数值、采集）、`qnn-evidence/` 登记归档或该档的
   `allowed_gap` 任一未冻结：`TARGET_PENDING`；
3. 否则上限为 `baseline_ms × (1 + allowed_gap)`，结果为 `TARGET_MET` 或
   `TARGET_MISSED`。

性能档为 `balanced` 和 `latency`，各自冻结 `allowed_gap`，目前均为 `null`。

`targets.tsv` 每行记录判定时使用的 `qnn_target.json` SHA-256。目标状态不参与
`acceptance` 的 `PASS/FAIL`。

历史候选 `legacy_burst_no_polling`（自定义 burst、无轮询、未锁频）不属于任一正式
性能档：

| 场景 | QNN 候选 p50 | 状态 | 说明 |
| --- | ---: | --- | --- |
| short 0→512 | 679.945 ms | `NUMERIC_REJECTED` | 512 步中 9 步 `hidden_out` 超过 K3-D 门 |
| long 3968→4096 | 923.138 ms | `QUALIFICATION_PENDING` | 尚未按固定路线口径取得资格 |
| T512 prefill | 未测 | `NOT_MEASURED` | 缺少含 KV 提交和后续 decode 的完整调用 |

采集与晋级任务见 `docs/fixed/qnn-target-collection.md`。QNN 图构建、转换和运行继续留在
兄弟工程，本仓库只登记合格目标及证据身份。

## 修改门线

修改 `acceptance.json` 需同时更新本文，并写明新依据。`verdict.tsv` 记录判定时
使用的契约哈希。修改 `qnn_target.json` 也需更新本文和采集记录；未取得资格的候选
值不得填入正式性能档或改为 `qualified: true`。
