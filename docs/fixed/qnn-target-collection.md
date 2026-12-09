# QNN 性能目标采集任务

## 目标

在同一台契约设备、同一组输入和同一完整调用计时边界下，取得数值合格的 QNN
short、long 和 T512 prefill p50，作为固定编码路线 `qnn_aligned_fixed_a16_v1` 的性能
目标。当前默认的动态路线不与这些目标比较。`balanced`、`latency` 两个性能档分别
采集、分别冻结 `allowed_gap`，场景上限为 `baseline_ms × (1 + allowed_gap)`。采集和
QNN 图修改在兄弟工程 `QCS8550_Decoder_Quant` 完成，本仓库不增加 QNN 转换或运行流程。

## 当前状态

两个性能档的基线和 `allowed_gap` 均为 `null`。历史候选 `legacy_burst_no_polling`
不属于任一正式性能档：

| 场景 | 历史 QNN p50 | 缺口 |
| --- | ---: | --- |
| short 0→512 | 679.945 ms | `NUMERIC_REJECTED`：512 步中 9 步 `hidden_out` 超过 K3-D 门 |
| long 3968→4096 | 923.138 ms | 尚未按固定路线口径取得资格 |
| T512 prefill | 未测 | 缺含 K/V 输出、批量提交和下一步 decode 的完整调用 |

固定路线的数值门已于 2026-12-09 冻结（short、long），数值在
`contracts/fixed/qnn_aligned_acceptance.json` 的 `numeric`，依据见
`docs/fixed/specs/2026-12-09-qnn-fixed-numeric-gate-proposal.md`；K/V 按容限判定，prefill
未定。2026-12-09 设备实现通过 formal 数值与重复性检查后，经裁定契约改为 `READY`；这只是数值
验收资格，不代表性能达标，`qnn_target.json` 的门线仍未冻结。QNN 原始证据以 `qnn-evidence/<文件名>` 登记，
由 `tools/fixed/qnn_evidence.py verify` 复验身份和完整性。

## 任务与顺序

### Q0：冻结同口径协议

- [ ] 固定与 `contracts/dynamic/acceptance.json` 相同的 device fingerprint 和序列号 SHA-256；
- [ ] 核对 QNN 使用的 short、long hidden state、权重、常量和初始 KV 与
  `artifacts/manifest.sha256` 对应输入同源且哈希一致；
- [ ] 固定目标为 `model.layers.12`，场景严格为 short 0→512、long 3968→4096、
  prefill T512 加一次后续 decode；
- [ ] 两条路线统一计时边界：每次调用从 Host 输入准备前开始，到输出同步、KV 写槽和
  有效长度提交完成后结束；初始输入和长 KV 前缀装载不计时，但必须记录哈希；
- [ ] 声明本次采集属于 `balanced` 还是 `latency` 性能档；
- [ ] 固定 formal 采集为 1 次预热、5 次正式重复，报告完整场景 wall 的 p50、min、max；
- [ ] 运行前后记录温度、CPU governor 和频率；时钟未锁定时结果继续标为 ADVISORY；
- [ ] 冻结 QNN SDK、HTP 库、图、Host runner、运行参数和源码提交的身份及 SHA-256。

完成物：兄弟工程内一份中文采集协议和机器可读身份文件。Q0 未完成不得开始正式采集。

### Q1：修复并重采 short

- [ ] 定位现有 9 个超限位置，确认是量化编码、内部饱和、attention、KV 读取还是提交路径；
- [ ] 用固定编码路线的独立参考对 512 步逐行复算；
- [ ] 要求全部输出通过已冻结的固定路线数值门；
- [ ] 要求新增编码 K/V 通过已冻结的固定路线 KV 门，失败调用不提交输出或 KV 长度；
- [ ] 按 Q0 协议采集 1+5 次，得到完整 short 0→512 wall p50、min、max。

完成物：数值表、逐步计时、原始输出、环境记录和 short 合格 p50。

### Q2：按固定路线口径重采 long

- [ ] 从冻结的 3968 行 KV 前缀开始执行到 4096；
- [ ] 按已冻结的固定路线数值门和 KV 门重新验收，不能沿用旧 `0.05` 口径；
- [ ] 按 Q0 协议采集 1+5 次，得到完整 long 3968→4096 wall p50、min、max；
- [ ] 核对五次重复的末态 KV 和有效长度一致。

完成物：数值表、逐步计时、原始输出、环境记录和 long 合格 p50。

### Q3：实现并采集 T512 完整调用

- [ ] QNN T512 图输出 hidden、K 和 V，不以仅输出 hidden 的旧 T128 slice 时间代替；
- [ ] Host 一次提交 512 行 K/V，并把有效长度从 0 原子推进到 512；
- [ ] 紧接一次 decode，证明能够消费该缓存并把有效长度推进到 513；
- [ ] prefill 输出、后续 decode 输出和编码 K/V 通过已冻结的固定路线门；
- [ ] 计时覆盖输入准备、图执行、输出同步、批量 KV 写槽和长度提交；
- [ ] 按 Q0 协议采集 1+5 次，得到完整 T512 wall p50、min、max。

完成物：完整 T512 结果包、后续 decode 证据和 prefill 合格 p50。

### Q4：归档和身份绑定

- [ ] 将 Q0 至 Q3 的原始记录、判定表、源码/图/运行时身份和环境记录打成可复验归档；
- [ ] 归档保存在仓库外，并至少制作一份异机或独立介质备份；
- [ ] 将归档 SHA-256 以 `qnn-evidence/<文件名>` 登记到本仓库
  `artifacts/manifest.sha256`；
- [ ] 在本仓库文档中记录兄弟工程提交、QNN SDK、图哈希、设备身份和归档哈希；
- [ ] 从归档重新计算三场景数值与 p50，确认与报告逐项一致。

完成物：可复验且有第二份备份的 QNN 正式证据归档。

### Q5：晋级目标契约

- [ ] 只有对应场景完成 Q0、数值通过且归档复验通过后，才能在
  `contracts/fixed/qnn_target.json` 的对应性能档中填写场景：身份、数值、采集三项资格记
  `PASS`，`evidence` 指向已登记归档，`qualified` 改为 `true`；
- [ ] `baseline_ms` 填归档中五次正式重复的 p50，不使用最小值、单次值或 kernel 时间；
- [ ] 冻结该性能档的 `allowed_gap`；固定路线验收契约就绪后运行其 formal 判定，确认
  `targets.tsv` 输出 `TARGET_MET` 或 `TARGET_MISSED`；
- [ ] 复跑 `tests/run_all.sh`，复验当前回归验收归档 `ee5770b-formal.tar.gz`，确认回归验收
  证据未失效；
- [ ] 三场景全部晋级后评审是否把 QNN 目标从独立目标升级为硬门线。

## 完成定义

两个性能档的三场景都有同设备、同输入、固定路线精度和完整调用口径的 QNN 正式证据；
归档可复验并有第二份备份；`qnn_target.json` 对应场景均为 `qualified: true` 且
`allowed_gap` 已冻结；固定路线的 formal 判定给出 `TARGET_MET` 或 `TARGET_MISSED`，
不再出现 `TARGET_PENDING`。
