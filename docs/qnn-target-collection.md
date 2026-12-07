# QNN 性能目标采集任务

## 目标

在同一台契约设备、同一组输入和同一完整调用计时边界下，取得数值合格的 QNN
short、long 和 T512 prefill p50。每个合格 p50 的 1.10 倍作为本仓库对应场景的
性能目标。采集和 QNN 图修改在兄弟工程 `QCS8550_Decoder_Quant` 完成，本仓库不增加
QNN 转换或运行流程。

## 当前状态

| 场景 | 已有 QNN p50 | 缺口 |
| --- | ---: | --- |
| short 0→512 | 679.945 ms | 9 个位置数值超限，不能晋级 |
| long 3968→4096 | 923.138 ms | 最大 relative L2 为 0.021070，不满足本仓库 `2e-4` 门线 |
| T512 prefill | 未测 | 缺含 K/V 输出、批量提交和下一步 decode 的完整调用 |

已有数字只作为候选值记录在 `contracts/qnn_target.json`，不得作为正式目标基线。

## 任务与顺序

### Q0：冻结同口径协议

- [ ] 固定与 `contracts/acceptance.json` 相同的 device fingerprint 和序列号 SHA-256；
- [ ] 核对 QNN 使用的 short、long hidden state、权重、常量和初始 KV 与
  `artifacts/manifest.sha256` 对应输入同源且哈希一致；
- [ ] 固定目标为 `model.layers.12`，场景严格为 short 0→512、long 3968→4096、
  prefill T512 加一次后续 decode；
- [ ] 两条路线统一计时边界：每次调用从 Host 输入准备前开始，到输出同步、KV 写槽和
  有效长度提交完成后结束；初始输入和长 KV 前缀装载不计时，但必须记录哈希；
- [ ] 固定 formal 采集为 1 次预热、5 次正式重复，报告完整场景 wall 的 p50、min、max；
- [ ] 运行前后记录温度、CPU governor 和频率；时钟未锁定时结果继续标为 ADVISORY；
- [ ] 冻结 QNN SDK、HTP 库、图、Host runner、运行参数和源码提交的身份及 SHA-256。

完成物：兄弟工程内一份中文采集协议和机器可读身份文件。Q0 未完成不得开始正式采集。

### Q1：修复并重采 short

- [ ] 定位现有 9 个超限位置，确认是量化编码、内部饱和、attention、KV 读取还是提交路径；
- [ ] 用本仓库 CPU reference 对 512 步逐行复算；
- [ ] 要求全部 `y` 与 `next_y` relative L2 ≤ `2e-4`、max_abs ≤ `1e-3`、超限行数 0；
- [ ] 要求新增 K/V 与参考逐字节一致，失败调用不提交输出或 KV 长度；
- [ ] 按 Q0 协议采集 1+5 次，得到完整 short 0→512 wall p50、min、max。

完成物：数值表、逐步计时、原始输出、环境记录和 short 合格 p50。

### Q2：按新精度口径重采 long

- [ ] 从冻结的 3968 行 KV 前缀开始执行到 4096；
- [ ] 按 `2e-4`、`1e-3`、0 超限行和 K/V 逐字节一致重新验收，不能沿用旧 `0.05` 口径；
- [ ] 按 Q0 协议采集 1+5 次，得到完整 long 3968→4096 wall p50、min、max；
- [ ] 核对五次重复的末态 KV 和有效长度一致。

完成物：数值表、逐步计时、原始输出、环境记录和 long 合格 p50。

### Q3：实现并采集 T512 完整调用

- [ ] QNN T512 图输出 hidden、K 和 V，不以仅输出 hidden 的旧 T128 slice 时间代替；
- [ ] Host 一次提交 512 行 K/V，并把有效长度从 0 原子推进到 512；
- [ ] 紧接一次 decode，证明能够消费该缓存并把有效长度推进到 513；
- [ ] prefill 输出、后续 decode 输出满足本仓库精度门线，K/V 与参考逐字节一致；
- [ ] 计时覆盖输入准备、图执行、输出同步、批量 KV 写槽和长度提交；
- [ ] 按 Q0 协议采集 1+5 次，得到完整 T512 wall p50、min、max。

完成物：完整 T512 结果包、后续 decode 证据和 prefill 合格 p50。

### Q4：归档和身份绑定

- [ ] 将 Q0 至 Q3 的原始记录、判定表、源码/图/运行时身份和环境记录打成可复验归档；
- [ ] 归档保存在仓库外，并至少制作一份异机或独立介质备份；
- [ ] 将归档 SHA-256 以 `evidence/<文件名>` 登记到本仓库
  `artifacts/manifest.sha256`；
- [ ] 在本仓库文档中记录兄弟工程提交、QNN SDK、图哈希、设备身份和归档哈希；
- [ ] 从归档重新计算三场景数值与 p50，确认与报告逐项一致。

完成物：可复验且有第二份备份的 QNN 正式证据归档。

### Q5：晋级目标契约

- [ ] 只有对应场景完成 Q0、数值通过且归档复验通过后，才能把
  `contracts/qnn_target.json` 的 `qualified` 改为 `true`；
- [ ] `baseline_ms` 填归档中五次正式重复的 p50，不使用最小值、单次值或 kernel 时间；
- [ ] 运行本仓库 formal 结果判定，确认 `targets.tsv` 输出 `TARGET_MET` 或
  `TARGET_MISSED`；
- [ ] 复跑 `tests/run_all.sh`，复验当前回归验收归档 `ee5770b-formal.tar.gz`，确认回归验收
  证据未失效；
- [ ] 三场景全部晋级后评审是否把 QNN 目标从独立目标升级为硬门线。

## 完成定义

三场景都有同设备、同输入、同精度和完整调用口径的 QNN 正式证据；归档可复验并有
第二份备份；`qnn_target.json` 三项均为 `qualified: true`；本仓库 formal 判定明确给出
三个 `TARGET_MET` 或 `TARGET_MISSED`，不再出现 `TARGET_PENDING`。
