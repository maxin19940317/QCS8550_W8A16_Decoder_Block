# QNN 性能目标采集任务

## 目标

在同一台契约设备、同一组输入和同一完整调用计时边界下，取得数值合格的 QNN
short、long 和 T512 prefill p50，作为固定编码路线 `qnn_aligned_fixed_a16_v1` 的性能
目标。当前默认的动态路线不与这些目标比较。`balanced`、`latency` 两个性能档分别
采集、分别冻结 `allowed_gap`，场景上限为 `baseline_ms × (1 + allowed_gap)`。采集和
QNN 图修改在兄弟工程 `QCS8550_Decoder_Quant` 完成，本仓库不增加 QNN 转换或运行流程。

当前性能工作的优先场景是 T512 prefill。先完成 Q3 数值验收和整次调用的正式采集，再以该场景的完整调用
耗时做性能归因和优化。位置 512 的后续 decode 用于验证缓存交接，耗时单列。short、long 的已登记结果
用于基线对照和必要的回归检查，当前不安排这两个场景的专项优化。

## 当前状态

2026-12-10 已签核首轮 `short / balanced` 协议，机器状态为 `FROZEN`，范围限于该组合。
同一候选二进制已通过步骤 C smoke。`balanced` 的 short、long 正式归档均通过数值和计时复验，整场 p50
分别为 2181.915 ms 和 2679.737 ms。prefill 和 `latency` 尚无正式资格结果。

`balanced` 的 short、long 合格 p50 已登记。其余基线及两个性能档的 `allowed_gap` 仍为 `null`。
历史候选 `legacy_burst_no_polling`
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

[机器可读协议](../../contracts/fixed/qnn_collection.json)登记首轮签核范围、性能档、设备、输入和采集器身份。
只读设备预检已通过，设备日历与 Host UTC 不一致。正式采样保存两端时间，用 Host 单调时钟计量调用间隔。
正式开跑前须验证同一二进制的步骤 C smoke。合格 p50 由 Q1、Q2、Q3 按冻结协议取得。

首轮候选二进制在 transport 1 通过步骤 C smoke，short 从空历史执行 4 步，long 从 3968 行初态执行 4 步。
两场景的末态 K/V 均与初态及本轮写入的槽逐字节一致。步骤 C 使用历史 `burst` 配置，证据归档为
`qnn-evidence/q0-step-c-smoke-1792da0-20261210.tar.gz`，用途是验证装载、执行和提交。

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

**首轮签核的计时口径。** 采用 Host 单调时钟。每步从准备本步输入前开始，到输出同步完成、调用方可用的输出已
提交、KV 写槽及有效长度已提交后结束。将每次重复内全部合法调用的计时间隔求和，再对 5 次正式重复取
p50、min、max。输入文件读取、会话建图、初始 KV 装载、重复间重置、仅供校验或归档的额外副本及写盘
在计时窗外。两边交付输出所需的拷贝计入，额外校验副本的用途须在 runner 中明确。保留每次调用的重复号、
位置、提交行数、开始和结束时间、返回状态与提交后长度。缺步、重复步、时间重叠、失败或长度异常的重复
不能计为正式样本。prefill 和后续 decode 分别报时，prefill p50 使用 T512 调用的时间。

**离线核对。** 历史 `formal-d2` 的源模型及 P1/P2 hidden 哈希与本仓库清单一致。以已登记归档
`qnn-evidence/qnn-0.3c-formal-d2.tar.gz` 重建 `fixed_weights.bin`、`fixed_c512.bin`、`fixed_c4096.bin`
及两份 `fixed_prefix_*.u16`，五个镜像均与清单逐项匹配。长 KV 对比前按编码及布局转为 `[row][kv_head][head_dim]`，
只取首 3968 行；两边的原始文件哈希仍分别记录。新的 QNN 图若变更权重或常量，重新核对源模型、量化码和
编码，以及相应固定路线镜像的来源关系。

本机的历史 SDK `2.34.0.250424` 中四个运行时库（HTP、System、v73 Stub 和 Skel）、历史 Host 二进制
及 short、long 各两份图 context，均与 `formal-d2` 的记录哈希一致。这些文件可用于离线复查历史路径。

**runner 边界。** 历史 runner 构建源码 `349eeb2` 的 `Session::run_step` 在准备输入前取时，在 `commit`
完成后停止，`StepRecord` 的输出副本在计时窗外。固定路线 `step()` 则在校验 RPC 应答并复制调用方输出后
停止。兄弟工程候选 `1792da0046e8120d202f5428c71ba8dd8f76e5c1` 增加 `--timing complete-call`，把调用方
hidden 交付计入 `wall_us`。`steps.tsv` 追加 `T`、`start_ns`、`end_ns`、`length`、`ok`，`identity.txt` 记录
计时口径。宿主会话、绑定、QNN 桩回归均通过，Android 候选二进制 SHA-256 为
`359da534f33cfe24921fb1e92eca90f4052fec7f71d6dbcd1666141285730812`。

正式采集前须将候选 runner 接入采集器，并绑定 SDK 版本、实际装载的 HTP/系统/Stub/Skel、配置、图 context、
runner、命令参数和源码提交。候选 runner 的性能配置仍为 `--perf burst|none`。
首轮 `balanced` 使用 QNN `--perf none`、不配置 RPC 轮询，固定路线使用默认不投档构建。保留实际频率和
运行环境记录。`latency` 的档位和 RPC 设置待签核，历史 `legacy_burst_no_polling` 保留历史标签。

**采集器演练。** 兄弟工程提交 `17cb634` 的 `run_formal.py --q0-rehearsal` 仅接仓库自带的 fake-adb，执行一个
short 序列进程，显式传入 `--perf none --timing complete-call`。逐行检查顺序、时间窗和提交长度，从五次正式
重复的纳秒区间重算 p50、min、max。演练表标 `SYNTHETIC`。
机器可读协议登记了 Android 候选、SDK 库、short 图、演练采集器与宿主参考候选的哈希。

**正式入口。** 兄弟工程提交 `27a32a6` 的 `run_formal.py --q0-short` 在任何设备访问前检查已提交的 `FROZEN` 协议、
`formal_collection_ready` 和已冻结的 `balanced` 配置。该配置绑定 runner 参数、采集器 SHA-256、设备身份及
short hidden 哈希。正式入口还要求同一 runner 二进制有通过的步骤 C smoke。采集器只运行 short，
原始时长表标 `UNQUALIFIED`，待独立数值判定和归档复验。

首次 `balanced` 尝试误用了历史 `burst` 的 1843 ms 序列保护时限，预热提交到长度 430 后停止，完整重复为 0。
失败记录及逐步时间戳登记为 `qnn-evidence/q0-balanced-short-timeout-20261210.tar.gz`。修正后 `balanced`
使用 runner 已有的 600000 ms 看门狗上限作运行保护，历史 `burst` 的预算保持原样。该上限不参与性能比较。

**签核前预检。** 在本仓库核对 Android 构建清单与兄弟工程的 runner 源码提交，并复算候选文件哈希。
`--contexts` 指 short 的 `manifest_sequence_512` 目录。输出 `OFFLINE_VERIFIED` 表示本机候选文件已核对，
真机采集仍须绑定本轮设备、实际装载库和运行参数。

```bash
python3 tools/fixed/check_qnn_short_candidate.py \
  --qnn-worktree "$qnn_worktree" --android "$qnn_android_build" \
  --sdk "$qnn_sdk" --contexts "$qnn_short_contexts" \
  --model "$qnn_source_model" --hidden build/device-inputs/hidden_short.f32 \
  --archive "$qnn_graph_inputs_archive" --reference build/q0-short-reference-candidate
```

完成物：兄弟工程内一份中文采集协议和机器可读身份文件。Q0 未完成不得开始正式采集。

### Q1：修复并重采 short

- [ ] 定位现有 9 个超限位置，确认是量化编码、内部饱和、attention、KV 读取还是提交路径；
- [x] 用固定编码路线的独立参考对 512 步逐行复算；
- [x] 全部输出通过已冻结的固定路线数值门；
- [ ] 要求新增编码 K/V 通过已冻结的固定路线 KV 门，失败调用不提交输出或 KV 长度；
- [x] 按 Q0 协议采集 1+5 次，得到完整 short 0→512 wall p50、min、max。

历史 K3-D 超限位置为 83、92、109、206、207、208、464、487、498，仅作定位线索。Q1 先冻结独立参考的
源码、输入、输出及编码身份，再用同一阈值和逐行统计判 QNN 的 `hidden_out`、`k_out`、`v_out`。当前固定路线
验收器以历史 QNN 输出为参考，不能用这次 QNN 采集结果与自身比对来取得 Q1 资格。

首轮 short 采用已经登记的 `fp64_combined_half_away` 宿主参考，签核绑定其 `identity.tsv` SHA-256。

**参考候选离线复算。** `tools/fixed/run_qnn_reference.py` 用已登记图权重、常量、RoPE 和 short hidden，按
`fp64_combined_half_away` 重算 512 步。用该宿主输出作分母、历史归档 QNN 输出作被测值，按冻结 fixed 门重判，
hidden、K、V 各有 0 行超限。历史 K3-D 的 9 行来自另一参考及门限，原裁定保留。此次复算覆盖同一组已用于
标定的输入，属于参考候选检查，Q1 仍需先冻结参考身份，再按 Q0 协议重采。

可离线复算已登记且受证据校验器支持的 QNN short 归档：

```bash
python3 tools/fixed/check_qnn_short_numeric.py "$qnn_graph_inputs_archive" build/q0-short-reference-candidate
```

**首轮正式结果。** `short / balanced` 在 transport 1 完成 1 次预热和 5 次正式重复。整场 wall 的 p50、
min、max 分别为 2181.915、2102.979、2213.515 ms。hidden、K、V 各有 0 行超限，六次重复的输出和末态
K/V 逐字节一致。时钟未锁定，耗时为 ADVISORY。结果适用于本协议登记的 short 输入。

原始包 `qnn-evidence/qnn-balanced-short-formal-20261210.tar.gz` 已登记，并在 `D:\QCS8550_evidence_backup`
保存一份哈希相同的副本。两份归档复算结果一致：

```bash
python3 tools/fixed/check_qnn_short_numeric.py --formal \
  "$qnn_balanced_short_archive" build/q0-short-reference-candidate
```

完成物：数值表、逐步计时、原始输出、环境记录和 short 合格 p50。

### Q2：按固定路线口径重采 long

2026-12-10 签核 `long / balanced`。长序列输入、两份图 context、原始 K/V 前缀和宿主参考的哈希都已登记。
从已登记历史归档重建的前缀按 fixed 布局逐字节一致；宿主从这个前缀重算 128 步，历史 long 的 hidden、K、V
在冻结门下各有 0 行超限。该复算只检查参考和历史结果。

正式入口为兄弟工程提交 `f1b0532` 的 `run_formal.py --q0-long`。同一二进制已通过步骤 C long smoke，
fake-adb 回归覆盖冻结前缀、128 步、1 次预热和 5 次正式重复。

- [x] 从冻结的 3968 行 KV 前缀开始执行到 4096；
- [x] 按已冻结的固定路线数值门和 KV 门重新验收；
- [x] 按 Q0 协议采集 1+5 次，得到完整 long 3968→4096 wall p50、min、max；
- [x] 核对五次重复的末态 KV 和有效长度一致。

**正式结果。** transport 1 上的 `long / balanced` 运行完成 1 次预热和 5 次正式重复。整场 wall 的 p50、min、
max 为 2679.737、2645.838、2725.347 ms。hidden、K、V 各有 0 行超限，六次重复的输出和末态 K/V 逐字节
一致。时钟未锁定，耗时为 ADVISORY。归档 `qnn-evidence/qnn-balanced-long-formal-20261210.tar.gz` 已登记，
并在 `D:\QCS8550_evidence_backup` 保存了哈希相同的副本。两份归档按冻结参考复验结果一致。

完成物：数值表、逐步计时、原始输出、环境记录和 long 合格 p50。

**数值结论的适用范围。** 当前门限的标定和验证共用已登记的 short、long 输入和位置窗口，结论限于这两组
序列。在有独立验证前，报告应显式声明这一范围。扩展验证时冻结至少一组独立输入及其参考，另行登记输入与
初态哈希，沿用现有阈值并分组报告。

### Q3：实现并采集 T512 完整调用

设计前置核对：T512 后续一步需要至少 513 个槽，旧 C=512 图无法承接该步。现有 C=512 和 C=4096 的
K/V scale 与 offset 不同。2026-12-10 裁定：缓存容量取 4096 槽，T512 图的 K/V 输出与后续 decode 的
缓存输入共用 C4096 编码，后续 decode 复用已登记的 `long_stateful` 图，不重新导出；fixed 路线的 DSP
侧 T512 实现不纳入 Q3。契约、依据与仍需冻结的项见[prefill KV 契约](specs/2026-12-10-qnn-prefill-kv-contract.md)。
兄弟工程旧 T512 草案的采样安排也须与本协议的 1 次预热、5 次采样对齐。

- [ ] QNN T512 图输出 hidden、K 和 V，不以仅输出 hidden 的旧 T128 slice 时间代替；
- [ ] Host 一次提交 512 行 K/V，并把有效长度从 0 原子推进到 512；
- [ ] 紧接一次 decode，证明能够消费该缓存并把有效长度推进到 513；
- [ ] 冻结 fixed 侧 T512 与后续 decode 的编码表和独立参考，裁定 prefill 数值门后验收 hidden 与编码 K/V；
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
- [ ] 复跑 `tests/run_all.sh`，用登记该归档的提交 `32927db` 复验固定路线的
  `a8fb1ed-fixed-formal.tar.gz`。该归档记录目录迁移前的源码路径，当前校验器会拒绝构建身份项；
- [ ] 三场景全部晋级后评审是否把 QNN 目标从独立目标升级为硬门线。

## 完成定义

两个性能档的三场景都有同设备、同输入、固定路线精度和完整调用口径的 QNN 正式证据；
归档可复验并有第二份备份；`qnn_target.json` 对应场景均为 `qualified: true` 且
`allowed_gap` 已冻结；固定路线的 formal 判定给出 `TARGET_MET` 或 `TARGET_MISSED`，
不再出现 `TARGET_PENDING`。

## Q5 之后的性能工作

优先按 T512 完整调用边界采集分段数据，覆盖输入准备、图执行、输出同步、批量 KV 写槽与长度提交。
优化前后沿用同一场景、输入和数值门，单列后续 decode 与回归结果。历史 decode 分段计时仍供回归诊断，
固定路线 T=1 投影及注意力 HMX 的取舍见[固定路线探针](evidence/hmx-fixed-probe.md)。
