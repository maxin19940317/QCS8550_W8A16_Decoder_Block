# QCS8550 dynamic decode 的 CDSP PMU 复测（SysMon event mapping 与默认模式）

日期：2026-12-15。状态：**ADVISORY**。这是合成输入的单场景系统级观测，不是模型质量或正式性能基线。

## 设备、执行件与采集条件

- 设备：QCS8550 / SM8550，CDSP，Q6 v73；fingerprint：
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，Android 13。
- 工具：Hexagon SDK 6.6.0.0，SysMon 与 parser 10.0.29；ADB transport 1。
- 场景：已有 HMX dynamic block 探针 `history=256, rows=1`，synthetic input，runner 返回 `rc=0`，`2.97 ms/call`。一次约 6 秒的重复调用覆盖完整 `decoder_block_run`。
- SysMon：`sysMonApp profiler --q6 cdsp --duration 16 --debugLevel 2`，以 `/data/pmu_events.txt` 配置八个事件：
  `0x3,0x3f,0x46,0x55,0x7f,0x111,0x100,0x200`。
  本次 `debugLevel 2` 为 user mode，日志报告 `dcvs enable: 0`；因此频率和利用率不得与默认模式测量直接比较。
- 原始 PMU、parser 输出、probe qtimer、事件配置、设备身份及执行件源码哈希保存在
  [`build/onboard-dynamic-pmu-20261215-1128/`](../../../build/onboard-dynamic-pmu-20261215-1128/)。

## qtimer 对齐的调用窗口

probe qtimer 起止值为 `22626934996506` 至 `22627050241488`，按 19.2 MHz 换算为 `6.0023 s`。两端各裁掉 `0.5 s` 后，取中间 `5.002 s`、5002 个 SysMon 样本。可用
[`summary.tsv`](../../../build/onboard-dynamic-pmu-20261215-1128/summary.tsv)
及 [`summarize.py`](../../../tests/dynamic/probes/bandwidth_probe/summarize.py)
从原始 CSV 重算。

| 指标 | qtimer 对齐结果 | 口径 |
| --- | ---: | --- |
| Q6 clock | 1401.60 MHz | SysMon `QDSP6 clk` 采样加权平均 |
| Q6 load | 1401.58 MCPS | `MPPS × pCPP` 采样加权结果；不是独立 PMU utilization 百分比 |
| Q6 Pcycles | 7,010,809,213 cycles | 同一窗口内 SysMon `pcycles` 计数；约 1401.60 MCycles/s，与 Q6 clock 一致 |
| HVX active cycles（SysMon event code `0x100`） | 1,797,464,938 cycles | SysMon parser 标为 `HVX_ACTIVE`，描述为 `VFIFO not empty` |
| SysMon HVX-active / Pcycles ratio | **25.64%** | `Σ(SysMon 0x100) / Σ(pcycles) × 100%`；同一批窗口样本 |
| HVX active rate（SysMon event `0x100`） | 359.35 MCPS | SysMon event 计数除以该窗口采样时长 |
| HVX MPPS × pCPP estimate | 219.58 MCPS；15.67% / Q6 load | SysMon 推导估算；不是上述 event-count ratio |
| HMX active | 194.79 MCPS | SysMon mapping `0x200`; MXFIFO、MAC 或 CVT 非空 |
| HMX active / Q6 load | 13.90% | SysMon 工具口径，不是 HMX 的 active-cycle 百分比 |
| AXI DDR read / write | 5.25 / 0.10 GB/s | qtimer 对齐的 `0x3f` / `0x46` 采样 |
| Measured BIMC clock | 3194.89 MHz | 同一窗口的 SysMon `Measured BIMC` |

SysMon `0x100` 的计数率与窗口内 `Pcycles / qtimer_duration` 相符，故可复算该 SysMon 映射下的 active-cycle / processor-cycle 比率。该 25.64% 与 Qualcomm V73 手册所述 Event 256 公式形状相同，但 SDK 中没有找到 SysMon `0x100`、手册 Event 256 与 ITRACE/HAP `ITRACE_DSP_EVENT_PMU_HVX_ACTIVE = 0x80cc` 之间的映射；**因此本报告不把 25.64% 宣称为已确认的 Event 256 测量**。它也不同于 `HVX MPPS × pCPP / Q6_load` 得到的 15.67% 代理值。

## SysMon user-mode 自定义事件的 profile group 汇总

SysMon `Summary.csv` 的 Group 1 窗口为 `7.128 s`，不是上表 5.002 秒 qtimer 内窗。该组报告：

| SysMon 指标 | Group 1 |
| --- | ---: |
| QDSP6 Utilization | 94% |
| HVX utilization | 24% |
| HMX utilization | 13% |
| QDSP6 load | 1389.85 MCPS |
| AXI read / write | 4757.40 / 102.69 MB/s |
| Final DSP clock | 1397.87 MHz |
| Measured MEMNOC clock | 3162.40 MHz |

这些是 SysMon user-mode 自定义事件对 Group 1 的汇总值；不要与 qtimer 子窗口值混成同一个平均值。SysMon HTML 中 3333 个 `HMX_Clock` 样本均为 `0.00`；本次没有 HMX 有效频率或 HMX 总周期，因此 **HMX 直接 active-cycle ratio 与 `U_eff` 不可计算**。SysMon 没有单独输出 HVX clock 字段。

## 相同场景的 default-mode 复测

随后以同一设备、执行件和 `decode 256` 场景，在 SysMon default mode（`dcvs enable: 1`）再测一次。此模式恢复常规系统级汇总，但固定默认事件集不含 SysMon `0x100`，所以不能计算该 SysMon event ratio。该次 qtimer 窗口取中间约 `5.001 s`：

完整默认模式原始输出见
[`build/onboard-dynamic-pmu-20261215-1133-default/`](../../../build/onboard-dynamic-pmu-20261215-1133-default/)。

| 指标 | qtimer 对齐结果 |
| --- | ---: |
| 单次调用 | 2.98 ms |
| Q6 clock / Q6 load | 1401.60 MHz / 1401.58 MCPS |
| HMX active / Q6 load | 194.28 MCPS / 13.86% |
| HVX MPPS × pCPP estimate / Q6 load | 219.32 MCPS / 15.65% |
| AXI DDR read / write | 5.23 / 0.10 GB/s |
| Measured BIMC clock | 3194.89 MHz |

该次 SysMon default-mode Group 0（`6.957 s`）报告 QDSP6 utilization **96%**、HVX utilization **15%**、HMX utilization **13%**；平均 Final DSP clock 为 `1398.31 MHz`，Measured MEMNOC clock 为 `3167.54 MHz`。这些 group 汇总与 qtimer 子窗口分开报告。default mode 的 HVX 15% 是 SysMon 代理指标，不是直接 event-count ratio。

此对照中，custom SysMon event 模式日志显示 DCVS disabled，而 default mode 显示 DCVS enabled；两次频率和 utilization 数据不可视作同一运行条件。两种模式都未报告有效 `HMX_Clock`（default-mode HTML 的 5000 个样本也全为 `0.00`）。

## 最新 default-mode 联合采集：debugfs 与 SysMon

2026-12-15 13:27 在同一台 QCS8550 上再次运行 synthetic HMX `decode 256`，并行轮询
`/sys/kernel/debug/sysmon_subsystem_stats/master_cdsp_stats`、采集 SysMon default mode。
完整原始输出和身份记录见
[`build/onboard-dynamic-debugfs-20261215-132739/`](../../../build/onboard-dynamic-debugfs-20261215-132739/)；
设备 fingerprint 与前述一致，执行返回码均为 0，SysMon 日志为 `dcvs enable: 1`。

probe 报告 `2.95 ms/call`，qtimer 为 `22763743333113` 至 `22763858560986`，
按 19.2 MHz 换算为 `6.00145 s`。debugfs 共采 100 次，约每 0.2 s 一次。
DSP qtimer 与 Android `/proc/uptime` 不同源；以 RPC 返回后记录的 uptime 和 qtimer 终点估算
时钟域偏移，并在窗口两端各裁掉 `0.25 s`，得到 29 个窗口内样本。这个跨域边界对齐是近似值，
原始 uptime、qtimer 及采样都保存在上述目录。

| `master_cdsp_stats` 字段 | qtimer 窗口内结果 | 说明 |
| --- | ---: | --- |
| Core clock | 1401.600 MHz | 29 个去边界样本均为 1401600 kHz |
| Average Q6 load | 1401.600 MCPS | 原值约 1401597–1401623 KCPS；这是负载率换算值，不是 utilization 百分比 |
| HVX utilization | 13% | debugfs 整数快照 |
| HMX utilization | 13–14% | debugfs 整数快照，29 点算术平均 13.59% |

负载前、后的 debugfs 单点快照均为 `Core clock: 460800`、Q6 load `0`、HVX/HMX `0%`。
这也说明该节点可在负载期间读取 Q6 时钟、Q6 load 及 HVX/HMX 百分比，但其 Q6 字段不是
Q6 Utilization 百分比。

同一轮的 SysMon default-mode Group 0 为 `6.913 s`（active `6.712 s`），报告
QDSP6 Utilization `97%`（parser 未舍入值 `96.63%`）、HVX `15%`、HMX `13%`、
Q6 load `1392.16 MCPS`、Final DSP Clock `1398.89 MHz`。Group 窗口比 probe qtimer 窗口略宽，
因此与上表 debugfs 采样分开列出；两者是 CDSP 系统级指标，不具备 decoder 进程归因。

## 解释边界

- Qualcomm V73 手册给出的 Event 256 公式是 active cycles / total cycles，但本次采集的 numerator 是 SysMon `pmu_events.txt` code `0x100`。在缺少该 code 到 ITRACE/HAP `0x80cc` 或手册 Event 256 的交叉映射时，25.64% 仅作为 SysMon 标签下的 ratio 保存。
- `25.64%` 即使按该 SysMon event 解释，也只表示 parser 所称 `HVX_ACTIVE` cycles 相对 `pcycles` 的占比，不是 HVX lane/MAC 吞吐率，也不是相对峰值的计算利用率；要报告 `U_eff` 仍需有效频率与明确的参考频率。
- HMX `0x200` 确认采到 HMX active cycles，但缺少可用的 HMX 总周期/频率。`194.79 MCPS / Q6_load = 13.90%` 只能标为 SysMon HMX-active/Q6-load ratio，不能称为 HMX 峰值算力利用率。
- SDK 的 `incs/HAP_user_pmu.md` 将 `libs/itrace/inc/itrace_dsp_events_pmu.h` 说明为公开 PMU 事件完整目录；该目录定义了 V73 可用的 `ITRACE_DSP_EVENT_PMU_HVX_ACTIVE = 0x80cc`，但没有 HMX active/busy-cycle 宏，`commonly_used_pmus.txt` 也只列出 HVX 活动事件。另一方面，SysMon 10.0.29 parser 二进制将其自己的 event `0x200` 标注为 `HMX active cycles`，描述为 MXFIFO/MAC/CVT 非空；本次 `pmu_events.txt` 已在目标板成功启用并在 `pmuStats.csv` 映射为 `HMX_ACTIVE`。因此可确认 **SysMon event mapping `0x200` 在本设备可用**，但不能把它等同于公开 ITRACE 目录中已定义的 V73 原始 HMX busy-cycles event ID。Profiler 指标支持与公开底层事件 ID 是两件事。
- SysMon `pmu_events.txt` 的 `0x100`/`0x200` 与 HAP/ITRACE API 的宏 ID 属于不同接口命名空间；例如 ITRACE 的 HVX active 宏是 `0x80cc`。不可把 SysMon event code 原样传给 `HAP_user_pmu`。
- SysMon 报告的 HVX 24%、HMX 13% 与 qtimer 子窗口的 25.64%、13.90% 统计范围不同；25.64% 还存在 event-ID crosswalk 未确认的问题。这些指标也不代表相对各自峰值吞吐的比例。
- AXI 读写是该 workload 的总线流量；没有同条件下的可持续带宽基准，不能据此计算 DDR 带宽利用率。
- 前述 custom-event run 的 `debugLevel 2` 日志显示 DCVS disabled；最新联合采集为 default mode、DCVS enabled。两者都只是 synthetic decode 单场景，适合诊断资源活动，不代表真实模型运行或正式性能基线。

## 可复核文件

| 文件 | SHA-256 |
| --- | --- |
| `block-hmx-decode256/sysmon.bin` | `385c724a240e59f1abc50c988d561b041d4ae6c89f795af9424e091450985d27` |
| `block-hmx-decode256/report.txt` | `89b52a8ad8938a6dcf81bd7d7aea194a815d3fec070e1a94ad825117c2294226` |
| `block-hmx-decode256/parsed/pmuStats.csv` | `a01d5434d1042f3a8b70e41ec7d398e5d51f3bfa10fde06b952d6d817e64f90e` |
| `block-hmx-decode256/parsed/raw_pmu.csv` | `15fd40022f118dc272e2577d751f64a07f5e2ddccf47851058812f254fc3f8f4` |
| `summary.tsv` | `1c70189e62587f4dfd2e8ed1f03ae04774d9f193c18e71ba83cfa5b200542346` |
| `pmu_events.txt` | `eca67ef60f32347f97dd6198061d5f9fefea5f62edc8f0ed48f9b1d5438a6bd1` |
| `identity-hashes.txt` | `e51c2fa11f45ce86b8c441ad3c68d486ef535ea2342110571a6e40851e34bb7a` |
| `device.txt` | `fc6eb4947c67f91fc88afda5f7d13e047ab3782df7b77bfdbf862d7547b94594` |
| default-mode `block-hmx-decode256/sysmon.bin` | `317832d4f0bb6796a9bd8a1e728832c039af2cbb4f020d5cd617626b75e536e0` |
| default-mode `block-hmx-decode256/report.txt` | `dac33ff9869df55e798c8e80a2e65cecd59e5641d035af420828455d2002bcbb` |
| default-mode `summary.tsv` | `12b68c3aa87e1c6f7233340eef96aef1e9555dc21aa3d5d65da94a5840ab7a27` |
| default-mode `identity-hashes.txt` | `7b2c2c370d29feb70f73d3e17062c8506b7d030094b26b3ce45638f44833f5b6` |
| default-mode `parsed/Summary.csv` | `af3c0490ecfdef4082cc22b3294ee258fa4a5c9d55d564583633480bd36de0b0` |
| default-mode `parsed/pmuStats.csv` | `377e3624749e4e2ca4fd4589855716f20bd83f53f5b18b170e6bd9c673659e92` |
| latest `debugfs-samples.txt` | `990de8d80dfc30675032e5e6174cd46c363dc0c7dc655134ae5280c7d3253b9b` |
| latest `report.txt` | `67d7ca63e4c7404f38d54b350f009c28751310bfe962323a447fc117bb161a8c` |
| latest `runner-time.txt` | `c9c0e25935ca1021a3df0446f8423a7dea5b518a6328014c35a96dfafaa0dac5` |
| latest `sysmon.bin` | `ca2de67686508a6cbbded8b12f059b1075868735390ef916a3a4c2725319a89e` |
| latest `parsed/Summary.csv` | `c69ba8efcca3baf2084b15d31dca6cac6f6cf93fcb5f53a0fd8939385b12f29e` |
| latest `device.txt` | `08799058c5a00cd722318e416407dfd19bf3ab672b12d9d1e9ed4e328f428244` |
| latest `identity-hashes.txt` | `2837c6ceafa00e49a0f7d031ceb67dc7f0e5012089b4b1308b8b56051ad8e888` |
| latest `status.txt` | `00a57379b87621a7013ee556e32a0cf1640b04fea458967f1e72b4dab46c35bb` |
