# QCS8550 dynamic block 的 SysMon PMU 上板记录

日期：2026-12-15。状态：**ADVISORY**，单次合成探针；不是正式模型性能或质量结果。

SysMon event `0x100` 的复测数据及其与公开 ITRACE/HAP event ID 的编号差异见[复测报告](./hmx-hvx-pmu-profile-sysmon-event-rerun.md)；本页保留 default-mode 首测记录。

## 测试与身份

- 设备：QCS8550 / SM8550，CDSP，Hexagon v73；build fingerprint 为
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，ADB transport 1。
- SDK：Hexagon SDK 6.6.0.0；SysMon 与 parser 版本 10.0.29。
- 探针：`bandwidth_probe` 的 HMX 版本，`decode 256`，即 `history=256, rows=1`。输入和权重由探针生成，不是模型文件。计时覆盖重复的 `decoder_block_run` 完整 DSP 调用；探针代码请求 Q6/总线 TURBO 档，但不代表 HMX 频率被锁定。
- 采集：`sysMonApp profiler --q6 cdsp --duration 15`，未指定 `--debugLevel`，因此使用 SysMon 默认模式；用 parser 解析 `/sdcard/sysmon_cdsp.bin`。
- DSP runner 日志显示该测试模块运行在 unsigned PD。SysMon 系统级服务仍采到 PMU；本次没有从 unsigned PD 直接调用 `HAP_user_pmu`，也没有采集算子边界 PMU。

源码、编译选项、设备、工具和执行件身份保存在 [`identity.txt`](../../../build/onboard-dynamic-pmu-20261215-1037/identity.txt) 与 [`device.txt`](../../../build/onboard-dynamic-pmu-20261215-1037/device.txt)。构建身份中的源码提交为 `9bfd71c9073678c23c8b47422ffba3dbc7bec99f`；探针源码及其 SHA-256 也列在 identity 文件中。

## 结果

`report.txt` 记录 `rc=0`、单次 DSP 调用 `2.98 ms`，qtimer 起止为 `22573338486385` 至 `22573453698680`。频率按探针的 19.2 MHz qtimer 常量换算，完整测量窗口为 `6.000640 s`。下面按现有汇总规则各去掉首尾 `0.5 s`，以采样周期加权，使用中间 `5.001 s` 的 5001 个 SysMon 样本：

| 指标 | qtimer 对齐结果 |
| --- | ---: |
| Q6 实测时钟 | 1401.60 MHz |
| Q6 load | 1401.60 MCPS |
| HMX active | 194.20 MCPS |
| HMX active / Q6 load | 13.86% |
| HVX active 估算（HVX MPPS × pCPP） | 219.09 MCPS |
| HVX active 估算 / Q6 load | 15.63% |
| AXI DDR 读 | 5.23 GB/s |
| AXI DDR 写 | 0.10 GB/s |

复算式与代码：

```text
Q6_load = Σ(dt × MPPS × pCPP) / Σ(dt)
HMX_active = Σ(dt × HMX_Active_MCPS) / Σ(dt)
HVX_active_est = Σ(dt × HVX_MPPS × pCPP) / Σ(dt)
HMX_ratio = 100 × HMX_active / Q6_load
HVX_ratio = 100 × HVX_active_est / Q6_load
```

可用 [`summarize.py`](../../../tests/dynamic/probes/bandwidth_probe/summarize.py) 对原始 parser CSV 和探针 qtimer 时间戳复算；本次生成的 [`summary.tsv`](../../../build/onboard-dynamic-pmu-20261215-1037/summary.tsv) 留存了逐项结果。SysMon 自带的 `Summary.csv` 按 6.961 秒的 Group 0 汇总，显示 HMX 13%、HVX 15%；它与上表使用的 5.001 秒 qtimer 内窗略有不同，数值相符。

## 解释边界

- 本次 PMU 明确读到 `0x200,HMX_ACTIVE`，描述为 “HMX Active (mxfifo, mac, or cvt not empty)”。这证明该 SysMon/parser 组合可读 HMX 专属活动计数；它不是用 MPPS 阈值推断的 CDSP busy proxy。`0x111,HVX_PKT` 与 `HVX MPPS` 是 HVX 侧事件。
- Qualcomm [Hexagon SDK PMU 指南第 22 页](https://docs.qualcomm.com/doc/80-N2040-54/80-N2040-54.pdf#page=22)列出的 Event 256（`0x100`）可用于 HVX 活跃周期比 `C_HVX_ACTIVE / C_total × 100%`，前提是两者使用相同采样窗、计数域和周期基准。本次默认事件集没有采到 Event 256；上表的 `15.63%` 是 `HVX_MPPS × pCPP / Q6_load` 的 SysMon 推导估算，并非 Event 256 直接活跃率。
- SysMon 的 HMX ratio 是 `HMX active / Q6 load`，HVX ratio 按 `HVX MPPS × pCPP / Q6 load` 推导。它们不是本项目定义的
  `U_eff = (T_active/T_window) × (f_eff/f_ref)`。本次 parser HTML 的 5000 个 `HMX_Clock` 样本全为 `0.00`，没有可用的 HMX active 时钟或参考频率；因此 `U_eff` **不可计算**。不能把 `13.86%` 解释为“还剩 86.14% HMX 峰值算力”。
- AXI 读写数是此合成调用的实际总线采样，不以历史顺序读约 24.8 GB/s 作为分母；工作负载、频率和访问模式不同，不能据此报 DDR 带宽利用率。
- SysMon 日志显示 `DCVS enable : 1`；探针同时请求 TURBO Q6/总线投票。频率/投档并非已证明的固定条件，所以本次 PMU 结果只作资源活动诊断，不作正式性能基线。
- 本次只测整块 decode 调用的系统级 PMU。算子级 PMU、HMX 时钟、真实模型权重/输入和无 profiling 的正式 wall time仍未覆盖。

## 执行中的失败与修正

首次构建发现探针调用 `block_project` 时缺少当前接口要求的 `options` 参数；在探针中显式传 `0` 后，HVX/HMX 两个执行件均成功构建。随后原多场景脚本未能完成首个场景的报告拉取；该部分输出没有用于上表。保留了诊断原始文件，之后用已编译的 HMX 执行件单独运行 `decode 256`，runner 返回 `0`，并成功归档报告和 SysMon 数据。

## 可复核原始文件

目录：[`build/onboard-dynamic-pmu-20261215-1037/`](../../../build/onboard-dynamic-pmu-20261215-1037/)。

| 文件 / 工具 | SHA-256 |
| --- | --- |
| `block-hmx-decode256/sysmon.bin` | `5a2ff9cad4370cfaf26d4f2abb2f215178a315af76cc4c2f953bb5e64fb6d07c` |
| `block-hmx-decode256/report.txt` | `fc836253a59cf16e18f677208ca16ebcc77afe22dc463cb31d995115fe39c2b4` |
| `identity.txt` | `146b8ba31a1cbc7d29bde5486ee532f7c81e7e0a28e05be6c9f83a81649c8ee9` |
| `device.txt` | `324d21298ca740197c0f99b61317a13bc551f0637833efda2812841e3a4f2041` |
| `summary.tsv` | `b6d77c7c168937545829f59e249460fcdc7699ea0a56fbec7e057b2ac2f0e18f` |
| `block-hmx-decode256/sysmon/Summary.csv` | `d785081b4a81cc8382bcb7f419c6101a92ff3a19630d7e68b38587a035f55a7b` |
| `block-hmx-decode256/sysmon/pmuStats.csv` | `8cc1d329a95794a8fc4240cb967bd3b7731f930ec0f0743a06a16a3082614bad` |
| `tests/dynamic/probes/bandwidth_probe/summarize.py` | `9b968dec9dd3302ae53cd13899e74d190f4944e79d070575cccbd3bf41605d5f` |
| `sysmon_parser` 10.0.29 | `7d3a6e74ceb279f327b3c318d7e53d579572e56e4764e5ff4e9d4135fa3ecebc` |
