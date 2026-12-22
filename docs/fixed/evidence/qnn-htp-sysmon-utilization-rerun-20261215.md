# QNN HTP short P1 的 SysMon/debugfs 利用率复测

日期：2026-12-15。状态：**采集成功，Q0 结果仍为 UNQUALIFIED**。这是 QCS8550/CDSP 系统级观测，不是 per-process 硬件计数，也不是 whole-model token throughput。

## 测试对象与身份

- 设备：QCS8550 / SM8550，CDSP，Hexagon v73，transport 1；Android fingerprint 为 `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。
- 执行路径：QNN SDK 2.34.0.250424 的 HTP backend 与冻结的 P1 stateful graph context。设备侧 sequence host harness 为项目冻结的 `qcs_qnn_stateful`，SHA-256 `359da534f33cfe24921fb1e92eca90f4052fec7f71d6dbcd1666141285730812`；这是 QNN HTP graph/context 执行，不是 fixed-route DSP 复刻，也不是直接运行 `qnn-net-run` CLI 的完整模型应用。
- 图：`model.layers.12` 的 P1 short sequence，从 KV 长度 0 执行 512 个单 token block step。一个预热重复丢弃，随后 5 个完整正式重复。
- 性能配置：balanced，`perf=none`，无 client clock vote，时钟未锁定；SysMon default mode，`dcvs enable: 1`。
- 正式 collector：冻结 commit `27a32a616f3bdd4d1a7c0ec4f3d0f9ca5dfc3cdc`，SHA-256 `9d9260c91c6ebe0d4185a4c8d06ca9bac0e20564e0bdeeb05c83c45c719bf92d`。使用的输入 freeze SHA-256 为 `7697e053d3636ff7f9012da5789568cefc1999719743785b61b04e3168f26f12`；P1 stateful context SHA-256 为 `13595c9444129d3493867cc14040619b606690f56169304e6e840ab3f4c4669e`；graph identity SHA-256 为 `2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`。
- 设备 serial SHA-256 为 `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`；runner source commit 为 `1792da0046e8120d202f5428c71ba8dd8f76e5c1`。QNN SDK/runtime、输入与部署文件的完整身份见 collector 的 [`identity.txt`](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-060424/identity.txt) 和 [`files.sha256`](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-060424/P1/sequence/process1/files.sha256)。
- QNN collector 的输出检查为 `PASS`，5 个正式重复均完成；证据目录仍明确标记 `UNQUALIFIED`，因为独立数值与 archive verification 尚未完成。因此下列数据是本轮观测，不应引用为已签署的正式性能基线。

## 利用率结果

SysMon 按 default mode 采集 60 秒，parser 生成一个 CDSP Group 0，组内总时长 14.097 秒、active time 13.672 秒。该组报告：

| 指标 | SysMon Group 0 | 同轮 debugfs runner-present 窗口 |
| --- | ---: | ---: |
| Q6 utilization | **70%** | 不提供等价 utilization 字段 |
| HVX utilization | **39%** | **37.45%** |
| HMX utilization | **6%** | **5.73%** |
| Q6 load | 341.70 MCPS | 372.65 MCPS |
| Core clock | Final DSP clock 平均 473.93 MHz | 460.8 MHz（33 个边缘裁剪样本均相同） |
| HMX active | 20.32 MCPS | — |

debugfs 原始轮询共 85 个有效样本，其中 35 个样本检测到设备侧 `qcs_qnn_stateful` 进程；移除 runner-present 窗口首尾各一个样本后，以余下 33 个样本作等权算术平均。Q6 load 均值为 372,652 KCPS，即 372.65 MCPS。此窗口按进程存在状态划分，不等价于对 accelerator kernel 的逐周期归因。

`Q6 utilization`、`Q6 load` 和 `Core clock` 是不同量：70% 来自 SysMon 的 utilization 字段；341.70 MCPS 是 Q6 load；不能把后两者混称为 Q6 utilization。HVX/HMX 百分比使用 SysMon 和 debugfs 各自原始字段，未转换成峰值算力利用率。

SysMon `Summary.csv` 的 Start/End time 与 debugfs 的 Android uptime 使用不同计时域，本轮没有新增跨域时钟校准；因此分别报告 SysMon Group 0 和按进程存在状态筛选的 debugfs 统计，不声称两者边界逐样本完全重合。

## QNN 序列计时

QNN `P1/sequence` 完整调用计时的 5 个正式样本（不含预热）为 1.883856523、1.880054777、1.866567807、1.909380052、1.891269872 秒；排序后 P50 为 **1.883856523 秒 / 512-step sequence**，范围 1.866567807–1.909380052 秒。对应每个 block step 的序列平均时间约 **3.6794 ms**。它是一个 block/layer 的 512-step 场景，不是完整模型生成速度。

## 与此前 dynamic 观测的边界

此前 dynamic synthetic `decode 256` 的最新 SysMon default-mode Group 0 为 Q6/HVX/HMX **97%/15%/13%**（parser 未舍入 Q6 为 96.63%）；本轮 QNN P1 为 **70%/39%/6%**。两轮均是 CDSP 系统级观测，但 workload、调用持续时间和活动窗口不同，不能据此断言某实现更高效，也不能把差异归因于数据搬运或其他非 HVX/HMX 操作。

## 可复核输出

- 原始与解析后的联合采集：[onboard-qnn-q0-short-sysmon-20261215-060424](../../../build/onboard-qnn-q0-short-sysmon-20261215-060424/)
- 原始 debugfs JSONL：[debugfs-samples.jsonl](../../../build/onboard-qnn-q0-short-sysmon-20261215-060424/debugfs-samples.jsonl)；原始字节备份：[debugfs-samples-raw.jsonlog](../../../build/onboard-qnn-q0-short-sysmon-20261215-060424/debugfs-samples-raw.jsonlog)
- debugfs 全窗与边缘裁剪统计：[debugfs-analysis.txt](../../../build/onboard-qnn-q0-short-sysmon-20261215-060424/debugfs-analysis.txt)
- SysMon 汇总：[Summary.csv](../../../build/onboard-qnn-q0-short-sysmon-20261215-060424/parsed/Summary.csv)；PMU 汇总：[pmuStats.csv](../../../build/onboard-qnn-q0-short-sysmon-20261215-060424/parsed/pmuStats.csv)
- QNN 正式 collector 原始结果：[q0-short-pmu-capture-20261215-060424](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-060424/)
- QNN 五次正式重复汇总：[q0-short-capture.tsv](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-060424/q0-short-capture.tsv)；逐 step 原始计时：[steps.tsv](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-060424/P1/sequence/process1/out/steps.tsv)；输出检查：[check_outputs.txt](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-060424/P1/sequence/process1/check_outputs.txt)

关键 SHA-256：

| 输出 | SHA-256 |
| --- | --- |
| `sysmon.bin` | `9aa5f9f0e361f2bd1c5388df654b85f8121082fd3f8e7156422abadfd6f3d341` |
| `parsed/Summary.csv` | `4e462a56cd16be2ee9683b0c19fcd30c062edfdd67a50cf23584dbbe9c7867ca` |
| `parsed/pmuStats.csv` | `7e88145d55c2399d408dbb473c1b4176ebdb97e14d495de90069b7070bf46d3a` |
| `debugfs-samples.jsonl` | `9ef37680987bb5204f64d18573456639f31a465faeb4629c3783b9568cfcc563` |
| `debugfs-analysis.txt` | `d2a69fa456b470d1c84c5ee0eb14bf42bc16995e34de792567116005f0072599` |
| QNN `q0-short-capture.tsv` | `4a5401b6e362bb58acf896e5727896d742ceacf71b6ae37d381f5f325b47da29` |
