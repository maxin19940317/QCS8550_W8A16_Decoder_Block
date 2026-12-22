# Dynamic 与 QNN HTP 的 P1 交替复测

日期：2026-12-15。设备：QCS8550 / SM8550，CDSP，Hexagon v73。状态：**四轮采集完成，时序及计数完整；QNN 采集资格仍为 `UNQUALIFIED`**。

## 结论

在相同的 P1 short workload（H=896、KV=128、head dim=64，从 KV 长度 0 连续执行 512 个单 token step）下，按 dynamic、QNN、dynamic、QNN 的顺序交替运行：

- Dynamic 两轮的 formal P50 为 **2.128180 s**、**2.147665 s**；QNN 两轮为 **1.908206 s**、**1.900017 s**。
- 两个配对中，QNN 的序列延迟分别低 **10.34%**、**11.53%**。合并每路线 10 个 formal 样本后，P50 为 dynamic **2.140362 s**、QNN **1.904111 s**，QNN 低 **11.04%**。
- 这说明本次测得的 QNN P1 完整序列延迟较低；它不是完整模型 token throughput，也不能单凭这些数据断言哪条路线的计算效率更高。

| 顺序 | 路线 | 512-step formal P50 | formal 最小–最大 | SysMon Q6/HVX/HMX | SysMon Q6 load / DSP clock |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Dynamic | 2.128180 s | 2.064287–2.238300 s | 83% / 15% / 11% | 1178.40 MCPS / 1401.02 MHz |
| B1 | QNN HTP | 1.908206 s | 1.866054–1.917354 s | 72% / 39% / 6% | 344.64 MCPS / 473.11 MHz |
| A2 | Dynamic | 2.147665 s | 2.116927–2.200294 s | 83% / 15% / 11% | 1174.94 MCPS / 1400.99 MHz |
| B2 | QNN HTP | 1.900017 s | 1.868341–2.049534 s | 70% / 39% / 6% | 343.77 MCPS / 472.73 MHz |

SysMon 的 HVX/HMX 与 Q6 utilization 是 **CDSP 系统级**指标，并非按进程归因。runner-present 的 debugfs 样本呈现相同趋势：Dynamic A1/A2 的 HVX/HMX 均值为 14.00%/11.44%、13.36%/11.48%；QNN B1/B2 为 35.60%/5.46%、36.58%/5.58%。这些均值是 runner 进程存在窗口内、首尾各裁一条后的等权样本均值；仍不能解释为 accelerator kernel 的 per-process 利用率。

## 对齐条件与解释边界

- 四轮使用同一设备、P1 workload 和共享 hidden 输入；hidden SHA-256 为 `500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c`。Dynamic 的 weights/constants/hidden 输入 SHA 与仓库 manifest 一致，A1/A2 输入清单相同。
- 每轮 1 次 warmup + 5 次 formal；Dynamic 每次 formal 恰有 512 个成功 step，QNN 每次 formal 也恰有 512 个成功 step。两路线每轮均无失败 step，四轮 runner、SysMon、sampler、parser 的退出码均为 0。
- 时序 P50 按 512-step sequence 计算：Dynamic 对每个 formal repetition 的 512 个 `start_ns`–`end_ns` 区间求和；QNN 使用冻结 collector 对应的 sequence 总时长。B2 有一个较慢样本（2.049534 s），因此同时给出每轮范围，不只报告合并 P50。
- 这是 **整套 formal suite 级别**的 A-B-A-B 交替，不是逐 token 穿插。SysMon 与 debugfs 的计时域不同，没有声称两个监测窗口逐样本精确重合。
- 两路线实际 DSP 时钟没有锁到相同值：Dynamic 的 SysMon 平均 DSP clock 约 1401 MHz，QNN 约 473 MHz；QNN 使用 balanced profile、`htp_performance none`（无 client clock vote），DCVS 开启。Dynamic 是本仓库默认 HMX projection + HVX attention 构建。故结果比较的是各自本次默认执行行为，**不是固定频率下的纯 kernel 对比**；利用率差异不能直接归因为搬运、空闲或实现效率。
- QNN `check_outputs.txt` 为 `PASS`，但 collector 与 `q0-short-capture.tsv` 仍标记 `UNQUALIFIED`（缺少独立数值和 archive verification）。该 PASS 不能替代独立的数值资格审查；本报告不声称两路线输出已完成独立等价验证。
- QNN 路线调用 Qualcomm QNN HTP runtime 执行冻结 stateful graph；设备侧 `qcs_qnn_stateful` 是该项目的 host harness，并非 `qnn-net-run` 全模型应用，也不是本仓库 fixed-route 复刻。

## 身份与复核材料

运行顺序与 binary SHA 已写入 [run-order.tsv](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/run-order.tsv)：A1/A2 的 runner SHA 为 `e30534fac3373506d21cbecb2905b23972c0b2c716ef0f646265f119f948fd55`，QNN B1/B2 的 runner SHA 为 `359da534f33cfe24921fb1e92eca90f4052fec7f71d6dbcd1666141285730812`。A 轮 debugfs 检测到的进程名为 `decoder_block_host`，B 轮为 `qcs_qnn_stateful`；四轮各有独立目录、SysMon 输出和采样文件，因此可明确区分路线。Dynamic build 的 source commit 为 `9bfd71c9073678c23c8b47422ffba3dbc7bec99f`，skel SHA 为 `c22425f95f1e7dd463ab62f3bc9260d311adf74769d53e708bb4fe40fa1ad8cc`。

QNN collector SHA 为 `9d9260c91c6ebe0d4185a4c8d06ca9bac0e20564e0bdeeb05c83c45c719bf92d`，冻结 Q0 protocol SHA 为 `f0996405220243ac0ba43bc8641a1dba93bcc1c7d444f4a9b4ca247491066fac`，P1 stateful context SHA 为 `13595c9444129d3493867cc14040619b606690f56169304e6e840ab3f4c4669e`，graph identity SHA 为 `2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`。设备 serial 仅记录 SHA-256：`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。

| 证据 | 路径 |
| --- | --- |
| 本轮全部原始输出、四个独立 run 目录 | [capture-20261215-065746](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/) |
| 复算后的逐轮汇总 | [ab-summary.tsv](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/ab-summary.tsv) |
| Dynamic A1/A2 逐 step 计时 | [A1 steps.tsv](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/dynamic-A1/short/raw/steps.tsv)、[A2 steps.tsv](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/dynamic-A2/short/raw/steps.tsv) |
| 四轮 SysMon Group 0 汇总 | [A1](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/A1/parsed/Summary.csv)、[B1](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/B1/parsed/Summary.csv)、[A2](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/A2/parsed/Summary.csv)、[B2](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/B2/parsed/Summary.csv) |
| 四轮 debugfs 原始采样 | [A1](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/A1/debugfs-samples.jsonl)、[B1](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/B1/debugfs-samples.jsonl)、[A2](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/A2/debugfs-samples.jsonl)、[B2](../../../build/ab-qnn-p1-align-20261215-1455/capture-20261215-065746/B2/debugfs-samples.jsonl) |
| QNN B1/B2 collector 结果与身份 | [B1 capture](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-065746-B1/)、[B2 capture](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-065746-B2/) |
| QNN B1/B2 输出检查 | [B1 check_outputs.txt](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-065746-B1/P1/sequence/process1/check_outputs.txt)、[B2 check_outputs.txt](../../../../QCS8550_Decoder_Quant/build/q0-short-pmu-source-27a32a/build/q0-short-pmu-capture-20261215-065746-B2/P1/sequence/process1/check_outputs.txt) |
| 首次 QNN P1 利用率复测的设备/采集背景 | [qnn-htp-sysmon-utilization-rerun-20261215.md](../../fixed/evidence/qnn-htp-sysmon-utilization-rerun-20261215.md) |

关键采集文件 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `run-order.tsv` | `9f2ef8bdbaae880f6c02d95e29a43951abcfc6de057ddb685f87a5b193188c45` |
| `ab-summary.tsv` | `d53866e123cb186b1fa061966b17302e7c30329ccf0b33c4d01f47315463a05f` |
| Dynamic A1/A2 `steps.tsv` | `8910369d539bb2082229733aabdf3b228cf6cd7208f105d90fd5f9d5cfa4a3c5` / `bd123281e2e8a92cad1924982bd96848a8d307ef86f20059f268e4dc0fcb4456` |
| QNN B1/B2 `q0-short-capture.tsv` | `781d36077dcd04d27b10d6a9240d69bbe2d5398e0d493da201ff14d3c4ea01c2` / `7fb7e5e9650d34e70e67325a26fd316bd6ad5d2054e9390f1c5d8392db9cc414` |
| SysMon `Summary.csv` A1/B1/A2/B2 | `e1d5f83d1e884553a6961e12faa8fb3a3a61e365015e8a24b5b1ced2052f6fb7` / `d440eb64d4fd3bf5fd86e7f6595c222c63e1ef400f542e5602fa24b08696be74` / `b95db48502f08bd52ab4d93d7b41bc4e8d60434036eb1bd34a55d6e67be5adb3` / `ca285b6b25457ea0fe8f0acd11f0f330be55f05bf1fa95aff6d1feaf5f522ac3` |
