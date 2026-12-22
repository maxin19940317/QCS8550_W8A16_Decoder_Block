# 证据身份绑定

## 为什么先做身份核验

optrace、profile、skel 反汇编和设备时长只有在它们对应同一运行对象时才能互相解释。文件名相同、同一 SDK 目录、同一天采集或“看起来是 v73”都不足以绑定身份。

## 每份证据记录的身份

至少记录以下适用字段；不适用时明确写明，不要留成含义不清的空值。

| 类别 | 必需信息 |
| --- | --- |
| 目标 workload | graph/context 身份、block/config、KV length、token 数、stateful/reset、输入列表 |
| 外部数据 | hidden/state/weights/constants/mask/position tensors 的来源和 SHA-256 |
| QNN 软件 | QNN SDK/runtime 版本；`qnn-net-run`、`libQnnHtp.so`、`libQnnSystem.so`、HTP stub、HTP skel 等实际执行文件的 SHA-256 |
| 设备 | 型号/SoC、DSP/HTP 版本、固件/build fingerprint、transport 选择；序列号按既有证据流程脱敏或只存 SHA |
| 仓库实现 | route、源码/build identity、编译开关、host 和 skel 哈希、输入 manifest 身份 |
| 采集条件 | 完整命令、profiling level/options、warm-up/repeats、DCVS、client vote/burst、锁频状态和采集时间 |
| 结果 | 原始输出路径、文件哈希、解析器/工具版本、派生统计的公式与过滤规则 |

本仓库接受的外部 model、weights、state 和 device-output 文件必须与 `artifacts/manifest.sha256` 中 SHA-256 匹配。不得把未登记的外部输出包装成正式 reference。

## 分层绑定

1. **对象一致**：确定 graph/context 与输入 state 的来源、长度、dtype/quantization 和 hash。
2. **runtime 一致**：逐个核对 host runtime、backend、stub、skel、工具版本；对照执行身份记录，而不是只读本机 SDK 目录。
3. **设备一致**：把 profile 与完整调用绑定到目标 SoC/固件。工具解析出的设备名不能替代原始设备身份。
4. **实验一致**：记录时钟、DCVS、vote、warm-up、重复次数、执行顺序。身份相同不等于计时条件相同。
5. **归档完整**：保留原始输入身份、profile、日志、命令、解析产物和哈希；报告中的派生值必须能从归档重算。

身份不完整时降级结论等级：可以描述“观察到的样本”，不可宣称是目标版本的确定映射或可复现性能基线。

## 仓库已有的 2026-12-15 / 12-16 绑定

当前证据显示 P1 B1/B2 与三轮官方 QNN optrace（12-15）以及 P2 A1/A2 的 K5 采集（12-16）使用相同 runtime/skel 身份；`libQnnHtpV73Skel.so` SHA-256 为：

```text
68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27
```

12-16 A1/A2 的 `identity.txt` 另记录 QNN SDK 为 2.34.0.250424、`htp_performance` 为 custom burst votes（DCVS off、core/bus MAX corner）、clocks 未锁且未记录。

完整 runtime、context、设备、输入和采集条件见 [QNN evidence report](../../../../docs/common/evidence/qnn-aligned-fixed-p1-rerun-20261215.md)、[P1 A-B-A-B report](../../../../docs/common/evidence/p1-dynamic-qnn-ab-rerun-20261215.md) 与 [K5 optrace 复算](../../../../docs/common/evidence/qnn-c4096-k5-optrace-review-20261216.md)。该 SHA 是特定日期的样本身份，不得硬编码成未来测试的期望值。

## 差异处理

- runtime/skel/context/input hash 不匹配：分开报告样本，不合并周期或性能数据。
- profile option、burst/DCVS 或时钟策略不同：可以对比结构性映射；不可把周期或 wall 的差值归因到实现本身。
- 同一输入 shape 但 state 或数值内容不同：不是等价输入。
- 外部输出缺少 manifest 身份：保留作探索，不用于验收。
- 静态二进制匹配但无运行时 trace：只能说二进制包含某调用可能性，不能说目标 graph node 实际执行它。
