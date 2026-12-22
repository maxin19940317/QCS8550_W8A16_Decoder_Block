# Fixed HMX gate/up 投影 P2 候选复测

日期：2026-12-16。此轮验证了固定路线仅将 gate/up 投影切换到 HMX 的显式候选；候选不通过完整调用性能门，已从构建开关中撤回，不晋级默认。

## 问题与执行身份

- 设备：QCS8550 / kalama，Android 指纹 `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，adb transport 1。
- P2 场景：KV 3968→4096，每个 formal repetition 为 128 次单 token RPC；执行顺序 **control A1 → HMX candidate B1 → HMX candidate B2 → control A2**。每次 6 个 repetition，rep0 为 warm-up，统计 rep1–5。
- candidate 另运行一次 short formal 场景（512 次单 token RPC/repetition），检查 HMX gate/up 数值资格。
- 两臂采用相同的 fixed P2 优化组合；唯一功能差异是 candidate 的 `DECODER_BLOCK_FIXED_HMX_FFN_PROJ`，只选择 gate/up。完整 build identity、源码哈希和输入记录包含在本地证据包中。
- P2 输入均与 manifest 对应：hidden `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688`、weights `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af`、c4096 `e7e363e6fefc604c342cd20297e9ad0c78743cf8d05b30ab9565932d07de0fff`、prefix K `1e9319772314928d92d318573076a1ca599e100d4418fdbc9a78acc219c6d1b6`、prefix V `2fe7329e0cb15bb248a87e61635689243a89d70712a6de47294de4e7e333df17`。
- QNN reference archive SHA-256：`fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`，与仓库登记值一致。fixed 数值判定使用 `qnn_aligned_acceptance.json` 和 `qnn_aligned_numeric.json` 的现有逐行比较逻辑。

## 数值结果

Long 的 A1/B1/B2/A2 所有 repetition 均通过 fixed→QNN 门，拒绝行数为 0。control 与 candidate 的 hidden/K/V 输出在四轮之间逐字节相同：

| 张量 | 最坏 relative L2 | median relative L2 | max abs | 拒绝行 |
| --- | ---: | ---: | ---: | ---: |
| hidden_out | 0.00153943355 | 0.000429485822 | 0.00444739911 | 0 |
| K | 0.0000908273552 | 0.0000528445837 | 0.000960927573 | 0 |
| V | 0.000195677 | 0.0000531942885 | 0.000340761762 | 0 |

Candidate short 的三个张量也全部通过，拒绝行数为 0：hidden_out 最坏/median relative L2 为 `0.00497226278 / 0.000470330658`，max abs `0.0138912195`；K 为 `0.00013020167 / 0.0000840089873`，max abs `0.000839070359`；V 为 `0.000217757098 / 0.0000788398897`，max abs `0.000407806918`。

Long 输出 SHA-256（control 和 candidate 相同）：hidden `0e8c31e4944ad7acdf66d0a5dac134135c318e33b119da9e854a347252628d21`；K `2d2bd08545691fd4ab21ba3b1abf90769984a85d3ca5860c0518ccf65a1b0e56`；V `c4918c44daf5cab5eb33dfe952d23798824587ddf7c6302c21159e7211899590`。

## 完整调用性能

使用每个 repetition 内 128 个 RPC 的 `start_ns`/`end_ns` 时长求和；报告 warm-up 后 5 个 repetition 的 P50 和范围。

| 顺序 | control P50 | HMX candidate P50 | candidate 增幅 |
| --- | ---: | ---: | ---: |
| A1→B1 | 888.501712 ms | 1255.876456 ms | 41.3477% |
| B2→A2 | 911.473491 ms | 1254.731557 ms | 37.6597% |
| pooled（各 10 个样本） | 898.051094 ms | 1255.206296 ms | **39.7700%** |
| pooled 范围 | 883.759164–934.592445 ms | 1245.931454–1265.252975 ms | 不重叠 |

另以 profile build 对 A/B 各采集 6 个 repetition，丢弃 rep0；每个分段对 128 次调用求和，按 19.2 MHz QTimer（每毫秒 19,200 ticks）换算为毫秒。`PROJECT` 中位数由 control 的 `207.884 ms` 增至 candidate 的 `569.134 ms`（增加 `361.249 ms`，+173.8%）；`ATTENTION` 分别为 `309.729 ms` 和 `309.807 ms`。完整调用差异主要落在 projection 分段；该分段聚合了多次投影，因此当前证据还不能精确拆出 HMX 运算、搬运和同步各自的占比。

## 结论与边界

- 数值：long、short 测试范围内通过 QNN fixed 数值门；输出未因候选改变。
- 性能：HMX gate/up 候选在两轮 P2 交错测试中均显著慢于 fixed control，拒绝该候选。**撤回 `DECODER_BLOCK_FIXED_HMX_FFN_PROJ` 开关及其路由；保留原有完整 HMX projection reference 开关。**
- 首次候选失败也定位到一处 HMX API 假设：带 multiplier cache 的 `projection_for()` 传入的是 projection struct 副本，按 struct 地址推导 op index 会误拒绝 Q 投影。HMX op 现在按稳定的 `codes` 指针识别，并由 fake-HMX 测试覆盖副本输入。
- 设备 thermal status 采样为 0；HTP clocks 没有锁定或完整记录，因此本轮固定路线 A/B 仍是 advisory。没有在本轮重跑官方 QNN，不能用本数据更新 fixed/QNN 性能差距或宣称完成 QNN 性能对齐。
- 完整 raw 输出、输入/设备/build identity、环境快照及 profile 文件保存在本地证据包 [hmx-ffn-R1-evidence.tar.gz](../../../build/hmx-ffn-R1-evidence.tar.gz)，SHA-256 `5f1dbe867ae7ed813b2c062bcc9eb8e1e2b9f981486904dc8e046e888bd98ab0`。该包保存在 `build/`，尚未登记到 `artifacts/manifest.sha256`；跨环境复用前需按仓库证据流程归档并登记。

后续应回到 HVX attention 的可证伪完整调用候选；既有 P2 profile 显示 attention 是主要分段之一，而本轮 HMX gate/up 路径已被实测否决。继续分解 attention 子阶段时仍需保持 worker 汇总 ticks 与完整调用 wall 的口径区分。
