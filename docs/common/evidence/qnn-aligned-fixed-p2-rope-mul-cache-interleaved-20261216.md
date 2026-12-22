# QNN 与 fixed RoPE 缓存 P2 交错复测

## 范围与身份

本轮只比较 P2 long decode：KV 3968→4096，每个 repetition 是 128 次完整单 token 调用。顺序为 **官方 QNN A1 → fixed RoPE 缓存候选 B1 → 官方 QNN A2 → fixed RoPE 缓存候选 B2**。每个 run 丢弃 rep0 warm-up，统计 rep1–5；每臂共 10 个正式样本。

- 设备：QCS8550 / kalama，Android `13/TKQ1.231222.001/328`，ADB transport 1。
- QNN host commit `349eeb29f1c2f0bf255f25422f7722a678938392`，graph identity SHA-256 `2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`，冻结输入 `freeze.txt` SHA-256 `7697e053d3636ff7f9012da5789568cefc1999719743785b61b04e3168f26f12`。A1/A2 的 runtime、graph、host、设备和输入文件哈希集一致；两轮都通过 K5 四个 graph case 的七个 HMX projection 检查。
- 原记录中的 SNPE/QNN SDK 目录本轮已不存在。runner 改用 `/home/maxin/Code/queinfer/infer_engine/inference_driver/qnn/2.34.0.250424`；`libQnnHtp.so`、`libQnnSystem.so`、HTP stub/skel、`qnn-net-run`、profile viewer 和两个 profiling reader 共九个执行/解析文件的 SHA-256 均与此前 formal identity 相同。路径改变已记录，不以路径相同替代文件身份核验。
- fixed build 为 `qnn_aligned_fixed_a16_v1`，显式启用 `DECODER_BLOCK_FIXED_ROPE_MUL_CACHE`，source commit `9bfd71c9073678c23c8b47422ffba3dbc7bec99f`；host/skel SHA-256 分别为 `9685d15fdf01bd0df0de4f9c34d0d2df2fd1cf283c86f6a4cacca95d29b9ea5f` / `b316d958ba058558dc23af50a93d7be2bd743273569e1aa5d5f1cae8d327e5bd`。B1/B2 build identity 与输入哈希逐项一致。
- fixed 输入与已登记 P2 输入相同：weights `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af`；hidden `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688`；C4096 `e7e363e6fefc604c342cd20297e9ad0c78743cf8d05b30ab9565932d07de0fff`；prefix K `1e9319772314928d92d318573076a1ca599e100d4418fdbc9a78acc219c6d1b6`；prefix V `2fe7329e0cb15bb248a87e61635689243a89d70712a6de47294de4e7e333df17`。

QNN A1/A2 的 P2 输出检查均 PASS，K4 通过；P2 没有 K3-D 超限。两轮、所有 repetition 的 QNN 输出逐字节相同：hidden `bf5a772552b771884bdc3cbbf0dd5f8510b31b6730eefdb2eb12e565c9e50220`；K `6f979d9bf0da572343ca9b330fbe8e5c8b3bc22a23c82b39071a9b3d4f17cd5b`；V `1a1f2ed6c424d61b24652878df93bff4f705b6e5b70adb448fe363f38221adb4`。fixed B1/B2 的 hidden、K、V 在所有 repetition 间也逐字节一致，且与此前已通过 fixed→QNN 数值门的输出哈希相同。

## 数值结果

按 `qnn_aligned_numeric.json` 的 long-stateful encoding 和 `qnn_aligned_acceptance.json` 门线，对每轮 fixed 输出与同轮 QNN P2 输出复算：

| 张量 | 最坏 relative L2 | median relative L2 | max abs | 拒绝行 |
| --- | ---: | ---: | ---: | ---: |
| hidden_out | 0.00153943355 | 0.000429485822 | 0.00444739911 | 0 |
| K | 0.0000908273552 | 0.0000528445837 | 0.000960927573 | 0 |
| V | 0.000195677 | 0.0000531942885 | 0.000340761762 | 0 |

数值门通过仅适用于本轮 P2 张量、输入和 build identity；它不等于 P1 数值通过，也不代表模型质量结论。A1/A2 的 P1 sequence 仍各有 9 个位置触发 K3-D 诊断拒绝，已保留在正式 runner 结果中，与本报告的 P2 判定分开。

## 完整调用时长

QNN `interval_total_us` 是每个 repetition 各 step wall time 之和；fixed 使用仓库 `read_fixed_trace` 校验完整 128 步后累计每次 RPC wall time。两边均排除 rep0，比较同一计时口径。比值定义为 `fixed P50 / QNN P50`。

| 轮次 | 官方 QNN P50 (范围) | fixed 候选 P50 (范围) | fixed / QNN |
| --- | ---: | ---: | ---: |
| A1→B1，各 5 个样本 | 822.321766 (802.471770–856.539794) ms | 871.551242 (866.987346–906.311717) ms | 1.059866×，慢 5.9866% |
| A2→B2，各 5 个样本 | 825.316659 (815.544217–853.812141) ms | 879.582180 (843.085469–951.104999) ms | 1.065751×，慢 6.5751% |
| pooled，各 10 个样本 | 823.306557 (802.471770–856.539794) ms | 874.559681 (843.085469–951.104999) ms | **1.062253×，慢 6.2253%** |

两轮中位数方向一致，但 pooled 样本范围有重叠。相较既有 QNN/fixed 交错报告的 10.2364% 差距，本轮观测为 6.2253%；两轮计时条件并未锁定/归一化，因此只能记录为新一组观测，不能把差值变化归因于 RoPE 缓存或宣称性能已对齐。RoPE 缓存继续保留显式实验开关，不晋级默认。

## 时钟证据边界

两次 SysMon CDSP capture 均以 `--duration 300` 运行，分别与 A1/B1、A2/B2 交错批次重叠。Parser 按 `MPPS > 50` 汇总的加权样本为：

| 采集窗口 | 忙碌 / 空闲采样 | QDSP6 clk 均值 (范围) | Measured BIMC 均值 (范围) |
| --- | ---: | ---: | ---: |
| A1/B1 批次 | 21.7 / 8.5 s | 1430.3 (460.8–1478.4) MHz | 3615.7 (547.4–4237.3) MHz |
| A2/B2 批次 | 27.1 / 9.0 s | 1438.6 (460.8–1478.4) MHz | 3602.4 (547.4–4237.3) MHz |

两批采样窗口混合了 QNN、fixed 和空闲区间，无法将样本归属到具体方案或某个 P2 repetition；QNN identity 也明确记录 clocks 未锁定/未记录。SysMon 的 `HMX Active` 列为 0，故本次没有得到可用于比较 HMX 活动的有效证据；HVX MPPS 也不是 HTP node utilization。以上时钟数字不用于频率归一化或 QNN HMX/HVX 映射结论。

## 归档与结论

QNN A1/A2 完整 formal collection、fixed B1/B2 原始设备 bundle、候选 build、两次 SysMon 原始文件与 parser 输出已打包：[交错复测归档](../../../artifacts/qnn-evidence/qnn-fixed-p2-rope-mul-cache-interleaved-20261216.tar.gz)，SHA-256 `d11729d0dfffafad17efcc4925be08ae560c24a40e71295e2861dfbdc9d5c304`，已登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。

本轮确认：RoPE 缓存候选在 P2 上数值合格、输出可重复，完整调用中位数比官方 QNN 慢约 6.23%。因此仍未完成 QNN 性能对齐；QNN HMX/HVX 资源归属也没有被这批 SysMon 数字解决。后续应保持同一输入和 identity，做能按单方案窗口归属的资源采样，并针对剩余约 6% wall 差距用 P2 分阶段 profile 提出下一条单变量、可证伪实验。
