# fixed P2 RoPE 重复右操作数缓存 A/B

## 假设、范围与身份

RoPE 子阶段 profile 显示三个 `fixed_mul_codes` 子段合计占 RoPE 约 93%；Q/K RoPE 的 sign/cos/sin 右操作数按 64-code head 重复。候选仅预解码每个 head 的右操作数，原有每个输出的 double 运算表达式和舍入顺序不变；仅通过显式 `DECODER_BLOCK_FIXED_ROPE_MUL_CACHE` 启用。

- 场景：fixed P2 long decode，KV 3968→4096；每个 repetition 128 次完整调用，rep0 warm-up，rep1–5 计入，每 run 5 个样本。设备为 QCS8550 / kalama Android `13/TKQ1.231222.001/328`，transport 1，SDK Hexagon 6.6.0.0。
- source commit `9bfd71c9073678c23c8b47422ffba3dbc7bec99f`。control 的 host/skel SHA-256 为 `8e83f06a8e65bec985d0cf45f603d12622b92ed8b526b9a8a15be924539a41af` / `aac8133f210f0603ec52fe76037f4f3f66affe3d15401c5e98a500e7bb696a4b`；candidate 为 `9685d15fdf01bd0df0de4f9c34d0d2df2fd1cf283c86f6a4cacca95d29b9ea5f` / `b316d958ba058558dc23af50a93d7be2bd743273569e1aa5d5f1cae8d327e5bd`。两臂除此开关外编译选项相同。
- 五项输入均与 manifest 完全匹配：weights `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af`；hidden `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688`；C4096 `e7e363e6fefc604c342cd20297e9ad0c78743cf8d05b30ab9565932d07de0fff`；prefix K `1e9319772314928d92d318573076a1ca599e100d4418fdbc9a78acc219c6d1b6`；prefix V `2fe7329e0cb15bb248a87e61635689243a89d70712a6de47294de4e7e333df17`。QNN reference archive SHA-256 为 `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。
- 12 个设备 bundle 均通过 bundle verifier；unit exact-code 对比与 24 项 build-contract 测试通过。control/candidate/所有 repetitions 的 hidden、K、V 输出逐字节相同：hidden `0e8c31e4944ad7acdf66d0a5dac134135c318e33b119da9e854a347252628d21`；K `2d2bd08545691fd4ab21ba3b1abf90769984a85d3ca5860c0518ccf65a1b0e56`；V `c4918c44daf5cab5eb33dfe952d23798824587ddf7c6302c21159e7211899590`。该固定输出与已通过 P2 fixed→QNN 数值门的输出相同，门值见[前序 profile/A-B 记录](./qnn-aligned-fixed-p2-av-headpair-abba-20261216.md)。
- 两臂 build、12 份原始设备输出、完整输入/environment snapshots、源文件和测试见[实验归档](../../../artifacts/qnn-evidence/fixed-p2-rope-mul-cache-abba-20261216.tar.gz)，SHA-256 `1b0ecb19af5dc60a803c49bda81cf1fd02746e075637496069b4b72833c771c4`，已登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。

## 完整调用时长

每行是该轮每臂 10 个正式 repetition 的 P50 与样本范围；差值为 candidate 相对 control。

| 轮次 | control P50 (ms) | candidate P50 (ms) | 差值 | candidate 更快的配对样本 |
| --- | ---: | ---: | ---: | ---: |
| R1：A1-B1-B2-A2 | 889.351126 | 868.673750 | -2.3250% | 7/10 |
| R2：B3-A3-A4-B4 | 893.339011 | 868.656614 | -2.7629% | 8/10 |
| R3：A5-B5-B6-A6 | 889.173100 | 868.335938 | -2.3434% | 10/10 |
| pooled，30 samples/arm | 889.750810 | 868.656614 | **-2.3708%** | **25/30** |

pooled 配对差值中位数为 **-2.2107%**；三轮配对中位数分别为 -2.1886%、-2.8547%、-2.1543%。control 范围 `882.443172–925.959685 ms` 与 candidate `836.807600–912.256557 ms` 重叠。两臂运行期间没有记录 HTP/DSP frequency，因此观察到的收益仍为 fixed-vs-fixed **ADVISORY**，不能据此更新官方 QNN/fixed 性能差距。

## 结论与后续

该缓存候选在 exact-code 测试和本次 P2 完整调用输出上均保持原结果；三轮交错样本均观察到约 2.2–2.9% 的配对中位数改善。**保留为显式实验开关，不晋级默认**：设备时钟未记录，且样本范围重叠。当前官方 QNN/fixed P2 对齐数字仍以[官方 QNN 交错复测报告](./qnn-aligned-fixed-p2-current-interleaved-20261216.md)为准，不把本次 fixed-vs-fixed A/B 外推为 QNN 收益。

下一步应在同一设备、同一 P2 输入上重新交错运行官方 QNN 与该 candidate fixed build，并同时归档 QNN/runtime/context、device clock/vote snapshots 和完整调用输出；只有身份与计时条件可比后，才能判断 QNN 性能差距是否收敛。
