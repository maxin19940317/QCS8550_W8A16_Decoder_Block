# Fixed T512 RoPE 精确映射与整数乘法

## 范围和方案

空 KV、T512 prefill，接续 position 512 decode。实验构建使用 AV 前缀、投影
预计算及整数重定标、score LUT、QK 和 SwiGLU 整数路径；默认路径不变。
`DECODER_BLOCK_FIXED_T512_ROPE_MAP` 在初始化时为 Q、K 分别生成正负各一张
65,536 项 U16 表，共 512 KiB，依次保留 swap 和 sign 两次重定标。仅对 sign
恰为 ±1 的元素查表，其他有限值保留原路径；每行 cos/sin 的解码移出 head 循环。

`DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER` 与
`DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER` 可分别启用，均依赖映射开关。
它们复用 SwiGLU 的整数乘法护栏：Q32 向下截断乘子，限制 scale、乘子及中心码
乘积的范围，计入截断误差并保留 binary64 误差余量；靠近舍入边界或不满足范围
时回退原浮点表达式。cos、sin 和后续 add 的各级舍入均未合并。

## 正确性

Q、K 编码和一个饱和测试编码下，对正负两张映射表的全部输入码逐项核对；
主机测试还覆盖非 ±1 sign、2,621,440 个不同乘法输入、饱和、快路径与回退。
真实输入的 Q/K RoPE 与独立量化 CPU 参考逐码比较：

| 检查 | 码数 | 差异 |
| --- | ---: | ---: |
| 整块映射候选 Q-RoPE / K-RoPE | 458,752 / 65,536 | 0 / 0 |
| 整块双整数候选 Q-RoPE / K-RoPE | 458,752 / 65,536 | 0 / 0 |
| 双整数候选真机独立探针 Q / K | 458,752 / 65,536 | 0 / 0 |

探针使用绑定参考的 Q/K 码和经清单绑定的输入生成的 cos、sin、sign；
合计 524,288 个 Q/K 元素中，cos 快路径 508,266、回退 16,022
（**3.055954%**）；sin 快路径 518,416、回退 5,872（**1.119995%**）。
这些比例只适用于本输入；统计插桩不参与下述整块计时。诊断调用返回状态 7、
长度 0，调用方输出未提交。

各轮预热和五个测量样本的 prefill、next hidden/K/V 六张量均对登记的独立 CPU
参考逐码零差，成功提交长度分别为 512、513。候选组合的 prefill 分配失败逆序
清理、block 失败原子性、SwiGLU 回归和构建开关测试通过。逐码通过仅覆盖本次
张量和输入，不等同于模型质量签核。

## 完整调用交错测量

设备为 QCS8550 / kalama，transport 1，序列号 SHA-256
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
四个输入的摘要、设备身份、构建身份和输出归档均已核对。无客户端投档，时钟未
锁定，结果为 ADVISORY。每轮一次预热和五次测量；完整调用包含 host staging、
RPC、DSP 输入处理、输出和 KV 提交及 host 输出复制，不含输入读取、会话初始化、
reset 或输出文件写入。映射表初始化不计入调用时间。

先比较同源码构建中的原路径 A 与仅启用映射及行解码的 B：

| 轮次 | p50 | 范围 |
| --- | ---: | ---: |
| A1 | 5421.361 ms | 5399.716–5425.224 ms |
| B1 | 5418.823 ms | 5402.744–5437.150 ms |
| B2 | 5428.004 ms | 5419.758–5442.328 ms |
| A2 | 5416.373 ms | 5409.776–5417.954 ms |
| A / B 合并各 10 样本 | 5416.474 / 5425.816 ms | — |

映射候选的合并 p50 高 9.342 ms；样本范围重叠，未观察到可确认的收益。
该轮的构建身份包含源码摘要，但未归档当时完整源码快照。

随后以映射版本为 A，映射加 cos/sin 双整数路径为 B；另在两者之间各跑一轮
单独 cos 与单独 sin。A/B 为同源码构建：

| 轮次 | p50 | 范围 |
| --- | ---: | ---: |
| A1 | 5431.856 ms | 5414.497–5439.907 ms |
| 仅 cos | 5230.061 ms | 5205.393–5241.477 ms |
| 仅 sin | 5214.994 ms | 5192.116–5220.493 ms |
| B1 | 5000.260 ms | 4992.660–5005.470 ms |
| B2 | 4998.110 ms | 4971.432–5005.748 ms |
| A2 | 5427.744 ms | 5409.809–5439.007 ms |
| A / B 合并各 10 样本 | 5429.800 / 4999.415 ms | — |

双整数候选合并 p50 下降 **430.385 ms（7.9264%）**，不是逐对样本差。
cos、sin 单独结果各仅一轮、没有独立交错对照，不能据此精确归因各自收益。

## 5.409 秒候选重分段

profile 构建的空 KV T512 完整调用 p50 为 **5409.436 ms**。以下 DSP qtimer 段
按段独立计算五样本 p50，互斥段的各自中位数不能相加当作整块中位数；
profile 有测量扰动。

| 区间 | p50 |
| --- | ---: |
| 七投影 | 1418.062 ms |
| RoPE | 1227.830 ms |
| 两次 RMS | 845.861 ms |
| QK | 597.899 ms |
| 输入检查、编码和残差等 | 444.634 ms |
| AV | 377.676 ms |
| SwiGLU | 291.676 ms |
| QKV bias | 94.706 ms |
| scale / mask / reorder | 75.675 ms |
| softmax | 16.707 ms |
| KV 转换与 staging | 2.724 ms |
| 提交 | 13.040 ms |

同候选另一次 profile 在七投影内部嵌套计时：总段 **1407.931 ms**，
`fixed_prefill_hmx_project` 流水线 **129.822 ms**，重定标 **1278.712 ms**。
前者包括打包、权重搬运、HMX API、读回和双平面合并，不是纯 HMX 硬件 active
time；重定标也包括其 staging 等函数开销。嵌套段不是额外互斥段，各自 p50
不可直接相加。此前全尺寸分项探针的权重搬运等结果见
[`t512-full-project-probe-20261216.md`](./t512-full-project-probe-20261216.md)；
不能把不同轮次的中位数当作同样本分解。

双整数候选的另一次 profile：七投影 **1405.772 ms**、两次 RMS
**838.048 ms**、RoPE **831.846 ms**、QK **598.278 ms**、SwiGLU
**290.837 ms**；RMS 与 RoPE 相差 6.202 ms，单轮 profile 不足以确定稳定排序。
其投影流水线和重定标分别为 **129.384 / 1274.147 ms**。两次 profile 并非
交错 A/B；profile 样本的六个最终张量也均逐码通过。

## 归档和限制

以下归档位于 `build/`，SHA-256 已追加登记至 `artifacts/manifest.sha256`：

| 证据 | SHA-256 |
| --- | --- |
| `t512-swiglu-reprofile-20261216-evidence.tar.gz` | `75a6f2ad4d932fa0be7ba650510211fc5774291c86325ed0e512a7dca4f28af9` |
| `t512-rope-map-abba-20261216-evidence.tar.gz` | `087cc6cd91769c788f159515caf20c61949bec3639d8fa8fb76db6628fe1a86f` |
| `t512-rope-map-dump-20261216-evidence.tar.gz` | `1256d19a48d54b9dac78a591c3a9877586fae2a3d8366bab2aa7239b68c69609` |
| `t512-rope-integer-20261216-evidence.tar.gz` | `2de1d33700a6bccb7237564a5816dea511b207b63ca4b20f6dff93e90cd2ae3b` |
| `t512-rope-abba-source-20261216-evidence.tar.gz` | `c0350097a66ff2b29496c2cac7cd4dba934b29d4740a4a34b02c31a297f7bc73` |
| `t512-rope-current-source-20261216.tar.gz` | `3b58bab541fbe24157c7df886282361ffe28525417c0a032c1639c05f90fcf85` |
| `t512-rope-integer-diagnostics-20261216-evidence.tar.gz` | `f4dc6a879c30836094d17470e3b02f80b12b9b6749444952b0f037e900596a9b` |
| `t512-rope-proj-split-20261216-evidence.tar.gz` | `da122f955db3fb1e217b260e751f00231cfd99f52a2732a7fc5c6dc7b90fbcd8` |
| `t512-rope-analysis-20261216-evidence.tar.gz` | `bdc4f806c15780cd6c48d53996c0196e24b57c1b1970712b5e8e37c4549610a4` |

4/8 tile 权重复用尚未接入生产调度，没有生产会话 VTCM 或整块 A/B 结论；已有
独立探针不能替代生产验证。Q3 数值门签核、同输入同投档同边界的官方 QNN 正式
p50 仍未完成；45 ms 仍是工程预算，不是本轮通过结论。
