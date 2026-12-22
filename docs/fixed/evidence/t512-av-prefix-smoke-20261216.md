# Fixed T512 AV 前缀和探索性 smoke

## 范围与身份

场景为空 KV 的 T512 prefill，随后执行位置 512 decode。候选显式启用
`DECODER_BLOCK_FIXED_T512_AV_PREFIX`，在每个 64 行 tile 内按 KV group 和维度计算整数
V 前缀和，供同组七个 query head 使用。它仍在每个 tile 重新扫描此前的 V，尚未实现
跨 tile 增量维护或 K/V panel 复用；默认路径不变。

本次使用当前未提交工作树快照构建，未使用性能投档。设备为 QCS8550 / kalama，
transport 1，设备序列号 SHA-256 为
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
权重、T512 profile、hidden 和 next hidden 均匹配 `artifacts/manifest.sha256`；
构建身份、源码快照、输入哈希、设备记录、原始输出和独立 CPU 参考保存在
`build/t512-av-prefix-smoke-20261216-evidence.tar.gz`，SHA-256 为
`be4a0f59f65f75b78dcd9fb815784c83c34901ff1aff1215a3576982339ee5d6`，以
`source/t512-av-prefix-smoke-20261216-evidence.tar.gz` 登记在清单中。

## 结果

单次 prefill 完整调用为 **25655.905251 ms**，随后 decode 为 **20.524166 ms**，
分别提交到长度 512、513。这是未锁频的单次 smoke，不是 p50 或与 QNN 的性能比较。
计时从 host 调用准备开始，到调用者 hidden 和设备端 KV 长度提交完成；随后用于
校验的 KV 读回和写盘不计入。

| 阶段 | 张量 | 与独立 CPU 参考不同码数 / 总码数 |
| --- | --- | ---: |
| T512 | hidden | 0 / 458752 |
| T512 | K | 0 / 65536 |
| T512 | V | 0 / 65536 |
| 位置 512 | hidden | 0 / 896 |
| 位置 512 | K | 0 / 128 |
| 位置 512 | V | 0 / 128 |

CPU 参考由已登记的试构图、decode 图及输入重新生成，参考身份 SHA-256 为
`6b95c3fc8436db43c8e118d1a9764680d612f2d1ad1d6fcdcb81def57f6a0ff4`。
既有参考因当前清单在历史前缀中插入了条目而未通过身份校验，没有绕过该校验。
主机全尺寸 G3 fixture 另验证了 QK、score、P16 各 1838592 码和 AV 458752 码，
但它使用 fake HMX，不能替代真实 HMX 的逐节点验证。

## Fixed 完整调用交错采样

在同一设备、同一组输入、无客户端投档和同一调用边界下，使用同一源码快照分别构建
不含前缀和的 control 与启用前缀和的 candidate。次序为 control 1 → candidate 1 →
candidate 2 → control 2；每轮先预热一次，再记录五次。归档
`build/t512-av-prefix-abba-20261216.tar.gz` 的 SHA-256 为
`1fe4cd2d26c87383a5ec07c9d06d08dda16554069a671d859c13d258085183c4`，以
`source/t512-av-prefix-abba-20261216.tar.gz` 登记在清单中。
归档包含四轮原始数据、两个构建及身份、源码快照和 CPU 参考。每轮调用命令和设备运行前后环境记录
保留在对应采集目录；设备日历与 host 日期不一致。

| 汇总 | control P50 | candidate P50 |
| --- | ---: | ---: |
| 第 1 对，各 5 样本 | 29306.509833 ms | 25681.722594 ms |
| 第 2 对，各 5 样本 | 29331.805405 ms | 25736.287646 ms |
| 合并，各 10 样本 | 29319.157619 ms | 25697.721892 ms |
| 合并范围 | 29285.774885–29374.809364 ms | 25644.013167–25758.673376 ms |

合并 P50 相差约 **3621.436 ms**，candidate 减少约 **12.35%**。合并 P50 对两轮的
10 个正式样本直接取中位数，不对每轮 P50 再取中位数。24 次调用（包含每轮预热）的
prefill 和 next hidden/K/V 共六个输出均与上述独立 CPU 参考逐码一致，长度分别为 512、
513。没有锁定 HTP 时钟，结果为 ADVISORY；它只验证当前输入上的 fixed 前缀和候选，
不能用作 QNN 对照或其他输入的性能结论。

## 限制

本实验没有实测 QK/AV 的增量 panel、七投影纯 HMX 下限或 QNN 交错基线，
也未提供正式 Q3 p50。Q3 数值门仍待签核；不得以此结果判定 45 ms 或正式验收通过。
