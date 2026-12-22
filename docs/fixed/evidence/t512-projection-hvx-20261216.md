# Fixed T512 投影缓存与 HVX 重定标实验

## 范围和方案

空 KV、T512 prefill，接续 position 512 decode。对照使用 AV 前缀、投影整数
重定标、score LUT、QK、SwiGLU 和 RoPE 整数候选。实验开关
`DECODER_BLOCK_FIXED_T512_PROJ_CACHED` 将七投影的通道乘子和零点修正移到
会话初始化，并复用 64×4864 U16 暂存区；初始化不计入调用时间。
`DECODER_BLOCK_FIXED_T512_PROJ_HVX` 依赖该开关，以 HVX 宽乘法批处理，
保留原有双层舍入、误差护栏及浮点回退。默认路径不变。

详细 profile 开关 `DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE` 仅用于
profile 构建，复用 `QKV_BIAS_WORK`、`ROPE_SIN_MUL_WORK`、`ROPE_ADD_WORK`
分别记录逐通道准备、逐元素计算、暂存复制；原 HMX 子段计时在该开关下停用。
`ROPE_WORK` 记录重定标总段。各段 p50 独立计算，不可相加作为整块 p50。

## 正确性

真实 HMX 七投影探针逐次核对 6,488,064 个整数和及重定标码，对绑定的独立 CPU
参考均零差；一次预热和五次测量全部通过。每次快路径 6,488,042 码、回退
22 码（**0.000339%**），仅代表本次输入。真机 HVX 边界测试的 514,000 码
覆盖正负、舍入边界、饱和、257 通道尾部及极端编码，快路径 380,397、回退
133,603，均与标量表达式逐码一致；同时检查暂存区无效及末元素失败时输出不变。
主机测试还覆盖分配失败及逆序清理；未做真机整块故障注入。

最初的 HVX 探针在第一个 Q 码失败：实际 0、期望 32040。诊断表明宽乘法
向量对分别存放乘积低字和高字，并非交错 64 位值；修正重组后重新构建并完成
上述检查。初次失败及诊断均保留在归档中。

以下六轮每轮一次预热及五次测量，prefill 和接续的 hidden/K/V 六张量逐次对
登记的独立 CPU 参考逐码比较，均零差；返回状态成功，KV 长度分别为 512、
513。数值结论仅覆盖这些输入和张量，不等同于模型质量签核。

## 完整调用交错测量

设备为 QCS8550 / kalama，transport 1，序列号 SHA-256
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
输入、设备和构建身份均核验；无客户端投档，未锁频，结果为 ADVISORY。
完整调用包含 host staging、RPC、DSP 输入处理、输出和 KV 提交及 host 输出复制，
不含输入读取、会话初始化、reset 和输出文件写入。

同源码构建以 A/B/B/A 交错，A 为原整数路径，B 为缓存加 HVX：

| 轮次 | p50 | 范围 |
| --- | ---: | ---: |
| A1 | 4943.869 ms | 4939.876–4945.017 ms |
| B1 | 5345.268 ms | 5325.917–5347.700 ms |
| B2 | 5334.722 ms | 5317.769–5346.086 ms |
| A2 | 4925.350 ms | 4919.430–4935.087 ms |
| A / B 合并各 10 样本 | 4937.481 / 5337.888 ms | — |
| 仅缓存，单轮 | 4867.789 ms | 4838.949–4876.156 ms |

B 合并 p50 **高 400.406 ms（8.1095%）**，不应推广为默认。仅缓存没有独立
交错 A/B，不能据此确定缓存收益；这也不是逐对样本差。HVX 路径目前仍包含
逐 lane 的整理、宽乘积重组和护栏处理；本轮未将这些操作分别计时，因此不能
断言其中哪一项是退化主因。

## 重定标分段

| profile 构建 | 通道准备 | 逐元素计算 | 暂存复制 | 重定标总段 | 完整调用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原整数候选 | 72.715 ms | 1121.152 ms | 48.450 ms | 1243.703 ms | 4961.193 ms |
| 缓存加 HVX | 0.000 ms | 1555.473 ms | 53.619 ms | 1609.762 ms | 5281.518 ms |

缓存候选的通道准备在会话初始化，不是零成本；上表是不同构建、不同轮次的
profile，存在计时扰动，不能当作交错差值。缓存加 HVX 的七投影总段为
1740.407 ms。另一个带统计插桩的七投影探针中，重定标 p50 为 1662.880 ms；
其计时边界及插桩不同，不可与整块 profile 直接相减。

## 归档及限制

归档位于 `build/`，SHA-256 已追加登记至 `artifacts/manifest.sha256`：

| 证据 | SHA-256 |
| --- | --- |
| `t512-projection-detail-baseline-20261216-evidence.tar.gz` | `a5086bc9191fb1779cc1e5abe983349a9f9ad745716a1a5ee51efa8a0492ffaa` |
| `t512-projection-hvx-initial-failure-20261216-evidence.tar.gz` | `8c68737a95e8bf755c6c5a88701c0274b813e1d6fca59757fb83092a86958966` |
| `t512-projection-hvx-probe-v2-20261216-evidence.tar.gz` | `4ae1a12d2154de7f8552f2c96aba3ece4e742eb12c90b0b96a2f70a311a9cb31` |
| `t512-projection-hvx-source-v2-20261216.tar.gz` | `030a8cd52e9656a729d9f456f8c07bbea17f0daa5475c1ffe153cdb5c7e4977a` |
| `t512-projection-hvx-test-source-v2-20261216.tar.gz` | `6f7bc914ff632f5a056a0ea4943c79c1e9683c4f191b3bbd6baa228ba1de4eae` |
| `t512-projection-v2-runs-20261216-evidence.tar.gz` | `5bf2b670010bf7a1add4353a12c03d0cfbbe1f8f8da15074a490d5d90b5e68d6` |
| `t512-projection-v2-analysis-20261216-evidence.tar.gz` | `6fbb2a076ecf813aa04c3bf05ed8a49851776c0f9c7a50bbaef016bc6842fba9` |

4/8 tile 权重复用尚未接入生产调度：当前每个 64 行 tile 串行执行整条依赖链，
跨 tile 复用需要重排阶段并重新验证 KV 可见性和失败原子性；局部探针不能替代
生产会话 VTCM 或整块 A/B。Q3 数值门签核和同输入、同投档、同边界的官方 QNN
正式 p50 仍未完成；45 ms 仍是工程预算。
