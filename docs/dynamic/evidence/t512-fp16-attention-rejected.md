# Dynamic T512 的 HMX FP16 attention 淘汰记录

2026-12-11，在已登记 QCS8550、同一输入和 TURBO 投档上，按阶段 4 先运行独立 HMX FP16
探针，再把通过探针下界的方案接入显式第五臂。候选仅替换空 KV T512 的 QK/AV，softmax
仍使用 FP32 标量 `expf`，已提交的 FP32 KV 格式和其他投影、量化及残差路径不变。

## 独立探针

探针使用实际 head 维度 64，因此每个 QK 输出需要两个 inner tile；AV 分别覆盖单 panel 和
16 panel 累加，并核算 896 个输出组和 7616 个 matmul tile。HMX API 是异步接口，计时通过
VTCM 累加器读回强制完成，未使用仅测发射时间的零完成值。

| 用例 | 输入 FP16 化 relative L2 | FP16 累加 relative L2 | 完成同步 |
| --- | ---: | ---: | ---: |
| QK random | 3.00070e-4 | 2.01081e-4 | 0.156 us |
| QK cancel | 9.21060e-2 | 2.31240e-4 | 0.156 us |
| AV random，1 panel | 2.69226e-4 | 2.05363e-4 | 0.104 us |
| AV peaked，1 panel | 2.49572e-4 | 2.22387e-4 | 0.156 us |
| AV random，16 panel | 3.50460e-4 | 1.92594e-4 | 0.313 us |
| AV peaked，16 panel | 2.44148e-4 | 2.14154e-4 | 0.313 us |

按最慢同步值和实际 tile 数复算，QK/AV 的纯 HMX 完成下界为 **827.456 us**，未出现
非有限值，因此只说明计算单元值得进入完整 block A/B。它不包含 FP32/FP16 pack、矩阵布局、
mask、softmax、读回和输出转换，不能作为完整 attention wall。

## 完整 block A/B

先用 HVX 做 FP32 到 FP16 pack 时，hidden 出现约 0.389 的最坏逐行 relative L2；改用
HexKL 官方读回后不变，定位为输入半精度 lane 排布假设错误。最终 A/B 改用标量 C
`_Float16` 转换，排除该结构性错误后再作准入判断。五臂执行件每臂包含 rep0 和十个后续样本；
下表只列四行 HVX 基线与最终 HMX FP16 臂。

| Attention 路径 | 全部 11 次 wall p50 | 排除 rep0 wall p50 | 排除 rep0 min-max | QK 归因 p50 |
| --- | ---: | ---: | ---: | ---: |
| 四行 QK、两行 AV 的 HVX 基线 | 197.725 ms | 197.740 ms | 196.221-198.896 ms | 66.408 ms |
| HMX FP16 QK/AV、标量 pack | 824.876 ms | 824.918 ms | 822.510-827.065 ms | 692.847 ms |

候选函数的 QK、softmax 和 AV 主链在该实验接入中整体记到 QK 段，因此 692.847 ms 是候选
attention 主体归因，不是纯矩阵乘时间。独立探针和完整 A/B 的差额来自标量 FP16 pack、
panel 重排、逐 panel HMX 调用与读回等端到端成本。候选比同轮基线慢 **627.179 ms**，不满足
性能门。

以四行 HVX 臂为参考，HMX FP16 臂的 T512 hidden 最坏逐行 relative L2 为
**6.14680e-4**，最坏 max_abs 为 **0.00242949**，512 行中 **399 行**超过
`relative L2 <= 2e-4` 或 `max_abs <= 1e-3`。当前调用 KV、后续 decode hidden 和
513 行末态 KV 均逐字节一致，说明失败集中在当前 hidden 的 FP16 attention 误差，而不是
KV 提交或状态交接。入口链栈为 5832/8192 B，worker 链为 3776/4096 B。

因此 FP16 attention 候选同时未通过 hidden 数值门和完整调用性能门，已从生产源码、枚举、
profile 臂和 runner 契约中撤回；默认及四臂 A/B 继续使用已验证的 FP32 HVX attention。
独立探针、分析器和失败证据保留，用于阻止相同方案无证据重新接入。

原始探针、五臂真机输出、执行件、构建身份、候选源码快照、哈希清单和复算脚本登记为
`source/t512-fp16-attention-rejected-20261211.tar.gz`。归档根目录运行 `python3 replay.py`
可重算上述 wall、逐行 hidden 误差、KV/decode 字节门和 827.456 us 探针下界。
