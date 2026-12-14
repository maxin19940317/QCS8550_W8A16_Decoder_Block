# Dynamic T512 的双 INT16 HMX QK

日期 2026-12-14。与四行 HVX QK 在同一 QCS8550、同一登记输入和同一 profile 执行件
内对照。两臂都启用 64 行投影、HVX softmax 和现有 SwiGLU 向量倒数。每臂一次预热、
六次交替采样。未锁频，结果为 ADVISORY。

| 路径 | T512 wall p50 | wall min–max | Attention p50 |
| --- | ---: | ---: | ---: |
| 四行 HVX QK | 165.063 ms | 163.752–167.147 ms | 63.675 ms |
| 双 INT16 HMX QK | **152.225 ms** | 148.953–153.389 ms | **49.502 ms** |

每个 query head 和 key row/head 使用各自的 INT16 尺度。K 每 64 行追加排布一次，
七个 query head 复用对应 KV head 的 K tile。Q/K 各拆成两个字节平面，四次
HMX 部分积恢复为 FP32 score。HMX 可以计算矩形 tile，softmax 和 AV 各自只消费
query 的因果前缀。较短历史沿用标量 softmax，AV 仍为两行复用的 FP32 HVX。
新路径仅接入空 KV 的 T512，每次调用从首块重建临时 K。FP32 KV 沿用原缓存与提交格式。

| QK 内部子段 | p50 |
| --- | ---: |
| K 量化与排布 | 0.844 ms |
| Q 量化与排布 | 4.865 ms |
| VTCM 权重搬入、HMX 与读回 | 1.331 ms |
| 四平面合并与尺度恢复 | 1.898 ms |
| 按样本累加后的 QK p50 | **8.937 ms** |

同轮整次调用节省 **12.838 ms**。Q 量化与排布是当前 QK 内最大项。T512
hidden 相对独立 CPU 参考最坏逐行 relative L2 为 **1.19494e-4**，max_abs 为
**4.79698e-4**，0 行超限。相对 HVX QK 基线最坏分别为 **1.20643e-4**
和 **4.42505e-4**，0 行超限。KV、后续 decode hidden 和 513 行末态 KV 与
HVX 基线逐字节一致。

候选通过 `-DDECODER_BLOCK_T512_QK16_HMX` 显式启用，要求
`-DDECODER_BLOCK_T512_PREFILL_64` 和显式批处理 attention。两臂 profile 使用
`--profile -DDECODER_BLOCK_T512_QK16_AB` 和 runner 的 `--variant t512-qk16-ab`。
AB 的入口链为 6216/8192 B、worker 链为 3904/4096 B。工作区中的 score 和
K 排布缓冲分别为 1,835,008 B 和 131,072 B。

无 profile 候选执行 short、long 和 prefill 各一次预热、五次计时采样。
**T512 wall p50 为 126.393 ms**，范围 121.192–127.012 ms。六次输出各自逐字节
稳定；T512 hidden 通过独立 CPU 参考门，KV 与 CPU 参考逐字节一致。short、long
和后续 decode 与已登记的 HVX QK 候选逐字节一致，后续提交长度为 513。
该构建的入口链为 5672/8192 B、worker 链为 3904/4096 B。默认构建的栈审计和
120 个 Python 测试通过。

两臂原始输出、执行件、源码、CPU 参考和复验脚本登记在
`source/t512-qk16-hmx-profile-20261214.tar.gz`。在仓库根运行归档内的
`replay.py` 并传入归档路径。无 profile 采集登记在
`source/t512-qk16-hmx-device-20261214.tar.gz`，复算需另传入
`t512-swiglu-recip-device-20261214.tar.gz` 作为 HVX QK 基线。

## 按 attention 岛边界复算

使用 `python3 tools/dynamic/analyze_t512_budget.py ARCHIVE` 对上述已登记的 profile
归档核验设备、输入和执行件身份，再逐样本计算各组之和与中位数。QK、softmax、
AV 加 O 输入量化的 p50 为 **51.355 ms**；这是 QK 调用至 O 的 A16 输入就绪的已计段，
**不含** QKV bias/RoPE 与排布前的数据生成，不能作为完整 attention 岛的最终计时。
O 输入量化自身 p50 为 **1.846 ms**。将该段归入 attention 后，七投影及其余前后处理
逐样本合计 p50 为 **85.703 ms**，且包含尚未从 bias/RoPE 中单独拆出的 attention
前处理；新路径必须细分这些边界后才能无重叠地对照 12 ms 和 28 ms 预算。

### 基线边界与共享段

2026-12-14 对同一已登记归档重新核验设备、输入和执行件身份。以下两种分配均按
每次调用先相加再取六次样本的 p50；它们使用相同的独占 qtimer 段，但对未拆分的
共享 QKV 段作两种不同的整体归属。`commit` 和未计 DSP 分段的 Host/RPC 等不属于
表中两组。独立组的 p50 不能相加当作调用 wall。

| 归属方案 | attention 已计段 p50 | 其余投影及前后处理 p50 |
| --- | ---: | ---: |
| 共享 QKV 段全部留在其余组 | 51.355 ms | 85.703 ms |
| 共享 QKV 段全部计入 attention | 72.280 ms | 64.788 ms |

两种方案的 attention 均包含 `qk`、`softmax`、`av`、`o_quant`。共享 QKV 段是
`qkv_prep`、`qkv_linear`、`bias_rope`：它们分别包含共享 RMSNorm/输入量化、
完整 Q/K/V 投影、bias/RoPE 和 KV 有限性检查，不能将这三段全部当成纯 attention
或纯投影。其余组是这些独占段之外的七投影及前后处理段；每项恰好归入一组，
不重复计入嵌套的 HMX 或 worker 计时。

表中的两组只是当前 profile 可复算的已计边界，不是新的精确 attention 岛或 28 ms
预算验收。后续融合候选必须明确共享输入准备和 QKV 投影的计费规则，细分交接处，
按每个样本输出无重叠的阶段组与完整 wall；不能将融合后的嵌套子段再次相加。
同轮对照还须锁定相同的算术、worker 调度、输入和设备身份，profile 用于归因，
无 profile 另测完整 wall。
