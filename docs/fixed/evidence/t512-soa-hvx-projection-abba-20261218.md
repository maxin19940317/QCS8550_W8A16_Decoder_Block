# Fixed T512 SoA HVX 投影重定标 ABBA

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512
decode。假设：在 INT32 blocks 路径按通道预排 SoA 参数，并以 HVX 批量完成
精确重定标，可减少标量后处理成本；新增代价是会话初始化与 253,440 B 参数存储。
候选仍保留 INT32 partial 和 U16 staging，并非已完成的 tile 直出或分层 runtime。

**状态：性能候选，未晋级默认。** 预设门槛为逐字节正确，且无 profile 完整
prefill pooled p50 至少降低 5%；本轮达到该门槛，但设备未锁频、未测其他场景、
长期运行和正式全场景验收。对照启用已有 `PROJ_BLOCKS32`，候选只额外启用已有
`PROJ_HVX`；默认实现未改变。

## 正确性与资源

- HMX 支持的最大 K=4864，INT32 block 的保守绝对值上界为
  159,381,120，小于 INT32 上限。SoA 快路径只接受
  `-2^22 < blocks < 2^22`、`0 < multiplier ≤ 2^40` 且乘积绝对值小于
  `2^62`；不满足条件或误差护栏的 32 lane 组回退原标量实现。
- 真机边界测试 2,048 轮、每轮 128 位置通过，包括极值、回退和失败不提交。
  集成后真实 HMX 七投影探针每轮核对 6,488,064 码，预热加五次测量中两臂
  各 38,928,384 码一致。排除 HMX、准备和比较的单线程局部重定标 p50：
  标量 806.833 ms，SoA HVX 283.354 ms，降低 64.881%；不代表整块收益。
- ABBA 四轮与单独 profile 共 30 次 prefill/next、180 张最终 hidden/K/V
  与 manifest 绑定的独立 CPU 参考逐字节一致；transport/status=0、
  backend=2、workers=4，提交长度 512/513。未覆盖逐节点级联比较、因果扰动、
  设备端故障注入或模型质量。
- 候选无 profile 主链/worker 栈为 5,688/1,976 B，profile 为 5,896/1,976 B，
  均低于 8,192/4,096 B。生命周期、失败清理、kernel 和 build contract 测试通过；
  dynamic 默认构建的 114 个函数规范化反汇编一致。

## 无 profile 完整调用

QCS8550 / kalama，显式 transport 1；无客户端投档且未锁频。A1 → B1 → B2 → A2，
每轮 rep0 预热、rep1–5 计时。每次以 host 的 `(end_ns-start_ns)/1e6` 计完整
prefill wall，再按每臂合并 10 次求 p50；结果为 ADVISORY。

| 轮次 | 测量样本 ms | p50 ms |
| --- | --- | ---: |
| A1 | 1642.160, 1690.071, 1620.131, 1607.825, 1663.081 | 1642.160 |
| B1 | 1430.832, 1424.235, 1427.656, 1421.999, 1433.038 | 1427.656 |
| B2 | 1429.265, 1427.573, 1422.706, 1423.449, 1432.698 | 1427.573 |
| A2 | 1635.565, 1619.654, 1647.130, 1678.923, 1648.848 | 1647.130 |
| 每臂合并 10 次 | A 范围 1607.825–1690.071；B 范围 1421.999–1433.038 | A 1644.645 / B 1427.614 |

候选减少 217.031 ms（13.196%）；各轮方向一致。此结果只比较同快照的
blocks32 标量与组合候选，不能外推其他 workload 或设备，也不是 45 ms 目标的证明。

## 独立候选 profile

另一次候选 profile 的 rep0 预热、rep1–5 测量，host 完整调用
p50/min/max 为 1428.039/1426.640/1434.874 ms。下表为各字段独立 p50，
QTimer ticks 除以 19,200 得 ms；字段有嵌套，且各列中位数不能相加。
历史 profile 字段名 `QKV_BIAS_WORK` 在此表示七投影 HMX 相关路径，
`ROPE_WORK` 表示投影重定标，不是字段字面名称对应的算子。

| 字段 | p50 ms |
| --- | ---: |
| PREP（RMS） | 262.819 |
| PROJECT | 131.425 |
| BIAS_ROPE | 288.012 |
| MIDDLE（输入和残差等） | 193.817 |
| SWIGLU | 93.474 |
| QKV_BIAS_WORK（投影 HMX 相关路径） | 63.252 |
| ROPE_WORK（投影重定标） | 67.553 |
| QK_WORK / AV_WORK | 140.756 / 106.796 |
| INPUT_CHECK / INPUT_ENCODE | 3.096 / 62.397 |
| RESIDUAL1_WORK / RESIDUAL2_WORK | 62.127 / 66.436 |

按样本先算 `QKV_BIAS_WORK / (QKV_BIAS_WORK + ROPE_WORK)` 再取中位数为
48.565%；它不是 HMX active 百分比。与此前独立 profile 的 293.505 ms
重定标仅作瓶颈迁移参考，不能作为同窗 A/B。

## 上限、身份和复验

本次未同步采 Q6/HMX 有效频率、PMU active time 或 AXI 带宽；同形状可持续
compute/带宽上限、硬件利用率及 45 ms 的端到端下界均未知，不能从上述 profile
推断。下一轮优先对 RoPE 与 RMS 拆分和验证精确整数/向量方案，先真实形状逐码
和局部计时，再无 profile 整块交错；不以 DMA 调度或 HMX 微内核为主线。

设备 fingerprint `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，
serial SHA-256 `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
control/candidate/profile 的 build identity SHA-256 分别为
`b543f90820d89f98a03e3d726ca73b1bd79ca2873334dddf246d733aab9e4bcc`、
`82465fe184b32adab6b822fcf119cc73b42d92cef14d193884a1adadf30c75dc`、
`a6e87956d161df80e0f0a44124c7e3df147bb57ccf77a5bfba58c1dfcfef46f7`。
两臂构建前后源码、依赖和执行件哈希一致，除目标开关和构建产物外共享身份相同；
输入身份、设备环境及全部原始输出见归档。

ABBA 归档 `source/t512-soa-hvx-abba-20261218.tar.gz` SHA-256
`a6e3af2e5d0b69205a0a94dc8c09da1d84dc32305e7e17ff2cb69a7bc7dd1571`，
已登记 manifest；包含源码快照、构建、探针、参考与四轮原始数据。可用已有 replay
更换目标开关后复验：

```bash
PYTHONPATH=tools/fixed:tools/common python3 -c 'from pathlib import Path; import replay_t512_proj_blocks as r; r.FLAG="-DDECODER_BLOCK_FIXED_T512_PROJ_HVX"; print(r.replay(Path("artifacts/source/t512-soa-hvx-abba-20261218.tar.gz"), Path("artifacts/manifest.sha256")))'
```

独立 profile 原始 `profile.tsv` SHA-256
`fd0a72fac68e331fda43cca10962d9d2a344bc9382f1ea3a2c2b736b20ee606d`。
仓库外 profile 归档及 SHA-256 见 [性能记录](../../performance-baseline.md)。
