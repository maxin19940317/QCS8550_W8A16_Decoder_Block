# Fixed T512 review 建议逐项核对

## 范围和状态

对象是空 KV 的 `qnn_aligned_fixed_a16_v1` T512 prefill，及位置 512 接续 decode。
这里区分“已验证的特定实现”和“同一方向的其他方案”：前者不自动证明后者。
下表不是所有建议均已完成真机实验的声明。QNN 的 optrace 事件与 fixed 的 Micro API
调用、软件搬运计数处于不同抽象层，不能直接比较成倍数或归因。

| Review 建议 | 已核对结果和状态 | 尚缺验证 |
| --- | --- | --- |
| Micro GEMM 调用粒度 | 按 T512 循环静态复算 241,024 次，含 QK/AV；不是设备指令数或实测开销。QNN 216 条 HMX 标记事件不是对应的底层调用数。已检查本轮 control 的链接反汇编，见下文。 | 每次调用固定耗时及底层等待位置。 |
| 拆分 HMX 与读回 | [七投影探针](t512-full-project-probe-20261216.md)和 [AV 同步读回](t512-av-sync-readback-20261218.md)已分段；AV 读回后结果经逐码检查可用。API wall 不是 HMX active time。 | 相同当前组合的 HMX active time、频率及同步语义。 |
| A/B/C/D 隔离纯计算到完整调度 | 本轮已在同一真实七投影快照下分段；FFN A/B/C/D p50 为 8.678 / 12.716 / 1058.643 / 1151.186 ms，结论指向 requant epilogue。见 [A/B/C/D 报告](t512-review-hmx-abcd-20261217.md)。 | HMX active time 和有效频率；DMA/HMX/HVX 真异步流水。 |
| 双平面读回与 HMX readout 配置 | 逻辑读回量和调用数可按源码复算；本轮反汇编显示 readback 包含 HMX 读出和格式重排。QNN 内部是否采用双平面未知。 | 配置字段与完成同步语义；不能假定可将两路精确合并为一次读回。 |
| AV 概率零点为 0 | **本轮性能候选**，详见下节。 | 极端输入的真实 HMX 专项、正式 QNN 数值及状态验收、其他场景。 |
| AV 窄累加范围 | 当前 softmax 对非负权重逐项向下取整，故行码和不大于 65,536；softmax 饱和不会增加行和。对合法 U8 V、offset 在 `[-255,0]`，中心化数学和的绝对值不超过 `65,536×255=16,711,680`。 | 通用 AV 接口还接受非 softmax 输入和其他 encoding；本轮未改变其 INT32 检查或 INT64 回退，也未证明全部中间表达式的窄化。 |
| DIRECT 投影、去除 INT64 暂存 | [旧 DIRECT ABBA](t512-proj-direct-requant-abba-20261217.md)逐码通过，但该实现探针 p50 回退 29.714%，已拒绝。新独立 `PROJ_BLOCKS32` 不混入 HMX 产码，已通过全尺寸逐码与整块 ABBA，见 [blocks32 报告](t512-proj-blocks32-20261218.md)。 | 基于 INT32 blocks 的新窄乘法/HVX batch epilogue。 |
| 投影宽乘 HVX | [既有整块 ABBA](t512-projection-hvx-20261216.md)回退 8.1095%；仅否决当时的实现。 | 新布局、边界及真实形状探针。 |
| FFN 跨 tile 权重复用 | [group 4/8 交错实验](t512-ffn-reuse-20261216.md)已测；当前实验组合启用 group 4。它不等于 QKV/O 也跨 tile 复用。 | 当前组合的更大批次、缓存与内存代价，及整块对照。 |
| QKV、Gate/Up 共用激活打包 | 依赖关系支持作为候选；权重复用并不证明激活已共用。 | 打包身份、布局和生命周期检查，逐码与真实形状 A/B。 |
| 去掉推理期 malloc/free | attention 的 QK/AV 包装器存在 staging 和临时分配。 | 专属工作区的生命周期、并发、资源释放、失败不提交和性能 A/B；不得仅因外层有 staging 就删掉内层提交保护。 |
| QK 与 score LUT 融合 | [score LUT](t512-score-lut-20261216.md)已验证为独立阶段；当前候选仍单独物化 QK 和 score。 | 合成 LUT、可见区/掩码及 dump 语义、逐码和整块 A/B。 |
| SwiGLU 向量与并行 | [整数和四路行并行](t512-swiglu-integer-20261216.md)已有整块候选；不能称其标量码域计算已全部向量化。 | 真机并行中间码及新向量 epilogue。 |
| RMS、RoPE、残差、KV narrow | 存在可研究的整数/向量化空间；[RoPE 整数候选](t512-rope-integer-20261216.md)和 [输入相关实验](t512-input-abba-20261217.md)只证明报告中的特定路径。 | 分别重新 profile、保持舍入顺序并做边界及整块 A/B；不得将 decode 实现的结论套到 T512。 |
| Softmax 直接查表 | [宽表 A/B](t512-softmax-direct-lookup-20261219.md)未证明完整调用收益，未晋级。 | 新算法需重新提出独立假设；不重复相同候选。 |
| 按算子规划 VTCM | 最大宽度固定布局是源码事实；VTCM 申请与 QNN counter 统计口径不同。 | 真实容量、对齐、资源争用、生命周期及整块收益。 |
| DMA/HMX/HVX 双缓冲和异步调度 | 同一 QNN trace 中 HMX 标记事件与 HVX 标记事件的时间线确有重叠；不证明单元 active time 或内部依赖。本轮 FFN Micro API + readback API 只占约 1.10% 的 D 段，异步流水优先级低于 requant。 | 确认可用 API 的同步、资源所有权及重叠能力；在 epilogue 候选后按 tile 单因素验证。 |
| 分算子 profile 统一命名 | 现有 T512 profile 复用了部分槽位，[阶段观测](t512-memory-stage-capture-20261217.md)增加 QK/score/softmax/AV 时间戳和选定逻辑字节。 | 非侵入的七投影统一采集及插桩成本；不得将重复或嵌套区间相加。 |

## AV 零点专用路径：本轮结果

状态：**性能候选，未晋级**。显式开关
`DECODER_BLOCK_FIXED_T512_AV_ZP0` 依赖 T512、AV prefix 和 AV block LUT。
仅当概率 encoding 的 `offset == 0` 时省去 V 前缀分配、构建和逐 lane 列和；
非零 offset 保持原路径。因为 `(weight_sum × 0 + 127) >> 8 == 0`，这是精确消项。
本轮未移除行范围检查，也未采用宽域 LUT。

主机测试覆盖 offset 0、-123，包含码和大于 65,536 的非 softmax 输入，并对独立
标量表达式比较；全尺寸 fake-HMX attention 检查通过。真实 HMX G3 使用已登记
deterministic fixture，概率 offset 为 0；两种 worker 配置各一次预热和五次测量，
每次 QK、score、P16 各 1,838,592 码、AV 458,752 码均零差。G3 使用 turbo
请求、非 AV-panel 入口；其时间不能与整块直接比较。

无 profile 整块采用同源码、同设备、同输入及相同调用边界，除候选开关外 flags
相同。A1 → B1 → B2 → A2，每轮 rep0 预热、rep1–5 测量；单位 ms：

| 轮次 | p50 | 范围 |
| --- | ---: | ---: |
| A1 | 1838.155 | 1823.099–1847.314 |
| B1 | 1787.554 | 1773.398–1805.050 |
| B2 | 1785.643 | 1774.962–1801.631 |
| A2 | 1819.057 | 1806.826–1827.400 |
| A 合并 10 次 | 1824.201 | 1806.826–1847.314 |
| B 合并 10 次 | 1786.598 | 1773.398–1805.050 |

合并中位数减少 **37.603 ms / 2.061%**，不是逐对样本差。四轮全部 24 组
prefill/next 的 144 张 hidden/K/V 与绑定的独立 CPU 参考逐字节一致，状态成功、
长度为 512/513；不等于 QNN 逐节点数值签核。设备 QCS8550 / kalama、transport 1，
无客户端投档、未锁频，结论为 ADVISORY。两臂主链/worker 栈分别为
5,672/1,936 B；dynamic 默认 114 个函数规范化反汇编一致。
尚无同窗 HMX active time、有效频率或可持续带宽，因此硬件利用率及 roofline 下界未知。

两臂 build identity SHA-256：
control `4575b4b06ad13340e17b9be3b513139c80e9d3c0cc4363c0e0330dc38d7d10cd`；
candidate `a47f2d3b6ce671c6ce7391b10f8610618e81e93674fb1036525c135590e61308`。
G3 归档 SHA-256 `ff1149e637c32fa64d0f73e02b1e087f19c64e90aaee1bb97923003f6bc723d6`；
整块归档 SHA-256 `0d683d8283701155ae7e4216428aa882b70ce9f696daa9f3701a03035a8ff1b0`，
均登记在 manifest，包含执行件、来源、设备和输入身份及原始输出。
归档处于 Git 忽略路径，登记不代表自动进入版本控制。

复验：

```bash
PYTHONPATH=tools/fixed:tools/common python3 tools/fixed/replay_t512_av_zp0.py \
  artifacts/source/t512-review-av-zp0-abba-20261217.tar.gz \
  artifacts/source/t512-review-av-zp0-g3-20261217.tar.gz \
  artifacts/source/t512-swiglu-parallel-abba-20261217-evidence.tar.gz
```

相关构建契约、fake-adb、反汇编及比较器 68 项测试通过；prefill 失败与重试测试通过。
完整 service 脚本的已有非 profile 部分通过，但 profile 分支在 GCC
`-Werror=enum-compare` 处失败；真实 Hexagon 候选构建通过。该既有告警未在本轮修改。
未完成表中其余候选的独立实验，不据本轮推断 45 ms 目标或模型质量。

## 本轮 HexKL 链接反汇编

在上述 control skel 中，投影 K-loop 的 call site 确实调用
`hexkl_micro_hmx_mm_u8i8`；该函数成功路径包含地址对齐检查和 HMX 的
`activation.ub = mxmem(...)`、`weight.b = mxmem(...)` 指令。累加器 clear
函数包含 `mxclracc`。`hexkl_micro_hmx_acc_read_int32` 成功路径包含四次
`mxmem(...)=acc` 读出，并调用 `hexkl_micro_shuffle_4xa8_to_a32`。
这些是链接执行件的静态指令观察，不是逐次耗时、实际等待位置或官方 QNN 实现；
也不能将其换算为物理 VTCM/DRAM 流量。

control 的 `build-identity.txt` 绑定反汇编 SHA-256。原文件及身份归档于
`source/t512-review-hmx-disassembly-20261217.tar.gz`，manifest SHA-256
`a21e4a0925ef6ac4dbb5f61d1c6ba18853a4e73f721197da414e8ab7272b870e`。
