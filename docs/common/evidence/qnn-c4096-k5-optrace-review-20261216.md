# QNN C4096 K5 optrace 与 HTP 资源映射

## 范围与身份

分析对象是 P2 A1/A2 两次正式采集中，`c4096_stateful` 的单次 K5 graph profile；这不是 128 步 P2 sequence 的资源汇总，也不代表完整调用 wall time。QNN graph identity SHA-256 为 `2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`，freeze SHA-256 为 `7697e053d3636ff7f9012da5789568cefc1999719743785b61b04e3168f26f12`。A1/A2 的 `identity.txt` 记录 `libQnnHtpV73Skel.so` SHA-256 为 `68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27`，与 2026-12-15 P1 采集使用的 skel 相同；QNN SDK 为 2.34.0.250424；`htp_performance` 为 custom burst votes（DCVS off、core/bus MAX corner），clocks 未锁且未记录。正式输入、运行身份及交错采集条件见[交错复测报告](./qnn-aligned-fixed-p2-rope-mul-cache-interleaved-20261216.md)。

A1/A2 的 `optrace.json` SHA-256 分别为：

- A1：`fcb4a49964e1e2fc768b0d90512f3c62b5fb34ac95129e2ebbcdf16693636d1a`
- A2：`ccc1ac638091060c1a70f872b927cdef30b09b3cc7ae7a2a041ad4beb2e6e9f2`

两份文件均与已登记的[交错复测归档](../../../artifacts/qnn-evidence/qnn-fixed-p2-rope-mul-cache-interleaved-20261216.tar.gz)中的对应成员逐字节匹配；归档 SHA-256 为 `d11729d0dfffafad17efcc4925be08ae560c24a40e71295e2861dfbdc9d5c304`，见[manifest.sha256](../../../artifacts/manifest.sha256)。

## 直接观察：HTP Resources

从 optrace HTML 摘要的 `HTP Resources` 表直接读取各线程的 `Utilization`。每次 capture 只有一个 HMX 行和四个 HVX 线程行：

| Capture | HMX TID 256 | HVX TID 512 | HVX TID 513 | HVX TID 514 | HVX TID 515 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 21.0377% | 76.4397% | 56.4826% | 58.5744% | 79.0982% |
| A2 | 26.6906% | 60.4973% | 66.5460% | 73.7846% | 64.9802% |

两次单图 capture 中，每个 HVX 线程的 viewer 利用率均高于 HMX 行。这是当前 K5 profile 窗口内的 HTP 资源观察，不是 SysMon 利用率、完整 P2 资源占比或跨重复稳定估计；不将四个 HVX 数字相加，也不据此计算整图吞吐。

## 直接观察：节点与子操作

`profile.csv` 的 graph-node cycles 与 `optrace.json` 的 HTP 子操作按 OpId 关联。下表的 cycles 是 profile 对应节点的记录值；各节点、子操作 cycles 和 HTP Resources 利用率是不同视角，不能相加或互相换算。

| Graph node | Node cycles A1 / A2 | HMX instances | HVX instances | DMA instances | Sync instances | 直接观察 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v_expand_converted_UFIXED_POINT_8` | 7,586,002 / 9,758,979 | 0 | 263 | 4 | 124 | 有 HVX `SlicePad_shape_inplace`、`Concat`、`linearclip`；样例 `linearclip` 输出为 QUInt8，shape `[1,8,160,64]`。 |
| `qk` | 4,584,230 / 4,816,178 | 238 | 2,038 | 56 | 546 | HMX 子操作为 `q::ConvLayer_s1.opt`；样例输出为 QUInt16、shape `[1,1,1,1]`。同一 node 还包含大量 HVX 子操作。 |
| `masked_qk` | 2,624,508 / 2,690,091 | 0 | 23 | 4 | 9 | 可见 HVX 子操作；未见 HMX instance。 |
| `v_expand` | 2,142,232 / 1,354,296 | 0 | 6 | 0 | 4 | 可见 HVX 子操作；未见 HMX instance。 |
| `av` | 1,628,369 / 1,743,996 | 14 | 126 | 33 | 44 | 同时有 HMX 与 HVX 子操作；HMX `q::ConvLayer_s1.opt` 样例输出为 QUInt16、shape `[1,1,1,64]`。 |
| `k_expand` | 660,555 / 774,591 | 0 | 25 | 22 | 22 | 有 HVX、DMA 和同步子操作。 |
| `k_expand_converted_UFIXED_POINT_8` | 317,948 / 343,794 | 0 | 35 | 6 | 30 | 有 HVX `linearclip` 等子操作。 |

`optrace.json` 的 `ph=X` 事件共 8,746 个，其中每条 op-instance 在 `pid=0` 与对应 node 进程各有一份；本文按 `pid != 0` 侧计数，得到 4,371 个 HTP op-instance events，与 optrace HTML 摘要 `HTP Op Instances` 表的行数一致。该口径下 304 个带 `uses_hmx`、2,697 个带 `uses_hvx`、288 个带 `uses_dma`、826 个带 `sync`，另有 256 个没有这些 resource flags（243 个 `flags` 为空列表，13 个无 `flags` 键）。资源 flag 是子操作事件标记，不是 cycles 或工作量份额。按 profile OpId 映射后，4,327 个事件归入 46 个 graph-node labels；`profile.csv` 共有 54 个具名 graph-node labels，其中 8 个零事件（`attn_out`、`av_t`、`gate_sigmoid`、`k_new_t`、`q_heads_reshape`、`q_rope_swap`、`v`、`v_heads_reshape`）。另有 44 个事件无法关联到具名 graph-node label（28 个属于 `Input`/`Output` 伪标签，2 个属于无名的 `OpId_20` 行，14 个 `OpId_0` 在 `profile.csv` 无对应行），不将它们猜配到邻近节点。

除 attention 外，HMX `q::ConvLayer_s1.opt` 还出现在主要 projection nodes：`q_matmul` 4 个、`k_matmul` 1 个、`v_matmul` 1 个、`o` 4 个、`gate` 19 个、`up` 19 个、`down` 4 个 HMX instances。该计数描述 HTP op instances，不代表独立矩阵数、HMX tile 大小或 cycles 分配。

## 结论边界与下一项实验

- **观察**：K5 的 `qk` 与 `av` 都包含 HMX 和 HVX 子操作；V/K expansion-conversion 节点包含 HVX、DMA 或同步子操作。两个 capture 中 HTP Resources viewer 的四个 HVX 线程行均高于 HMX 行。
- **观察**：`v_expand_converted_UFIXED_POINT_8` 是 A1/A2 中单个 graph-node profile cycles 最大的节点，`qk` 次之。两份 `Accelerator execute cycles` 分别为 21,032,727 和 23,070,208，单次 profile 的 cycles 差异明显，不能当作稳定性能结论。
- **未知**：这些标记不能恢复每个 graph node 内部 HMX/HVX 的精确工作量或调度因果；`qk` 的 238 个 HMX instances 与 2,038 个 HVX instances 不表示哪一方主导其执行时间。HTP viewer 的两次利用率也不能替代 P2 全序列的资源统计。
- **下一候选**：先评估 fixed `score` 的 HVX QK 与 QNN `qk` 中 `q::ConvLayer_s1.opt` HMX 子操作是否存在可保持当前 fixed 数值契约的窄对应，再决定是否建立显式 HMX-QK 实验开关。先过码级/边界数值门，再做相同 P2 输入的交错完整调用；不复制未知调度，也不因 QNN 使用 HMX 就预设候选更快。fixed 当前 QK/attention profile 的测量边界见[fixed P2 profile 报告](./qnn-aligned-fixed-p2-rope-op-profile-20261216.md)。

因此，本报告把 QNN 长 KV 的 HMX/HVX 参与情况从“只看资源事件总数”推进到 K5 graph-node 级证据，但不声称已完整复原 QNN kernel 或完成 fixed/QNN 性能对齐。

## 复算与口径修正（2026-12-16）

本文数字已对照归档 `artifacts/qnn-evidence/qnn-fixed-p2-rope-mul-cache-interleaved-20261216.tar.gz`（SHA-256 `d11729d0dfffafad17efcc4925be08ae560c24a40e71295e2861dfbdc9d5c304`）复算。复算一致的部分：optrace.json A1/A2 的 SHA-256、HTP Resources 表的 9 个 Utilization 值、7 个 graph node 的 profile cycles 与 resource flag 分项、7 个 projection 的 HMX instance 数、两份 `Accelerator execute cycles`。

本次修正两处口径表述：

- 原文未注明 4,371 的去重方法。实际 `ph=X` 事件为 8,746 个，`pid=0` 侧是 node 进程事件的副本；4,371 取 `pid != 0` 侧，与 optrace HTML 摘要 `HTP Op Instances` 表行数一致。
- 原文把 4,327 个事件写成归入 54 个 graph-node labels。54 是 `profile.csv` 的具名 graph-node label 总数；事件实际命中 46 个，另有 8 个零事件标签。

复算方法：从归档解压 `formal-rope-cache-A{1,2}-20261216/k5/c4096_stateful/attempt1/` 下的 `optrace.json` 与 `profile.csv`；按 `pid != 0` 过滤 `ph=X` 事件；用 `args.opid` 的低 32 位匹配 `profile.csv` 的 `OpId_N`；`Input`/`Output` 视为伪标签，不计入 graph-node label。
