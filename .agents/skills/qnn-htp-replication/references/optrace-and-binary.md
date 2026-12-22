# optrace 与 HTP skel 分析

## 从 graph node 走到执行证据

按以下顺序整理，不要从某个 HMX/HVX 标签直接跳到性能结论：

1. 从 QNN graph/optrace 确认 node 名、输入/输出 shape、dtype/quantization、KV 场景和子事件。
2. 从 HTP Op Instances 对应 graph node 到 HTP kernel 类型、输出分块、dtype/shape 和 resource flags。
3. 分开统计事件行数、kernel/sub-operation cycles、Accelerator execute cycles 和 HTP Resources viewer 数据。它们是不同度量。
4. 按 op 类型聚合时保留重复次数、分块和 resource flags；不要把实例数当作 cycle 数或硬件 tile 大小。
5. 跨重复 profile 核对输入/context/runtime identity 和采集参数；报告 median、range 和 warm-up 规则，不挑单个最好样本。
6. 再将结果与仓库实现的代码阶段、DSP profile 和完整调用 wall 关联，显式标出不等价边界。

建议记录表：

| Graph node | HTP op/kernel | Dtype/shape | HMX/HVX/DMA flags | instances | reported cycles | 解释/未知 |
| --- | --- | --- | --- | ---: | ---: | --- |

`uses_hmx` / `uses_hvx` 是映射线索，不表示该节点所有工作只在该单元执行。一个 graph node 可包含前后处理、layout、scale、copy、DMA、同步和多个硬件单元。

## 静态分析边界

对 stripped DSP ELF 做反汇编时：

- 先绑定实际执行 skel 的 SHA-256，再使用与目标 ISA/SDK 匹配的工具。
- 保留输入 ELF、工具版本、命令、完整输出和 hash；未识别指令必须保留为 unknown，不猜 ABI 或指令语义。
- 导出的直接调用点支持“该二进制存在调用路径”的判断；缺少动态 trace、符号或已恢复的 dispatch 时，不把它映射到某个 graph node。
- kernel 名、函数名、操作数格式只能形成类型相符的推断；不得声称由名称恢复了精确算法或调度。
- 在本地完成专有 binary 分析，不将用户 SDK、模型、权重或二进制上传至外部服务。

结论按证据强度写：

1. **直接观察**：optrace 中明确 node/kernel/resource 标记，或 disassembly 中可复现的地址/调用指令。
2. **交叉支持**：dtype、shape、kernel family、context 和直接调用形态相符。
3. **未证实**：具体 node-to-callsite 关系、内部 HMX 指令、ABI、隐藏的调度策略或计时边界。

## 2026-12-15 案例索引

- 七个主要 projection 在 c512 stateful L=1 的 HTP Op Instances 中由 `q::ConvLayer_s1.opt` 的 HMX 实例执行；channel slices 是 HTP 输出分块，不是 HMX micro-tile 尺寸。
- 长 KV 的 QK/AV 包含 HMX 与 HVX 子操作；node 名或事件组不能替代按子操作 cycles 和 dtype/shape 的核验。
- 同身份 skel 中发现 `hmx_v73_convhbh1x1_stride1` 直接调用，但无法从 stripped caller 精确还原其 graph-node 归属，且部分 HMX 指令仍显示 `<unknown>`。
- V KV 路径包含 HVX `SlicePad_shape_inplace`、`Concat`、`linearclip`、`flat_to_vtcm` 等实例；`linearclip` 输出 QUInt8。该观察支持“KV layout/quantization 转换是重点”，不等于完整复原 QNN cache algorithm。

详细数据、范围和采集条件见 [dated QNN evidence report](../../../../docs/common/evidence/qnn-aligned-fixed-p1-rerun-20261215.md)。

## 2026-12-16 K5 案例索引

- K5 `c4096_stateful` 的 `optrace.json` 含 8,746 个 `ph=X` 事件，每条 op-instance 在 `pid=0` 与对应 node 进程各有一份；按 `pid != 0` 侧计数得 4,371，与 optrace HTML 摘要 `HTP Op Instances` 表的行数一致。直接统计全部 `ph=X` 事件会得到两倍。
- `profile.csv` 的具名 graph-node label 总数与事件实际命中数不是同一个数字：前者 54 个，后者 46 个，另有 8 个零事件标签。写“归入 N 个 labels”时必须说明是哪一个。
- `args.opid` 的低 32 位对应 `profile.csv` 的 `OpId_N`；`Input`/`Output` 是伪标签，不计入 graph-node label。
- 本页 12-15 的 resource-flag cycle 聚合与 K5 报告的 profile graph-node cycles 是两种口径，不能相加或换算。

详细数据见 [K5 optrace 复算](../../../../docs/common/evidence/qnn-c4096-k5-optrace-review-20261216.md)。
