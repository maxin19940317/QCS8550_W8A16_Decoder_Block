# Kernel 开发与硬件调度手册

## 如何选择优化

先查实测热点。若 Requantization/RoPE/RMS 占主导，优先解决 scalar 后处理，而不是先重写 DMA；若驻留 GEMM 已慢，先隔离 Microkernel。局部加速后重新 Profile。

## HVX Epilogue

1. 用已验证的 HMX raw accumulator 及 scalar Oracle 定义接口；验证输入 lane 顺序、signedness 和对齐。
2. Prepare 阶段将 correction/multiplier/shift/bounds 转为向量友好 SoA；针对固定参数做范围证明。
3. Load low/high → Merge blocks → Correction → Wide multiply → Rounding predicate → Shift/Saturate/Pack → Store。避免整矩阵 I64 或逐 lane 参数提取。
4. 仅边界或不支持 Lane 精确 fallback；对 fallback 稀疏/密集均测试；高命中率不是假设，必须测量。
5. 对照 V73 PRM 与实际 SDK 头文件，编译目标 Intrinsics 并做 lane-level 测试；不凭名称猜测指令。

## HMX

分清 Hardware/Microkernel/Execution/Graph Tile。记录实际 HMX API 能力与 accumulator ownership。当前工程案例 A[64,32] U8、W[32,32] I8、C[64,32] I32 是 micro API 逻辑形状，不代表全部硬件模式。优先静态权重 Packing、Activation Reuse、weight tile 驻留与 K-loop 合并；Readback 合并与 output epilogue 是否硬件支持必须验证。

建议四组隔离实验：A 驻留 A/W 的计算（必要同步要覆盖硬件完成）；B 加 Clear/Readback；C 加 Epilogue；D 加完整 Packing/Load/调度。保持工作量与输出正确性一致，防止仅计 submit 或无效计算。

## Memory / DMA / Scheduler

建立 buffer descriptor：size/alignment/offset/first use/last completion；跨线程及异步设备访问需完成事件。Operator-aware workspace，实际资源不足则缩 tile 或显式失败。按实测选择搬运 API；DMA ping-pong 需要不同 weight/result slot、事件依赖和安全复用，避免抢占与缓存不一致。

Worker pool 常驻；区分 worker count 和真实 HVX 资源；HMX accumulator 单一所有权。不同 tile 的 DMA/HMX/HVX 可在实际支持时重叠，不假设所有 API 异步。优先局部、可测、可回退的改动。

## 技术依据（按需查阅，不代替当前 SDK）

- Qualcomm Hexagon V73 HVX Programmer's Reference Manual: https://docs.qualcomm.com/doc/80-N2040-54/80-N2040-54.pdf
- 当前安装的 Hexagon SDK / HexKL / QuRT / FastRPC / HAP resource API headers、文档和库。
- llama.cpp Snapdragon Backend 源码与开发说明：https://github.com/ggml-org/llama.cpp/tree/master/docs/backend/snapdragon
- 项目内部 QNN OP_TRACE、Tensor Dump、真实设备 benchmark。第三方实现是参考，不是目标硬件能力的证明。
