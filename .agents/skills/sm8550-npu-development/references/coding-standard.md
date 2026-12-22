# SM8550 NPU 编码规范（Agent 执行版）

沿用 Agent Kit 编码规范 1.0（Library 0.1.0 共享参考）。项目工程约束，不是 Qualcomm 官方 ISA 规范。MUST=强制，SHOULD=有证据的推荐；硬件能力不得由本文件推断。

## 架构与 C/C++

- MUST 分离 Model/Graph、Operator、Kernel、Packing、Memory Planner、Scheduler、Host RPC；Reference 独立于 Optimized 路径。
- MUST 使用明确位宽的 Tensor 类型，size_t 表示大小/stride/offset，窄化之前检查；明确对齐、别名、尾部及整数溢出行为。禁止 UB、越界和不安全的 restrict。
- MUST 区分 Prepare/Execute/Destroy。静态参数校验、LUT、Packed Weight、Workspace、Variant 选择尽量移至 Prepare；保留动态输入与资源状态检查。
- SHOULD 函数命名描述后端、算子及 dtype，例如 hvx_add_u16_requant、hmx_matmul_w8a16。
- MUST 对热路径里的逐元素 Double、division、modulo、exp/floor/ldexp、malloc/free、日志/时钟读取等提出消除方案或测量支持的例外。检查内联、spill、循环不变量及真实反汇编。不盲目开启 fast-math。

## 资源分工

Q6 scalar 用于控制与少量参数准备；HVX 用于 elementwise、reduction、packing、quantization；HMX 用于适配矩阵单元的 GEMM；DMA 用于有收益的异步搬运；VTCM 用于热数据和复用；DDR 用于持久张量。小 M HMX/HVX 选择必须基于实测。

## HVX

- 项目默认 128-byte 模式：U8 128 lanes、U16 64 lanes、I32 32 lanes；构建时验证实际 vector width。具体 FP 支持及 Intrinsic 以 V73 PRM/SDK 为准。
- MUST 验证 base、row stride、tile offset 的对齐；aligned load/store 不能依赖 base 对齐推断全部地址安全；Tail 不得越界。
- SHOULD SoA/AoSoA 参数，主路径完整向量计算，Predicate 区分异常 Lane；不要反复 vector→stack→scalar→vector。
- MUST 明确 signedness、widening、shift、saturation 和 lane mapping。测量 fallback 比例；验证 Intrinsic 真正语义。

## HMX

- MUST 定义逻辑 M/N/K、物理 Packing、Padding、输入权重与 Accumulator 类型、Tile 层级及回读语义。项目 micro API 的 64×32×32 并不是普遍硬件限制。
- MUST 静态权重预 Packing；SHOULD QKV 和 Gate/Up 共享 Activation Packing、动态 KV 增量 Packing。
- SHOULD 完整 K-loop 再 Readback；位宽不足时安全分段；避免无必要同步或重复 clear。
- SHOULD Tile 内完成 merge、zero point correction、bias、requant、saturate、最终 U16 store；不物化无必要完整 I64 tensor。

## 量化

- MUST 明确 real=scale*(code+offset)，offset=-zero_point；W8A16 不等于 signed I16。保留 per-channel 参数与中间节点编码边界。
- MUST 推导最坏位宽，明确乘数、shift、舍入、饱和、偏置域和 Padding。算法变换可能改变 IEEE 舍入；需差分测试。默认严格路径码值一致。
- SHOULD 用经过证明的向量快路径及少量精确 fallback；任何近似必须独立 variant、误差预算及用户认可，不静默替代严格路径。

## VTCM / DMA / 线程

- MUST 使用实际申请的 VTCM 容量，满足 SDK 对齐；按算子规划 workspace，考虑异步最后访问完成事件再复用。
- MUST 正常推理可预知 Workspace 预分配；动态 shape/resource rebuild 是显式例外。
- SHOULD 按实测选择 DMA/HVX Copy，采用有收益的 ping-pong；不得把 submit 当完成。遵守 cache visibility、barrier、mapping 与 SDK 队列约束。
- MUST 保护 HMX accumulator/config 所有权、HVX context、共享 workspace；错误退出先处理未完成任务再释放资源，正确平衡 power/resource acquire-release。
- SHOULD 常驻 worker pool，按独立行/head/tile 划分，不假设 software worker 数等于硬件 context 数；同步仅在真实依赖/资源边界。

## Transformer 与 Host

- Prefill / Decode 分开选择 Kernel；RMSNorm 向量归约与每行归一化；RoPE 保留量化边界；Softmax 稳定归约与 LUT/近似；Attention 利用 GQA、KV 增量 Packing、Score/AV fusion；SwiGLU 真正向量化。融合必须通过精度验证。
- Host 负责 session/mapping/提交；DSP 负责 kernel、内存和依赖调度。避免逐 Tile RPC；ABI 版本、长度、位宽、所有权明确。禁止未经映射的裸 Host 地址。

## 测试、性能与构建

- MUST 保留独立 Oracle、边界/随机/尾部/别名/失败/并发测试；设备和 host 验证区分，QNN bit-exact 需要真实 dump。
- MUST Profile 记录真实计时源、范围、Build flags、设备、shape、precision、warmup、样本数、功耗与可得热状态。禁止嵌套重复求和和独立 p50 求和。
- SHOULD 编译宏收敛为显式 Kernel Variant；记录架构、向量宽度、编译器、布局版本、精度契约、线程配置、fallback。不可用硬件走明确错误或经过批准的 fallback。
- MUST 以实测而非新增 Intrinsics 判断性能；性能和精度报告均需可复现。参见 acceptance.md。
