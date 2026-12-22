# SM8550 NPU 编码规范（Agent 执行版，V0.3.1）

本项目工程约束（对齐 R1–R15 实战沉淀），不是 Qualcomm 官方 ISA 规范。`MUST`=强制，`SHOULD`=有证据的推荐；硬件能力不得由本文件推断，须以当前 SDK 头文件与真机实测为准。若发现更高效方案须显式提出评审，不得绕过规范造成文档与实现偏移。

## 架构与 C/C++

- MUST 分离 Model/Graph、Operator、Kernel、Packing、Memory Planner、Scheduler、Host RPC；独立 Scalar Oracle 严禁与优化路径共享热内核代码。
- MUST 使用明确位宽的 Tensor 类型，`size_t` 表示大小/stride/offset，窄化之前检查；明确对齐、别名、尾部及整数溢出行为。禁止 UB、越界和不安全的 `restrict`。
- MUST 区分 Prepare/Execute/Destroy。静态参数校验、LUT、Packed Weight、Workspace、Variant 选择尽量移至 Prepare；保留动态输入与资源状态检查。
- SHOULD 函数命名描述后端、算子及 dtype，例如 `hvx_add_u16_requant`、`hmx_matmul_w8a16`。
- MUST 对热路径里的逐元素 `double`、除法、取模、`exp/floor/ldexp`、`malloc/free`、日志/时钟读取提出消除方案或测量支持的例外。检查内联、spill、循环不变量及真实反汇编；禁止盲目开启 `-ffast-math`，大文件编译与模拟器测试保持 `-fno-vectorize -fno-slp-vectorize`。

## 资源分工

Q6 scalar 用于控制与少量参数准备；HVX 用于 elementwise、reduction、packing、quantization、VTCM Gather 查表；HMX 用于适配矩阵单元的 GEMM；DMA 按实测收益选型（默认按 `COPY4 -> 同步 DMA (DMA_SYNC) -> 异步双缓冲` 阶梯推进，先量化暴露搬运上限再决定是否引入异步）；VTCM 用于热数据与复用；DDR 用于持久张量。小 M 的 HMX/HVX 选择必须基于实测。

## HVX 与 VTCM Gather

- 项目默认 128-byte 模式：U8 128 lanes、U16 64 lanes、I32 32 lanes；构建时验证实际 vector width。具体 FP 支持及 Intrinsic 签名以当前 V73 PRM/SDK 头文件为准（例如 `Q6_Vb_vpacke_VhVh` 而非凭名称猜测）。
- MUST 验证 base、row stride、tile offset 的对齐；aligned load/store 不能依赖 base 对齐推断全部地址安全；Tail 不得越界。
- SHOULD 采用 SoA/AoSoA 参数，主路径完整向量计算，Predicate 区分异常 Lane；禁止反复 `vector -> stack -> scalar -> vector`。
- MUST 明确 signedness、widening、shift、saturation 与 lane mapping。测量真实 fallback 比例（禁止用稀疏采样代替完整比例）。
- **VTCM Gather（`Q6_vgather_ARMWw`）铁律**：
  - MUST 保证查表基址与目标 scratch 满足 128B 对齐、偏移范围覆盖完整字节跨度（如 `entries * 2 - 1`），并配套 `Q6_Vh_vdeal_Vh` 完成半字解交织；
  - MUST 为每个并行 worker 分配严格不相交的 128B VTCM scratch 槽位（带 guard band 验证）；
  - MUST 评估表长与 L1D 容量关系，严禁无条件将小于 L1D 的小表（如 Softmax 变长表）照搬到 VTCM Gather。

## HMX

- MUST 定义逻辑 M/N/K、物理 Packing、Padding、输入权重与 Accumulator 类型、Tile 层级及回读语义。项目 micro API 的 `64×32×32` 并不是普遍硬件限制。
- MUST 静态权重预 Packing；SHOULD 在 QKV、Gate/Up 共享 Activation Packing，优先评估 4-worker 并行写入互不重叠 VTCM 区域并在完整 join 屏障后进入 HMX 消费；动态 KV 增量 Packing。
- SHOULD 完整 K-loop 再 Readback；位宽不足时安全分段；避免无必要同步或重复 clear。
- SHOULD Tile/Chunk 级完成 merge、zero point correction、bias、requant、saturate 与最终 U16 store，不物化无必要完整 `I64` 中间 tensor；但严禁为了单线程 tile 融合牺牲已验证的多 worker 并行吞吐。

## 量化

- MUST 明确 `real = scale * (code + offset)`，`offset = -zero_point`；W8A16 不等于 signed I16。保留 per-channel 参数与中间节点编码边界。
- MUST 推导最坏位宽，明确乘数、shift、舍入、饱和、偏置域和 Padding。算法变换可能改变 IEEE 舍入，须做差分测试；默认严格路径码值一致。
- SHOULD 用经过证明的向量快路径配合精确 fallback；任何近似须独立 opt-in variant、具误差预算并获批准，不得静默替代严格路径。

## VTCM / DMA / 线程与四层事务生命周期

- MUST 以实际硬件查询（如 `HAP_compute_res_query_VTCM` 的页分配边界与剩余容量）规划 VTCM，严禁将逻辑 payload 字节数等同于硬件页占用（如 SM8550 4 MiB 页悬崖）。
- MUST 正常推理可预知 Workspace 预分配；异步/多线程访问最后完成事件之前严禁复用或释放 Buffer。
- SHOULD 按 `COPY4 -> 同步 DMA (DMA_SYNC) -> 异步双缓冲` 阶梯实测选型；DMA 启动前须 `qurt_mem_cache_clean`，严禁把 submit 当作硬件完成。
- **四层事务生命周期（`HMX -> Prefill -> Projector -> Block -> Session`）**：
  - MUST 建立显式 `BUILDING / READY / CLEANUP_PENDING` 状态机；锁/DMA/电源/VTCM 获取成功立即记位，仅释放 API 返回 `0` 才清位；
  - MUST 在构造回滚失败或析构清理失败（如 `DMA_FAILED_UNDRAINED`、HMX power-off/unlock 失败、`qurt_thread_join` 失败）时保留 `*out` Owner 并置 `CLEANUP_PENDING` 供 `release()` 重试，严禁销毁未确认静默的资源 Owner；
  - MUST 核实 QuRT 退出语义：`qurt_thread_join` 仅在返回 `QURT_EOK` 或 `QURT_ENOTHREAD` 时确认线程退出，其他错误码下严禁释放 `w->stack` 或销毁信号量；
  - MUST 在 `CLEANUP_PENDING` / 故障态拒绝一切计算请求，返回 `DECODER_BLOCK_ENGINE_FAULT` 且不推进 KV；若单步已提交后发生 unlock 故障，须诚实返回 `OK` 同时立即毒化后续所有调用。
- SHOULD 常驻 worker pool，按独立行/head/tile 划分，不假设 software worker 数等于硬件 HVX context 数；并行提交须等待全部 worker 返回 `0` 并 join 后才可原子推进 KV length。

## Transformer 与 Host

- Prefill / Decode 分开选择 Kernel；RMSNorm 向量归约与每行归一化；RoPE 保留量化边界；Softmax 保持饱和后概率和契约；Attention 利用 GQA、KV 增量 Packing、Score/AV fusion；SwiGLU 真正向量化。融合必须通过精度验证。
- Host 负责 session/mapping/提交与显式可恢复状态机，严格分离**提交确定性**与**引擎健康度**（`REJECTED` / `ENGINE_FAULT` / `UNKNOWN`），`UNKNOWN` 严禁按旧 `expected` 盲重试；明确 `owner_thread` 绑定并拒绝跨线程非法访问；禁止未经映射的裸 Host 地址。

## 测试、性能与构建

- MUST 保留独立 Oracle、边界/随机/尾部/别名/失败/并发与 Mutation 测试；设备和 host 验证区分，禁止用 Fake no-op 替代真实 HVX/v73 证明；无真实 QNN dump 不宣称 QNN bit-exact。
- MUST 在单一冻结源码快照（`0 mismatch`）下完成构建、TSan 与真机 `2×ABBA`；禁止跨快照归因、禁止把独立收益直接相加、禁止把 Base 验收自动继承给新变体。
- SHOULD 及时清理已证伪的 `REJECT` 实验死分支宏，将已确定的优化栈收敛为清晰可控的编译开关；记录架构、向量宽度、编译器、布局版本、精度契约与线程配置。
- MUST 以同条件真机实测判断性能；性能和精度报告均须可复现。参见 `acceptance.md` 与 `profiling.md`。
