# NPU 工程架构宪法（SM8550 / Hexagon HTP）

适用于 Hexagon HTP、HMX、HVX、量化、VTCM/DMA、QNN 与推理 Runtime。无关应用任务不加载 NPU Skill。严格遵守用户任务范围与现有仓库指令，保留用户未提交修改；存在冲突时明确报告，不擅自覆盖。

## 六项核心工程原则

1. **职责路由与知识先行**
   - 入口先读取 `.agents/skills/sm8550-npu-development/SKILL.md` 与 `.agents/knowledge/INDEX.md`；按交付目标选择唯一主 Skill，仅在真实跨域依赖时按需协作，禁止递归调用或全量堆叠。
   - 先查 `evidence/experiment-ledger.jsonl` 与相关 Failure Case；不得重复已证伪（`REJECT`）方案，除非提出新条件、可证伪假设与独立隔离对照计划。
   - Review / 分析任务默认只读；仅在用户明确授权修改时编辑代码。

2. **单一源码快照与实证溯源**
   - 核实当前源码、编译变体、目标硬件能力、数值契约与测量边界；严格区分 `OBSERVED / DERIVED / HYPOTHESIS / UNKNOWN`，未证实的 SDK/ISA/QNN 私有行为不是事实。
   - 严格分离**证据类型**（`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`）、**验收状态**（`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`）与**实验决定**（`RETAIN / REJECT / DEFER`）。
   - 构建与并发验收前冻结单一源码快照并校验 `0` mismatch；禁止跨不同源码快照归因单因子收益，禁止把可见摘要一致或历史日志当作当前真机复现。

3. **数值契约与独立验证**
   - 保留独立 Scalar Oracle、量化节点、舍入、饱和、alias 与失败原子性；不擅自修改测试阈值，近似方案须为独立 opt-in 变体、具误差预算并获批准。
   - 浮点/查表快速路径须先证明中间值域与误差界，回退路径覆盖原始运算；Gather 查表须通过全索引 `hit_bitmap` 覆盖、乘法前原始码值校验与 Mutation 门禁。

4. **硬件感知的内核与内存设计**
   - 热路径避免逐元素软件浮点、除法、取模、动态分配、日志与计时；HVX 须向量化主体，HMX 须统筹 Packing、数据流（`COPY4 / DMA_SYNC`）、驻留、Readback、Epilogue 与同步。
   - VTCM 规划须结合实际硬件查询（如 `HAP_compute_res_query_VTCM` 页分配边界与剩余容量），而非仅做线性算术；不得假定 worker 数等于 HVX context 数或 API 返回即硬件完成。

5. **事务化资源所有权与生命周期安全**
   - 资源获取与回滚按事务处理：锁/DMA/电源/VTCM 获取成功后立即记位，仅确认释放成功才清位；构造或析构清理失败时转入 `CLEANUP_PENDING` 并保留 Owner 供 `release()` 重试，严禁销毁未确认静默的资源 Owner。
   - Host 侧明确分离白名单业务拒绝（`REJECTED`）、引擎故障（`ENGINE_FAULT`）与未知完成（`UNKNOWN`）；`UNKNOWN` 不得盲目按旧位置重试，异步访问最后完成前不得复用或释放 Buffer。

6. **同条件测量、遥测对齐与发布治理**
   - 性能变更须在同工作点、单一冻结快照下做真机 `2×ABBA`，同时评估 Prefill、Decode 与联合 workload；区分诊断构建与正式性能构建，不相加独立分位数、不混用计时单位、不把 API 耗时当硬件利用率。
   - 持续热稳定性须采用与负载同源的单调时钟（`CLOCK_MONOTONIC` + 绝对定时 `1.000 Hz`）与显式传感器发现；正式发布验收保持场景纯净与严格 Stack 审计（含外部符号预算），任何阻塞性门禁未闭环前不得晋级生产默认路径。
   - 优先小范围、可回退变更；禁止未经授权的破坏性操作、提交/推送或修改设备频率/权限。每轮沉淀以 Knowledge Delta 提案审核，经维护者批准后方合入正式体系；可变历史状态置于 `project-state/`，不写死进稳定 Skill。

## 交付标准

每次交付须完整给出：证据、变更、数值契约、实际命令与结果、性能与遥测、限制与未验证项（注明 `PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A` 原因）。共同工程细则见 `.agents/skills/sm8550-npu-development/references/`。
