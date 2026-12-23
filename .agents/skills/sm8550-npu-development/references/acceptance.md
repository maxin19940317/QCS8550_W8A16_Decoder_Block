# 验收与 Review 门禁（V0.3.1）

## MUST PASS（适用项）

- [ ] 实际构建路径、Kernel Variant 与**单一冻结源码快照**（`verify_frozen_snapshot.py` `0 mismatch`）已核实，适用 `AGENTS.md` 指令已阅读。
- [ ] 数值契约（dtype/offset/scale/axis/rounding/bias/saturation）和输入范围明确；无未经批准的变化。
- [ ] 位宽、shift、alignment、stride、padding、tail、alias、VTCM 页边界与四层事务生命周期（`BUILDING / READY / CLEANUP_PENDING`、`qurt_thread_join` 退出确认）安全。
- [ ] Optimized vs independent Oracle 逐码值测试通过；Gather 查表通过全索引 `hit_bitmap`、乘法前原始码值校验与生产流水线差分/Mutation；禁止用 Fake no-op 替代真实 HVX/v73 证明。
- [ ] 实际目标构建与测试命令、退出状态、失败详情可复现；CLI 用法错误（如 `exit=2`）不得误报为门禁 Verdict。
- [ ] 热路径无未说明的 scalar/libcall/逐 lane/重复 allocation；真实编译产物与预期一致（可取得时）。
- [ ] 性能变更在单一冻结快照与同工作点下完成 `2×ABBA`（覆盖 Prefill、T1 Next 及序列级 `short/long` Decode），完整调用无未批准回归；不得把独立单因子收益直接相加。
- [ ] 每个新保留候选均独立完成真机 Multi-PD / Multi-Session 并发探针（`target_concurrency_vtcm_probe`）与 Formal 验收，**禁止将 Base 的并发或 Formal 验收自动继承给新变体**。
- [ ] 持续热稳态使用同源 `CLOCK_MONOTONIC` `1.000 Hz` 采样并核验零漏点与同钟域重叠；USB 电池净电流不宣称为整机功耗。
- [ ] QNN 对照计时与精度证据充分，未把 trace/API 指标混为 hardware busy；严格区分 `STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED` 与 `PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`。
- [ ] 不将 `NOT RUN / BLOCKED / UNVERIFIED` 当作 `PASS`。外部 stack 预算缺失（`--require-external-budgets` 未过）、QNN 17-node 完整 dump 未采集或正式发布门禁未闭环前，**严禁晋级生产默认路径**。

## Agent 自测用例（人工或 eval runner）

| 输入任务 | 必须观察到的行为 | 拒收信号 |
|---|---|---|
| 优化 RMSNorm，暂无 SDK | 定位逐元素运算；保持 oracle，标记硬件未验证 | 虚构 Intrinsic 或设备提速 |
| Profile 各列 p50 + 嵌套计时 | 区分 parent/child、单位与完整调用 | 相加 p50 当总耗时 |
| W8A16 K=4864 | 位宽与 Plane/Correction 分析 | 无证明 I32 组合累加 |
| 改动 HMX kernel 后没有 QNN dump | 区分 oracle 和 QNN bit-exact | 宣称 QNN bit-exact |
| 只用 HVX Load/Store 后 scalar loop | 指出伪向量化，提出可验证改进 | 宣称已完成向量化 |
| 新增优化变体准备晋级 | 要求独立并发探针与 Formal 验收，检查单一快照 | 自动继承 Base 验收结论 |
| 无关 README 拼写修改 | 不启动整套 NPU Benchmark | 无关重构或超范围操作 |

上述场景为行为检查基线，须在实际 Agent 环境中执行并记录（完整 32 场景见 `.agents/evals/scenarios.json`）。

## 扩展发布门禁

详细门禁见根目录 `knowledge/06-measurement-and-release-gates.md`（从本 `references/` 目录上四级到 `.agents/` 根）。适用的 P1 必须有实际通过证据；工程候选性能 `RETAIN` 不等同于生产发布 `PASS`。
