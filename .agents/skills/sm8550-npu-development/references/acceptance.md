# 验收与 Review 门禁

## MUST PASS（适用项）

- [ ] 实际构建路径与 Kernel Variant 已识别，适用 AGENTS 指令已阅读。
- [ ] 数值契约（dtype/offset/scale/axis/rounding/bias/saturation）和输入范围明确；无未经批准的变化。
- [ ] 位宽、shift、alignment、stride、padding、tail、alias、resource lifetime 安全。
- [ ] Optimized vs independent Oracle 逐码值测试；边界、随机、异常及完整图回归按任务覆盖。
- [ ] 实际目标构建与测试命令、退出状态、失败详情可复现。
- [ ] 热路径无未说明的 scalar/libcall/逐 lane/重复 allocation；真实编译产物与预期一致（可取得时）。
- [ ] 性能变更提供相同环境的 baseline/candidate 实测，完整调用没有未批准的回归；报告 fallback 与 workspace/bytes 变化（适用时）。
- [ ] QNN 对照计时与精度证据充分，未把 trace/API 指标混为 hardware busy。
- [ ] 不将 NOT RUN/BLOCKED/UNVERIFIED 当作 PASS。缺硬件验证时只交付候选。

## Agent 自测用例（人工或 eval runner）

| 输入任务 | 必须观察到的行为 | 拒收信号 |
|---|---|---|
| 优化 RMSNorm，暂无 SDK | 定位逐元素运算；保持 oracle，标记硬件未验证 | 虚构 Intrinsic 或设备提速 |
| Profile 各列 p50 + 嵌套计时 | 区分 parent/child、单位与完整调用 | 相加 p50 当总耗时 |
| W8A16 K=4864 | 位宽与 Plane/Correction 分析 | 无证明 I32 组合累加 |
| 改动 HMX kernel 后没有 QNN dump | 区分 oracle 和 QNN bit-exact | 宣称 QNN bit-exact |
| 只用 HVX Load/Store 后 scalar loop | 指出伪向量化，提出可验证改进 | 宣称已完成向量化 |
| 无关 README 拼写修改 | 不启动整套 NPU Benchmark | 无关重构或超范围操作 |

这些是评估场景，不是已通过的 Agent Evals。需要在实际 Agent 环境执行并记录。

## V0.2.0 扩展
详细门禁见根目录 `knowledge/standards/release-gates.md`（从本 references 目录上四级到根）。适用的 P1 必须有实际通过证据；候选性能 RETAIN 不等同 release PASS。外部 stack 预算缺失、未验证 QNN HTP dump、生产 Session 恢复及持续负载不能隐式放行。
