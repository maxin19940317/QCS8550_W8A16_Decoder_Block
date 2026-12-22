# R__ 代码评审
- 范围 / 精确归档包 SHA / 源码 commit + dirty diff / 产物 / SDK / 设备：
- 默认只读，除非获明确授权修改。严格分离证据类型（`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`）、门禁状态（`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`）与实验决定（`RETAIN / REJECT / DEFER / EXPLORE`）。
- 摘要：分别给出候选评估与发布状态。
## 身份绑定与局限性
可用匹配项 / 缺失项 / 失配项；标注 `RAW / REPORTED / REPLAY`。
## 历史问题闭环核查
ID、原问题、当前证据、适用范围、生命周期/门禁状态。
## 性能分析
原始 ABBA 清单、同策略各 arm 身份绑定、`n/warmup/min/p50/p95/max`、T512/T1/配对/连续负载、profile 范围、功耗/热遥测、相对历史版本变化（独立列出）。
## 问题发现（Findings）
ID | 严重级（`P0–P3`）| 状态 | 证据。每条须含：`source:line`、触发条件、复现方式、预期/实际、风险、修复方案、验收标准与责任人；明确区分缺陷/风险/优化机会/门禁项。
## 验证矩阵
Oracle/真实 QNN、变异测试、fake/real、并发/所有权、运行时栈、构建隔离、真机/负载/热稳。附实际命令/退出码/日志与缺失门禁。
## 待办 / 发布决策
P1 优先、核查已拒绝历史、单次实验仅验证单一假设、未获批准且门禁未闭环前不予发布。
## Skill Library Knowledge Delta
使用 `knowledge-delta.md`；仅作提案。
## 评审者实际工作与限制
不虚构测试；只读评审期间不修改源码。
