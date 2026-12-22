# 证据契约 — 规范 V0.2 扩展

严格分离以下维度：
- **声明类型**：`OBSERVED / DERIVED / HYPOTHESIS / UNKNOWN`（沿用 v0.1）。
- **证据类型**：`STATIC`（实际源码/反汇编）、`DERIVED`（基于声明输入的算术推导）、`MODEL`（Host 数学仿真）、`RAW`（归档原始日志/trace/张量）、`REPLAY`（评审者实际复跑校验，须写明精确检查项）、`REPORTED`（缺少完整原始输入的摘要）、`NONE`。同一结论可对应多种证据类型，但绝不可仅因某报告写明 `PASS` 而擅自提升证据等级。
- **门禁状态**：`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`（须注明原因）。
- **实验决定**：`RETAIN / REJECT / DEFER / EXPLORE`；不等于发布门禁。
- **问题生命周期**：`OPEN / PARTIAL / CLOSED`，与测试结果独立。历史标记 `VERIFIED-STATIC→STATIC`、`VERIFIED-ARCHIVE→RAW+REPLAY`（仅当实际完成复算时）。

身份绑定清单：实际仓库修订版 + dirty diff/哈希、各编译单元标志、编译器/SDK/固件版本、可执行文件/skel/stub/SDK 库 SHA256、模型/权重/常量/输入/编码、路线、各 arm 运行身份、设备及请求/实测工作点、原始命令/退出码/时间戳。须按实际字节校验 SHA，显式将绝对路径映射至解压根目录，拒绝歧义路径或目录穿越。文件缺失既不等于哈希失配，也不等于 `PASS`。`tools/build_identity_verify.py` 仅为字节完整性校验器，不是 ABI 或构建验证器；哈希一致仅证明所列字节未被篡改，不代表作者归属、目标加载 ELF 证明或完整覆盖。未经审查严禁执行不可信归档中的可执行文件。

每条断言均须记录适用范围、当前源码路径与行号、证据路径与哈希、验证方法、实际结果与缺失项。若历史测试日志可访问，其属于 `RAW` 而非新执行；Host fake 仅限于夹具契约验证。须严格区分“修复单个已知缺陷”与“完备通用证明”。HMX 封装层计时不是 PMU 指标；样本区间不是数学保证；建议性基准测试或自编 Oracle 不能用于关闭正式发布门禁。

当来源证据冲突时：保留双方记录、标明时间顺序及各自身份绑定，严禁合并不同构建的数据。例如 R8 TSan 过期 `NOT RUN` 与后续 Clang 日志冲突：R9 核验了原始哈希与退出码（仅限 Host），但并非独立 sanitizer 重跑。评审、实验清单与知识提案请使用 `templates/review.md`、`templates/experiment-manifest.json`、`templates/knowledge-delta.md`。
