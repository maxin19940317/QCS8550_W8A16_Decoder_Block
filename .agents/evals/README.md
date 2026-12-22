# 行为评估（待真实 Agent 执行）

scenarios.json 是 26 个评估场景，含预期主 Skill、必备行为、拒收条件。分别显式调用与自然语言自动匹配，保留实际加载日志、输出、工具调用、文件 diff；检查该任务是否加载必要规范且未过度激活。评估人逐条记 PASS/FAIL/BLOCKED，拒收信号出现即失败；不同 Agent/模型独立记录，不合并为虚假的通过率。修改 skill description、workflow 或 shared contract 后重复跑相关用例。未配实际 runner 或设备，不能宣称本套行为测试已通过。
