# V0.4.0 验证记录 — 实际双套件校验

日期：2026-12-22。本次验证覆盖 V0.4.0 架构收敛（17 → 7 高内聚自包含 Skill）、活跃文档全面中文化、6 份 `references/` 同步至 R15 实战版、`profile_tsv.py` 规范 `--kv-length` 契约修复、文档防漂移单元测试以及确定性探针硬化。

## 双套件单元测试（实测）

1. **Skill Library 套件**（`PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s .agents/tests -v`）：**`20/20 OK`**（含 `test_skill_manifests` 7-Skill 校验、`test_docs_cli_and_references_no_drift` 文档防漂移、`test_eval_routes` 32 场景全映射、`test_knowledge_integrity` 17 Recipes + 23 Failure Cases + 40 实验台账）。
2. **仓库 `profile_tsv.py` 契约套件**（`tests/common/unit/test_profile_tsv.py`）：**`3/3 OK`**。
3. **仓库布局与清单校验**：
   - `tools/common/check_repository.py`：`repository layout: PASS`
   - `.agents/tools/build_identity_verify.py --root .agents .agents/manifest.sha256`：`PASS`（`0 mismatch`）

## 范围限制

- `.agents/evals/scenarios.json` 中 32 个行为评估场景由 `test_eval_routes` 校验路由映射完整性，未在自动化 LLM Harness 中实跑，不宣称自动化通过率。
- Skill Library 验证不替代目标 Hexagon v73 构建、QNN 17-node 完整 dump、严格外部栈预算或真机 Formal 验收；生产默认路径晋级仍由仓库 P1 门禁控制。
- `.agents/manifest.sha256` 仅校验清单所列文件的字节完整性（不含自身），不构成加密签名。
