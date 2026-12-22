# V0.3.1 验证记录 — 实际双套件检查

日期：2026-12-21。本次验证覆盖 V0.3.0 统一 Skill Library，以及 R15 `R14-P2-01` CLI 契约对齐（`profile_tsv.py` 规范化 `--kv-length` 并拒绝 `--layer`）与确定性探针加固（`ondevice_thermal_monotonic.c`、`analyze_sustained_monotonic.py`、`target_concurrency_vtcm_probe.c`）。

## 双套件单元测试（实际执行）

### 1. Skill Library 测试套件
命令：`PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s .agents/tests -v`

```text
Ran 19 tests in 0.341s

OK
```

### 2. 仓库 `profile_tsv.py` 契约测试套件
命令：`PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest tests/common/unit/test_profile_tsv.py -v`

```text
test_kv_length_and_warmup_filter (tests.common.unit.test_profile_tsv.ProfileTsvTest) ... ok
test_kv_length_requires_l_column (tests.common.unit.test_profile_tsv.ProfileTsvTest) ... ok
test_layer_is_not_an_alias_for_kv_length (tests.common.unit.test_profile_tsv.ProfileTsvTest) ... ok

----------------------------------------------------------------------
Ran 3 tests in 0.230s

OK
```

### 3. 仓库布局与构建契约
- `tools/common/check_repository.py`：`repository layout: PASS`
- `tests/common/test_build_contract.py`：`Ran 48 tests ... OK`
- 通过 `.agents/tools/build_identity_verify.py --root .agents .agents/manifest.sha256` 校验 `.agents/manifest.sha256` 完整性。

## 范围限制

- `.agents/evals/scenarios.json` 中的 32 个行为评估场景仅完成规格定义并由 `test_eval_routes` 检查路由，未在自动化 LLM Harness 中实际执行；不宣称任何 Agent 通过率。
- Skill Library 验证不能替代目标机 Hexagon v73 构建、QNN 17 节点 dump、严格外部运行时栈预算或真机验收。生产晋级仍受仓库 P1 闭环门禁约束。
- `manifest.sha256` 仅校验所列 `.agents/` 文件的完整性（不含其自身），不构成密码学签名。
