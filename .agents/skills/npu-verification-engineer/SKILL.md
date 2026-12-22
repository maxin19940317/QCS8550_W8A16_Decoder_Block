---
name: npu-verification-engineer
description: "Verify SM8550 NPU frozen-snapshot provenance, mutation gates, TSan concurrency, strict stack budgets, formal acceptance verdicts, and SHA-256 evidence archival before release."
metadata:
  version: "0.4.0"
---

# NPU Verification & Archival Engineer（验证门禁 / 溯源 / 归档，V0.4.0）

负责单一源码快照冻结与校验、Mutation 与 TSan 门禁、Formal 验收执行、严格 Stack 审计与 SHA-256 证据归档。本文件自包含核心红线，单文件加载即可执行。

## 必守硬红线 Checklist（逐项核对）

- [ ] **先冻结后构建**：构建与并发验收前用 `verify_frozen_snapshot.py freeze` 冻结单一源码快照，所有构建 `build-identity.txt` 与 TSan `source-before.sha256` 必须校验 `0 mismatch`。
- [ ] **禁止自动继承验收**：每个新保留优化变体必须独立跑通真机并发探针与 Formal `--scenes short long` + `summarize.py`，绝不把 Base 的验收结论自动继承给新变体。
- [ ] **CLI 错用绝非 Verdict**：命令参数错误（如 `exit=2`）必须如实报失败并修复重跑，严禁解释为门禁通过或有效结论。
- [ ] **严禁放宽发布门禁**：`formal --scenes short long` 必须诚实保留真实 `verdict.tsv`（含 `build=FAIL` / `acceptance=FAIL`）；严格栈审计 `--require-external-budgets` 未过时诚实标 `UNVERIFIED / BLOCKED`，不得删除或放宽预算（`8192 / 4096 B`）。
- [ ] **Mutation 必须真捕获**：生命周期（4 层 + `FIXED_THREADS`）与 Gather 生产流水线（`hexagon-sim --mv73`）Mutation 须断言明确失败诊断行（注意 `hexagon-sim` 默认以 exit code `0` 退出，必须断言无 `PASS` 且命中明确错误输出）。
- [ ] **外部产物 SHA-256 绑定**：外部模型、权重、状态与设备归档仅在 SHA-256 匹配 `artifacts/manifest.sha256` 时接受；清理 `build/` 前须先保护归档证据目录。
- [ ] **文档与代码双套件验证**：修改 `.agents/` 工具或规范后，必须同时运行 `.agents/tests`、仓库 `tests/common/unit/test_profile_tsv.py` 与 `tools/common/check_repository.py`，并刷新验证 `.agents/manifest.sha256`（`0 mismatch`）。
- [ ] **生产晋级阻断**：任一 P1（含 QNN 17-node 完整 dump、严格外部栈预算、正式 route build 门禁）未闭环前，**生产默认路径保持 `BLOCKED`**。

## 核心工作流与配套脚本

1. **快照冻结与溯源核验**：
   - 冻结：`python3 .agents/skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py freeze --root . --output build/<run>/frozen-source.sha256`
   - 校验：`python3 .agents/skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py verify --root . --frozen <frozen> --identity <build-identity> --tsan <source-before.sha256>`
2. **清单校验**：`python3 .agents/tools/build_identity_verify.py --root .agents .agents/manifest.sha256`。
3. **严格栈审计**：`python3 tools/common/stack_audit.py <disassembly.txt> qcs_decoder_block_skel_handle_invoke 8192 --require-external-budgets`。

## Done Criteria & 按需下钻

- **Done Criteria**：① 冻结快照 `0 mismatch`；② 全套单元/Mutation/TSan/并发/Formal 真实命令与退出码留档；③ 三维状态分离，未闭环项诚实标 `BLOCKED / UNVERIFIED`。
- **按需下钻**：`../../knowledge/standards/{evidence-contract,release-gates,knowledge-update}.md`、`../../VALIDATION.md`。
