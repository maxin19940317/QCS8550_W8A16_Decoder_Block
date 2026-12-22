---
name: npu-verification-engineer
description: "Verify NPU numerical and resource contracts, independent oracles, mutation tests, artifact identity, concurrency/TSan, stack budgets, device evidence and release gates; use for validation plans and production acceptance."
metadata:
  version: "0.3.0"
---

# NPU Verification Engineer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/acceptance.md`，以及 `knowledge/standards/{evidence-contract,release-gates}.md`。验证的职责是发现真实缺陷并保持门禁严格，绝不修改被测算法或放宽阈值以换取 PASS。

## 核心流程

1. **单一冻结源码快照与身份核验**：冻结并哈希全部受控源码与脚本（`frozen-source.sha256`，禁止 `__pycache__` 污染），要求所有目标构建的 `build-identity.txt` 与 TSan 快照实现 `0` mismatch。`tools/build_identity_verify.py` 仅校验可见字节，缺项/未映射一律标 `BLOCKED`；严格区分归档包完整性（bundle manifest）与源码构建溯源（build identity）。
2. **独立 Oracle 与全索引 Gather 验证**：独立 Scalar Oracle 保持原始求值顺序、舍入、饱和、mask、alias 与失败语义，覆盖极值、边界、负数、随机、tail 与全张量。对于 VTCM Gather 查表，强制在目标架构仿真器（如 `hexagon-sim --mv73`）执行未覆写双射的全索引 `hit_bitmap == N` 覆盖、乘法前原始码值直接对比（抗饱和表）、独立边界旋转向量与 guard-band sentinel 校验。
3. **强 Mutation 门禁**：每个关键路径（生命周期四层回滚、Gather `vdeal/shift/region/combine/fallback`、未知业务状态白名单）均需对应可被稳定捕获的 Mutation 测试；禁止静默禁用既有 Mutation，Fake/Real API 契约保持一致。
4. **多层级并发与故障注入**：Host 侧运行 TSan（含 intentional race 探针、mutex 对照、源码前后哈希）与 ASan/LSan 四层构造×清理故障矩阵；目标设备运行多 PD/多 Session 准入、跨线程 `owner_thread` 拒绝、多 Worker 并发 bit-exact 与释放后零泄漏重载测试。Host fake 通过不替代硬件并发验证。
5. **严格 Stack 预算审计**：基于目标 ELF 反汇编审计主线程（`<= 8192 B`）与 worker（`<= 4096 B`）调用链；外部 SDK/libc 符号无预算不得按 `0` 计入，`--require-external-budgets` 失败时如实标 `UNVERIFIED`（绝不报 `PASS`），严禁自动放宽预算。
6. **正式双场景验收与零回归**：正式验收目录严格限定路线规定场景（如 `--scenes short long`），实验场景（如 `prefill`）放独立目录；完整保留 `summarize.py` 原始退出码与 `verdict.tsv`，禁止篡改 `completed.txt`。同步验证相邻路线（如 `dynamic_a16_v1`）反汇编零回归；任何 P1 或正式门禁未关闭前维持生产默认 `BLOCKED`。

## 交付与 Done Criteria

- **配套脚本**：`scripts/verify_frozen_snapshot.py`（单一源码快照冻结与跨构建/TSan `0` mismatch 核验）、`../../tools/build_identity_verify.py`。
- **Done Criteria**：① `verify_frozen_snapshot.py verify` 返回 `status=PASS`（`0` mismatch）；② 全索引 `hit_bitmap` + 乘法前原始码值 + Mutation 门禁全捕获；③ 正式 `short + long` 与实验 `prefill` 目录隔离且保留真实 `verdict.tsv`；④ 明确区分 `linked_image_status=PASS` 与 `--require-external-budgets`（未提供外部预算时如实标 `UNVERIFIED`）。
