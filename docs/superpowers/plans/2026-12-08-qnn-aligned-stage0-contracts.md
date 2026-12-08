# QNN Aligned Stage 0 Contracts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立 QNN 固定编码路线所需的证据命名空间、冻结来源契约、route 身份、独立验收分派和 route-aware 性能目标判定，同时保持当前动态路线行为不变。

**Architecture:** 阶段 0 只建立可验证的契约和身份链，不实现固定编码 DSP kernel。维护工具从兄弟仓库固定提交导出规范化 JSON；日常测试只使用已提交 JSON。设备结果由 `build-identity.txt` 中的显式 route 选择验收契约，QNN 原始证据使用独立归档验证器，不复用本仓库 PASS 设备证据流程。

**Tech Stack:** Python 3 标准库、`unittest`、Bash、JSON、TSV、Git object access。

**Spec:** `docs/superpowers/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md`

## Global Constraints

- 默认路线保持 `dynamic_a16_v1`，本阶段不启用 `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` 构建。
- `run_all.sh` 不依赖兄弟仓库、QNN SDK、设备或仓库外归档存在。
- 只从兄弟仓库提交 `52aae82b78f806693c5601d2700bf591087a5c32` 读取允许文件。
- `evidence/` 只表示通过本仓库验收门的设备归档；QNN 原始证据使用 `qnn-evidence/`。
- 文档使用中文；文档数字必须与机器契约和固定来源一致。
- 每个任务单独提交，不暂存任务文件列表之外的工作区改动。

## File Map

- `tools/verify_bundle.py`: manifest 语法和分类读取 API。
- `tools/import_qnn_numeric_contract.py`: 维护者使用的固定提交导入器。
- `contracts/qnn_aligned_numeric.json`: 已提交、运行时独立于兄弟仓库的规范化数值契约。
- `tools/qnn_evidence.py`: QNN 原始证据归档的结构和哈希验证器。
- `scripts/build.sh`: 默认构建身份写入 route 和 performance profile。
- `tools/summarize.py`: route 校验、验收契约分派和 QNN 目标判定。
- `contracts/qnn_aligned_acceptance.json`: 固定路线未就绪契约，阶段 1/3 再冻结数值门。
- `contracts/qnn_target.json`: route/profile-aware 的 QNN 目标契约 v2。
- `contracts/acceptance.md`, `docs/qnn-target-collection.md`: 人可读契约同步。
- `tests/test_import_qnn_numeric_contract.py`: 固定来源导入和 fail-closed 测试。
- `tests/unit/test_qnn_evidence.py`: QNN 归档安全性、manifest 绑定和哈希测试。
- `tests/unit/test_evidence.py`, `tests/unit/test_summarize.py`, `tests/test_build_contract.py`: 现有行为回归和新身份测试。

---

### Task 1: Manifest Namespaces

**Files:**
- Modify: `tools/verify_bundle.py`
- Modify: `tests/unit/test_evidence.py`
- Modify: `artifacts/manifest.sha256`
- Modify: `contracts/acceptance.md`

**Interfaces:**
- Produces: `manifest_inputs(path: Path) -> Dict[str, str]`
- Produces: `manifest_group(path: Path, prefix: str) -> Dict[str, str]`
- Accepted prefixes: `evidence`, `source`, `qnn-evidence`

- [ ] **Step 1: Add failing namespace tests**

Add tests asserting that bare names remain device inputs, each allowed prefix is excluded from `manifest_inputs()`, `manifest_group()` strips the requested prefix, nested paths and unknown prefixes fail, and duplicate names still fail through `parse_hashes()`.

```python
from verify_bundle import manifest_group, manifest_inputs

def test_manifest_namespaces_are_disjoint(self):
    self.manifest.write_text(
        "0" * 64 + "  weights.bin\n" +
        "1" * 64 + "  evidence/formal.tar.gz\n" +
        "2" * 64 + "  source/model.safetensors\n" +
        "3" * 64 + "  qnn-evidence/boundaries.tar.gz\n"
    )
    self.assertEqual(manifest_inputs(self.manifest), {"weights.bin": "0" * 64})
    self.assertEqual(manifest_group(self.manifest, "source"), {"model.safetensors": "2" * 64})
    self.assertEqual(manifest_group(self.manifest, "qnn-evidence"), {"boundaries.tar.gz": "3" * 64})
```

- [ ] **Step 2: Run the focused test and confirm failure**

Run: `python3 -m unittest tests.unit.test_evidence -v`

Expected: FAIL because `manifest_group` does not exist and `source/` is rejected.

- [ ] **Step 3: Implement strict namespace parsing**

Use one validation path for all manifest readers:

```python
MANIFEST_PREFIXES = ("evidence", "source", "qnn-evidence")

def manifest_entries(path: Path) -> Dict[str, str]:
    entries = parse_hashes(path)
    for name in entries:
        if "/" not in name:
            continue
        if not any(re.fullmatch(re.escape(prefix) + r"/[^/]+", name)
                   for prefix in MANIFEST_PREFIXES):
            raise ValueError("unknown path in manifest: {}".format(path))
    return entries

def manifest_inputs(path: Path) -> Dict[str, str]:
    return {name: value for name, value in manifest_entries(path).items() if "/" not in name}

def manifest_group(path: Path, prefix: str) -> Dict[str, str]:
    if prefix not in MANIFEST_PREFIXES:
        raise ValueError("unknown manifest prefix: {}".format(prefix))
    marker = prefix + "/"
    return {name[len(marker):]: value for name, value in manifest_entries(path).items()
            if name.startswith(marker)}
```

- [ ] **Step 4: Register the host model and document namespace semantics**

Append exactly this manifest entry:

```text
fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  source/model.safetensors
```

Update `contracts/acceptance.md` so only bare entries are pushed to the device, `evidence/` retains PASS semantics, and `source/` plus `qnn-evidence/` are not accepted by `tools/evidence.py`.

- [ ] **Step 5: Run tests and commit**

Run: `python3 -m unittest tests.unit.test_evidence tests.unit.test_summarize -v`

Expected: PASS.

```bash
git add tools/verify_bundle.py tests/unit/test_evidence.py artifacts/manifest.sha256 contracts/acceptance.md
git commit -m "feat: separate manifest evidence namespaces"
```

### Task 2: Frozen QNN Numeric Contract Importer

**Files:**
- Create: `tools/import_qnn_numeric_contract.py`
- Create: `tests/test_import_qnn_numeric_contract.py`
- Create: `contracts/qnn_aligned_numeric.json`

**Interfaces:**
- Produces: `git_bytes(repo: Path, commit: str, path: str) -> bytes`
- Produces: `parse_activation_tsv(data: bytes) -> List[dict]`
- Produces: `parse_converted8_tsv(data: bytes) -> List[dict]`
- Produces: `build_contract(repo: Path, commit: str) -> dict`
- Produces: `write_contract(path: Path, contract: dict) -> None` with atomic replace
- CLI: `python3 tools/import_qnn_numeric_contract.py --source-repo /home/maxin/Code/QNN/QCS8550_Decoder_Quant --commit 52aae82b78f806693c5601d2700bf591087a5c32 --output contracts/qnn_aligned_numeric.json`

- [ ] **Step 1: Write failing importer tests with a temporary Git repository**

The fixture must contain TSV headers identical to the frozen source. Cover deterministic output, reading committed bytes instead of a dirty worktree, invalid/non-finite/non-positive scale, U16 offset outside `[-65535, 0]`, duplicate `(scenario, tensor)`, missing inheritance root, inheritance cycle, missing source file, and wrong commit.

```python
def test_inherited_tensor_requires_one_resolved_root(self):
    rows = "tensor\tclass\troot\tcalib_min\tcalib_max\tmin\tmax\tscale\toffset\n"
    rows += "child\tinherited\tmissing\t0\t1\t0\t1\t0.1\t-1\n"
    with self.assertRaisesRegex(module.ContractError, "missing root"):
        module.parse_activation_tsv(rows.encode())
```

- [ ] **Step 2: Run the importer tests and confirm failure**

Run: `python3 -m unittest tests.test_import_qnn_numeric_contract -v`

Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement the importer with a fixed allowlist**

Set `SOURCE_COMMIT` to the frozen 40-character SHA. The allowlist must include the three signed direction documents, four activation TSVs, both converted8 TSVs, both classes TSVs, `position0.md`, `position0-constants.tsv`, `stateful_qref.py`, and the committed formal report. Read every file through `git show <commit>:<path>` and record SHA-256 in `source.files`; assert the three direction-document hashes and formal-report hash equal the values frozen in the spec.

Write JSON to a sibling temporary file opened with exclusive creation, flush and close it, then use `Path.replace()` to publish the completed contract. On any exception remove the temporary file and leave an existing destination unchanged.

The generated JSON must contain the following exact identity and status fields in sorted, indented output. `source.files` additionally contains every allowlisted path mapped to its calculated SHA-256.

```json
{
  "version": 1,
  "route": "qnn_aligned_fixed_a16_v1",
  "source": {"commit": "52aae82b78f806693c5601d2700bf591087a5c32"},
  "scenarios": {
    "short_l0": {"encoding_source": "c512_l0", "status": "PARSED"},
    "short_stateful": {"encoding_source": "c512_stateful", "status": "PARSED"},
    "long_stateful": {"encoding_source": "c4096_stateful", "status": "PARSED"},
    "long_l0_control": {"encoding_source": "c4096_l0", "status": "CONTROL_ONLY"},
    "prefill": {"status": "ENCODING_UNRESOLVED"}
  },
  "converted_kv": {
    "c512": {"k": {"dtype": "UFIXED_POINT_8", "scale": 0.10740100592374802, "offset": -116}, "v": {"dtype": "UFIXED_POINT_8", "scale": 0.034799523651599884, "offset": -122}},
    "c4096": {"k": {"dtype": "UFIXED_POINT_8", "scale": 0.12299872934818268, "offset": -119}, "v": {"dtype": "UFIXED_POINT_8", "scale": 0.043617505580186844, "offset": -134}}
  },
  "rounding": {"activation": "ROUNDING_UNRESOLVED", "weight": "DOCUMENTED_CANDIDATE"},
  "evidence": {"qnn_raw": "EVIDENCE_MISSING"},
  "legacy_performance": {"profile": "legacy_burst_no_polling", "short_ms": 679.945, "short_status": "NUMERIC_REJECTED", "long_ms": 923.138}
}
```

Constants must enumerate q/k/v bias, both RMS gamma, both RMS bias reshape, `rope_sign`, `attention_scale`, `o_in_zero`, `gqa_repeat`, and seven projection weights. Record separate `dtype_status`, `encoding_status`, and `code_status`; do not synthesize missing offset or per-row scales.

- [ ] **Step 4: Generate and check in the normalized contract**

Run:

```bash
python3 tools/import_qnn_numeric_contract.py \
  --source-repo /home/maxin/Code/QNN/QCS8550_Decoder_Quant \
  --commit 52aae82b78f806693c5601d2700bf591087a5c32 \
  --output contracts/qnn_aligned_numeric.json
```

Run the same command to a temporary file and compare it byte-for-byte with the checked-in JSON.

- [ ] **Step 5: Keep routine tests independent of the sibling repository**

Add a unit test that loads `contracts/qnn_aligned_numeric.json`, verifies the frozen commit, scenario statuses, constant names, 679.945/923.138 values and `NUMERIC_REJECTED`, without invoking Git on the sibling repository. `tests/run_all.sh` continues to use standard unittest discovery; add no sibling path environment variable.

- [ ] **Step 6: Run tests and commit**

Run: `python3 -m unittest tests.test_import_qnn_numeric_contract -v`

Expected: PASS.

```bash
git add tools/import_qnn_numeric_contract.py tests/test_import_qnn_numeric_contract.py contracts/qnn_aligned_numeric.json
git commit -m "feat: import frozen QNN numeric contract"
```

### Task 3: QNN Raw Evidence Verifier

**Files:**
- Create: `tools/qnn_evidence.py`
- Create: `tests/unit/test_qnn_evidence.py`
- Modify: `contracts/acceptance.md`

**Interfaces:**
- Produces: `extract(archive: Path, target: Path) -> None`
- Produces: `verify(archive: Path, manifest: Path) -> dict`
- CLI: `python3 tools/qnn_evidence.py verify ARCHIVE`

- [ ] **Step 1: Write failing archive verification tests**

Create small tar.gz fixtures containing `metadata.json`, `files.sha256`, and payload files. Require manifest registration under `qnn-evidence/<archive.name>`. Reject symlinks, directories as declared payloads, absolute/parent traversal paths, duplicate hash entries, missing payloads, payload hash mismatch, archive hash mismatch, wrong manifest prefix, and missing metadata fields.

```json
{
  "version": 1,
  "source_commit": "52aae82b78f806693c5601d2700bf591087a5c32",
  "graph_id": "decoder_layer_12",
  "device": {"product": "kalama", "fingerprint": "qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys"},
  "contents": ["weights", "constants", "boundaries"]
}
```

- [ ] **Step 2: Run the focused test and confirm failure**

Run: `python3 -m unittest tests.unit.test_qnn_evidence -v`

Expected: FAIL because `tools/qnn_evidence.py` does not exist.

- [ ] **Step 3: Implement safe extraction and hash-only verification**

Reuse `parse_hashes`, `manifest_group`, and `digest`; do not import `summarize` and do not require an acceptance PASS. `verify()` returns parsed metadata only after archive identity, safe members, `files.sha256`, and every payload hash pass.

- [ ] **Step 4: Document the separation from device PASS evidence**

In `contracts/acceptance.md`, state that `tools/qnn_evidence.py` proves archive identity and internal integrity only; numerical qualification is a later explicit consumer decision.

- [ ] **Step 5: Run tests and commit**

Run: `python3 -m unittest tests.unit.test_qnn_evidence tests.unit.test_evidence -v`

Expected: PASS.

```bash
git add tools/qnn_evidence.py tests/unit/test_qnn_evidence.py contracts/acceptance.md
git commit -m "feat: verify QNN raw evidence archives"
```

### Task 4: Route Identity and Acceptance Dispatch

**Files:**
- Modify: `scripts/build.sh`
- Modify: `tools/summarize.py`
- Create: `contracts/qnn_aligned_acceptance.json`
- Modify: `tests/test_build_contract.py`
- Modify: `tests/unit/test_summarize.py`

**Interfaces:**
- `build-identity.txt` adds `route dynamic_a16_v1` and `performance_profile regression_default`.
- Produces: `read_build_identity(raw: Path) -> Dict[str, str]`
- Produces: `select_acceptance(route: str) -> Path`

- [ ] **Step 1: Add failing build identity tests**

Require the default build script to emit exact route/profile lines. Keep `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` rejected in stage 0 so an unused macro cannot mislabel dynamic code as fixed-route code.

- [ ] **Step 2: Add failing summarize dispatch tests**

Update the fake bundle identity to include route/profile. Test: missing route fails `build`; unknown route fails `build`; dynamic route with any `-DDECODER_BLOCK_` flag still fails; fixed route selects `contracts/qnn_aligned_acceptance.json` and reports `contract.not_ready` rather than passing; route/flag mismatch fails.

- [ ] **Step 3: Run focused tests and confirm failure**

Run: `python3 -m unittest tests.test_build_contract tests.unit.test_summarize -v`

Expected: FAIL because route fields and dispatch do not exist.

- [ ] **Step 4: Write default route identity and factor build validation**

Add these fields before flags in `build-identity.txt`:

```text
route dynamic_a16_v1
performance_profile regression_default
```

Refactor `check_build()` to return the parsed identity dictionary after source and executable checks. Do not weaken existing default-build flag rejection.

- [ ] **Step 5: Add the fixed-route not-ready contract and dispatch**

Create:

```json
{
  "version": 1,
  "route": "qnn_aligned_fixed_a16_v1",
  "status": "NOT_READY",
  "reason": "numeric_reference_and_device_route_not_implemented"
}
```

When this route is encountered in a synthetic test bundle, `summarize.py` must select this file and fail closed before accuracy/performance comparison. Stage 3 will enable the build flag and replace `NOT_READY` with the complete fixed-route acceptance schema.

- [ ] **Step 6: Run tests and commit**

Run: `python3 -m unittest tests.test_build_contract tests.unit.test_summarize tests.unit.test_evidence -v`

Expected: PASS.

```bash
git add scripts/build.sh tools/summarize.py contracts/qnn_aligned_acceptance.json tests/test_build_contract.py tests/unit/test_summarize.py
git commit -m "feat: bind result bundles to implementation routes"
```

### Task 5: Route-Aware QNN Target Contract v2

**Files:**
- Modify: `contracts/qnn_target.json`
- Modify: `tools/summarize.py`
- Modify: `tests/unit/test_summarize.py`
- Modify: `contracts/acceptance.md`
- Modify: `docs/qnn-target-collection.md`

**Interfaces:**
- Produces: `judge_qnn_targets(route: str, performance_profile: str, scene_p50: Dict[str, float], contract: dict) -> List[tuple]`
- Status order: route mismatch -> `TARGET_NOT_APPLICABLE`; incomplete qualification/profile/baseline/gap -> `TARGET_PENDING`; otherwise `TARGET_MET` or `TARGET_MISSED`.

- [ ] **Step 1: Add failing target-order tests**

Cover dynamic route returning `TARGET_NOT_APPLICABLE` for every scene, fixed route with null gap returning `TARGET_PENDING`, fixed route with unqualified scene returning `TARGET_PENDING`, profile mismatch returning `TARGET_PENDING`, and qualified values using `limit = baseline_ms * (1 + allowed_gap)`.

```python
self.assertEqual(status("dynamic_a16_v1", "regression_default"), "TARGET_NOT_APPLICABLE")
self.assertEqual(status("qnn_aligned_fixed_a16_v1", "balanced", gap=None), "TARGET_PENDING")
self.assertEqual(status("qnn_aligned_fixed_a16_v1", "balanced", gap=0.05,
                        baseline=100.0, observed=105.0), "TARGET_MET")
```

- [ ] **Step 2: Run the focused tests and confirm failure**

Run: `python3 -m unittest tests.unit.test_summarize -v`

Expected: FAIL because the current contract has a global 0.10 gap and no route/profile fields.

- [ ] **Step 3: Replace `qnn_target.json` with the v2 shape**

Use `subject_route: qnn_aligned_fixed_a16_v1`. Add `profiles.balanced.allowed_gap` and `profiles.latency.allowed_gap`, both `null`. Keep the two historical measurements under `legacy_candidates.legacy_burst_no_polling`, with short status `NUMERIC_REJECTED`, long status `QUALIFICATION_PENDING`, prefill baseline null, and the committed formal report path/SHA-256. Do not retain a global `allowed_gap`.

- [ ] **Step 4: Implement ordered target judgement**

Extract target judgement from `summarize()` into `judge_qnn_targets()`. Ensure target status never changes the regression acceptance PASS/FAIL. Continue recording the target contract SHA-256 in every output row.

- [ ] **Step 5: Synchronize Chinese documentation**

Update `contracts/acceptance.md` and `docs/qnn-target-collection.md` to describe both routes, both profiles, `qnn-evidence/`, the null gap state, short 9/512 rejection, and the new formula. Remove requirements that directly apply dynamic `2e-4` and FP32 K/V byte identity to the fixed route.

- [ ] **Step 6: Run tests and commit**

Run: `python3 -m unittest tests.unit.test_summarize -v`

Expected: PASS.

```bash
git add contracts/qnn_target.json tools/summarize.py tests/unit/test_summarize.py contracts/acceptance.md docs/qnn-target-collection.md
git commit -m "feat: make QNN targets route and profile aware"
```

### Task 6: Stage 0 Verification and Documentation Gate

**Files:**
- Modify only if verification exposes a defect in the files changed by Tasks 1-5.

**Interfaces:**
- Produces: a clean Stage 0 test result and a checked-in contract that does not require the sibling repository at runtime.

- [ ] **Step 1: Verify repository formatting and forbidden placeholders**

Run:

```bash
git diff --check
rg -n 'TBD|TODO|适当|类似' contracts/qnn_aligned_numeric.json contracts/qnn_aligned_acceptance.json contracts/acceptance.md docs/qnn-target-collection.md tools/import_qnn_numeric_contract.py tools/qnn_evidence.py
```

Expected: `git diff --check` exits 0; placeholder scan has no matches.

- [ ] **Step 2: Prove routine tests do not access the sibling repository**

Temporarily pass a nonexistent source path only to the importer CLI and confirm it fails; then run the checked-in contract tests without any source path environment variable.

Run:

```bash
python3 tools/import_qnn_numeric_contract.py --source-repo /nonexistent --commit 52aae82b78f806693c5601d2700bf591087a5c32 --output build/should-not-exist.json
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

Expected: the importer command exits nonzero and creates no output; unittest passes.

- [ ] **Step 3: Run the full repository suite**

Run: `bash tests/run_all.sh`

Expected: all Python, call-guard, and attention tests pass.

- [ ] **Step 4: Verify changed-file scope and commit any verification-only fix**

Run: `git status --short` and confirm unrelated pre-existing worktree changes remain outside all Stage 0 commits. If Tasks 1-5 already left no Stage 0 changes, do not create an empty commit.

## Follow-On Plans

After Stage 0 passes, create separate plans in this order:

1. Stage 1 numeric reference: U16/U8/S8/S32 primitives, candidate constants, split MatMul/Add, encoded KV transaction, weight audit.
2. Stage 2 QNN evidence acquisition: controlled QNN export, `qnn-evidence/` archive, rounding qualification, first-divergence locator.
3. Stage 3 device route and performance: enable `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16`, implement fixed-route DSP/host path, freeze fixed acceptance, collect balanced/latency QNN and implementation results.
