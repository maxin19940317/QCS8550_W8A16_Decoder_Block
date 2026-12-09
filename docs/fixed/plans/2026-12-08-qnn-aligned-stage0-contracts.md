# QNN Aligned Stage 0 Contracts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立 QNN 固定编码路线所需的证据命名空间、冻结来源契约、route 身份、独立验收分派和 route-aware 性能目标判定，同时保持当前动态路线行为不变。

**Architecture:** 阶段 0 只建立可验证的契约和身份链，不实现固定编码 DSP kernel。维护工具从兄弟仓库固定提交导出规范化 JSON；日常测试只使用已提交 JSON。设备结果由 `build-identity.txt` 中的显式 route 选择验收契约，QNN 原始证据使用独立归档验证器，不复用本仓库 PASS 设备证据流程。

**Tech Stack:** Python 3 标准库、`unittest`、Bash、JSON、TSV、Git object access。

**Spec:** `docs/fixed/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md`

## Global Constraints

- 默认路线保持 `dynamic_a16_v1`，本阶段不启用 `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` 构建。
- `run_all.sh` 不依赖兄弟仓库、QNN SDK、设备或仓库外归档存在。
- 只从兄弟仓库提交 `52aae82b78f806693c5601d2700bf591087a5c32` 读取允许文件。
- `evidence/` 只表示通过本仓库验收门的设备归档；QNN 原始证据使用 `qnn-evidence/`。
- 文档使用中文；文档数字必须与机器契约和固定来源一致。
- 每个任务单独提交，不暂存任务文件列表之外的工作区改动。

## File Map

- `tools/common/verify_bundle.py`: manifest 语法和分类读取 API。
- `tools/fixed/import_qnn_numeric_contract.py`: 维护者使用的固定提交导入器。
- `contracts/fixed/qnn_aligned_numeric.json`: 已提交、运行时独立于兄弟仓库的规范化数值契约。
- `tools/fixed/qnn_evidence.py`: QNN 原始证据归档的结构和哈希验证器。
- `scripts/build.sh`: 默认构建身份写入 route 和 performance profile。
- `tools/common/summarize.py`: route 校验、验收契约分派和 QNN 目标判定。
- `contracts/fixed/qnn_aligned_acceptance.json`: 固定路线未就绪契约，阶段 1/3 再冻结数值门。
- `contracts/fixed/qnn_target.json`: route/profile-aware 的 QNN 目标契约 v2。
- `contracts/dynamic/acceptance.md`, `docs/fixed/qnn-target-collection.md`: 人可读契约同步。
- `tests/fixed/test_import_qnn_numeric_contract.py`: 固定来源导入和 fail-closed 测试。
- `tests/fixed/unit/test_qnn_evidence.py`: QNN 归档安全性、manifest 绑定和哈希测试。
- `tests/common/unit/test_evidence.py`, `tests/common/unit/test_summarize.py`, `tests/common/test_build_contract.py`: 现有行为回归和新身份测试。

---

### Task 1: Manifest Namespaces

**Files:**
- Modify: `tools/common/verify_bundle.py`
- Modify: `tests/common/unit/test_evidence.py`
- Modify: `artifacts/manifest.sha256`
- Modify: `contracts/dynamic/acceptance.md`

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

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest unit.test_evidence -v`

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

Update `contracts/dynamic/acceptance.md` so only bare entries are pushed to the device, `evidence/` retains PASS semantics, and `source/` plus `qnn-evidence/` are not accepted by `tools/common/evidence.py`.

- [ ] **Step 5: Run tests and commit**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest unit.test_evidence unit.test_summarize -v`

Expected: PASS.

```bash
git add tools/common/verify_bundle.py tests/common/unit/test_evidence.py artifacts/manifest.sha256 contracts/dynamic/acceptance.md
git commit -m "feat: separate manifest evidence namespaces"
```

### Task 2: Frozen QNN Numeric Contract Importer

**Files:**
- Create: `tools/fixed/import_qnn_numeric_contract.py`
- Create: `tests/fixed/test_import_qnn_numeric_contract.py`
- Create: `contracts/fixed/qnn_aligned_numeric.json`

**Interfaces:**
- Produces: `git_bytes(repo: Path, commit: str, path: str) -> bytes`
- Produces: `parse_activation_tsv(data: bytes) -> List[dict]`
- Produces: `parse_converted8_tsv(data: bytes) -> List[dict]`
- Produces: `build_contract(repo: Path, commit: str) -> dict`
- Produces: `write_contract(path: Path, contract: dict) -> None` with atomic replace
- CLI: `python3 tools/fixed/import_qnn_numeric_contract.py --source-repo /home/maxin/Code/QNN/QCS8550_Decoder_Quant --commit 52aae82b78f806693c5601d2700bf591087a5c32 --output contracts/fixed/qnn_aligned_numeric.json`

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

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest test_import_qnn_numeric_contract -v`

Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement the importer with a fixed allowlist**

Set `SOURCE_COMMIT` to the frozen 40-character SHA. The allowlist must include the three signed direction documents, four activation TSVs, both converted8 TSVs, both classes TSVs, `position0.md`, `position0-constants.tsv`, `stateful_qref.py`, and the committed formal report. Read every file through `git show <commit>:<path>` and record SHA-256 in `source.files`; assert the three direction-document hashes and formal-report hash equal the values frozen in the spec.

Write JSON to a sibling temporary file opened with exclusive creation, flush and close it, then use `Path.replace()` to publish the completed contract. On any exception remove the temporary file and leave an existing destination unchanged.

The generated JSON must contain the following exact identity and status fields in sorted, indented output. `source.files` additionally contains every allowlisted path mapped to its calculated SHA-256. `activation_encodings` contains every row of all four activation TSVs: C512/C4096 stateful each contain 58 tensors, and C512/C4096 L0 each contain 50 tensors. Every row records `dtype: UFIXED_POINT_16`, numeric `scale`, integer `offset`, `class`, and `root`; inherited entries retain their own row and resolve to one root.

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
  "activation_encodings": {
    "short_stateful": {
      "tensor_count": 58,
      "tensors": {
        "hidden_in": {"dtype": "UFIXED_POINT_16", "class": "own", "root": "hidden_in", "scale": 0.0003062864998355508, "offset": -28956},
        "av_t": {"dtype": "UFIXED_POINT_16", "class": "inherited", "root": "av", "scale": 0.00011428508150856942, "offset": -33341}
      }
    }
  },
  "converted_kv": {
    "c512": {"k": {"dtype": "UFIXED_POINT_8", "scale": 0.10740100592374802, "offset": -116}, "v": {"dtype": "UFIXED_POINT_8", "scale": 0.034799523651599884, "offset": -122}},
    "c4096": {"k": {"dtype": "UFIXED_POINT_8", "scale": 0.12299872934818268, "offset": -119}, "v": {"dtype": "UFIXED_POINT_8", "scale": 0.043617505580186844, "offset": -134}}
  },
  "boundaries": {
    "short_stateful": {
      "q": [{"name": "q_matmul_split", "operation": "MatMul", "encoding_ref": "short_stateful.q_matmul_split"}, {"name": "q", "operation": "BiasAdd", "bias": "q_bias", "encoding_ref": "short_stateful.q"}],
      "k": [{"name": "k_matmul_split", "operation": "MatMul", "encoding_ref": "short_stateful.k_matmul_split"}, {"name": "k", "operation": "BiasAdd", "bias": "k_bias", "encoding_ref": "short_stateful.k"}],
      "v": [{"name": "v_matmul_split", "operation": "MatMul", "encoding_ref": "short_stateful.v_matmul_split"}, {"name": "v", "operation": "BiasAdd", "bias": "v_bias", "encoding_ref": "short_stateful.v"}]
    }
  },
  "rounding": {"activation": "ROUNDING_UNRESOLVED", "weight": "DOCUMENTED_CANDIDATE"},
  "missing_evidence": [
    {"id": "weights.q.codes", "kind": "QNN_RAW_EVIDENCE", "status": "EVIDENCE_MISSING", "required_for": "weight_rounding_qualification", "reason": "raw QNN weight bytes are not committed"},
    {"id": "constants.rms1_gamma.encoding", "kind": "QNN_RAW_EVIDENCE", "status": "EVIDENCE_MISSING", "required_for": "constant_encoding_qualification", "reason": "full scale and offset are unavailable"},
    {"id": "boundaries.short_stateful.q_matmul_split", "kind": "QNN_RAW_EVIDENCE", "status": "EVIDENCE_MISSING", "required_for": "first_divergence", "reason": "raw boundary tensor is unavailable"}
  ],
  "legacy_performance": {"profile": "legacy_burst_no_polling", "short_ms": 679.945, "short_status": "NUMERIC_REJECTED", "long_ms": 923.138}
}
```

The `short_stateful` excerpt above is not a reduced contract: the generated file must contain all four scenario maps and all rows, with `tensor_count` checked against the map length. Boundaries must be emitted for every resolved scenario and each `encoding_ref` must resolve to an entry in that scenario's activation map.

Constants must enumerate q/k/v bias, both RMS gamma, both RMS bias reshape, `rope_sign`, `attention_scale`, `o_in_zero`, `gqa_repeat`, and seven projection weights. Record separate `dtype_status`, `encoding_status`, and `code_status`; do not synthesize missing offset or per-row scales.

Generate `missing_evidence` deterministically from the full inventory, not from the three illustrative rows above. It must include `codes` and `per_row_scales` for all seven weights; `encoding` and `codes` for every quantized constant whose complete values are unavailable; raw final/boundary tensors for short and long; activation and weight rounding evidence; and T512 encodings/tensors. Each row has `id`, `kind`, `status`, `required_for`, and `reason`.

- [ ] **Step 4: Generate and check in the normalized contract**

Run:

```bash
python3 tools/fixed/import_qnn_numeric_contract.py \
  --source-repo /home/maxin/Code/QNN/QCS8550_Decoder_Quant \
  --commit 52aae82b78f806693c5601d2700bf591087a5c32 \
  --output contracts/fixed/qnn_aligned_numeric.json
```

Run the same command to a temporary file and compare it byte-for-byte with the checked-in JSON.

- [ ] **Step 5: Keep routine tests independent of the sibling repository**

Add a unit test that loads `contracts/fixed/qnn_aligned_numeric.json`, verifies the frozen commit, exact activation tensor counts 58/58/50/50, representative own/inherited rows, q/k/v MatMul-plus-BiasAdd boundaries, the complete constant-name set, nonempty required `missing_evidence` IDs, 679.945/923.138 values and `NUMERIC_REJECTED`, without invoking Git on the sibling repository. `tests/run_all.sh` continues to use standard unittest discovery; add no sibling path environment variable.

- [ ] **Step 6: Run tests and commit**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest test_import_qnn_numeric_contract -v`

Expected: PASS.

```bash
git add tools/fixed/import_qnn_numeric_contract.py tests/fixed/test_import_qnn_numeric_contract.py contracts/fixed/qnn_aligned_numeric.json
git commit -m "feat: import frozen QNN numeric contract"
```

### Task 3: QNN Raw Evidence Verifier

**Files:**
- Create: `tools/fixed/qnn_evidence.py`
- Create: `tests/fixed/unit/test_qnn_evidence.py`
- Modify: `contracts/dynamic/acceptance.md`

**Interfaces:**
- Produces: `extract(archive: Path, target: Path) -> None`
- Produces: `verify(archive: Path, manifest: Path) -> dict`
- CLI: `python3 tools/fixed/qnn_evidence.py verify ARCHIVE`

- [ ] **Step 1: Write failing archive verification tests**

Create small tar.gz fixtures containing `metadata.json`, `files.sha256`, and payload files. Require manifest registration under `qnn-evidence/<archive.name>`. Reject symlinks, directories as declared payloads, absolute/parent traversal paths, duplicate hash entries, missing payloads, payload hash mismatch, archive hash mismatch, wrong manifest prefix, missing input hashes, duplicate `(scenario, name)` tensors, non-positive shape dimensions, unsupported dtype, absent encoding fields, and tensor files not listed in `files.sha256`.

```json
{
  "version": 1,
  "source_commit": "52aae82b78f806693c5601d2700bf591087a5c32",
  "graph_id": "decoder_layer_12",
  "graph_version": "qnn-context-binary-v1",
  "graph_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "device": {"product": "kalama", "fingerprint": "qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys"},
  "inputs": {
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "hidden_short.f32": "500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c"
  },
  "tensors": [
    {
      "scenario": "short_stateful",
      "name": "q_matmul_split",
      "file": "tensors/short_stateful/q_matmul_split.u16",
      "shape": [1, 896],
      "dtype": "UFIXED_POINT_16",
      "encoding": {"scale": 0.0001, "offset": -32768}
    }
  ]
}
```

The all-`a` graph hash is a synthetic valid hash used only by the unit-test fixture. Real archives must record the calculated hash of their graph/context artifact and the verifier must compare it with the matching payload entry in `files.sha256`.

- [ ] **Step 2: Run the focused test and confirm failure**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest unit.test_qnn_evidence -v`

Expected: FAIL because `tools/fixed/qnn_evidence.py` does not exist.

- [ ] **Step 3: Implement safe extraction and hash-only verification**

Reuse `parse_hashes`, `manifest_group`, and `digest`; do not import `summarize` and do not require an acceptance PASS. `verify()` returns parsed metadata only after archive identity, safe members, `files.sha256`, every payload hash, lowercase 64-hex input hashes, and every tensor record pass. Require `scenario`, `name`, `file`, positive integer `shape`, supported `dtype`, and dtype-appropriate encoding: affine integer tensors require finite positive `scale` plus integer `offset`; per-row weights require a scale-file reference; INDEX tensors explicitly use `encoding: null`.

- [ ] **Step 4: Document the separation from device PASS evidence**

In `contracts/dynamic/acceptance.md`, state that `tools/fixed/qnn_evidence.py` proves archive identity and internal integrity only; numerical qualification is a later explicit consumer decision.

- [ ] **Step 5: Run tests and commit**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest unit.test_qnn_evidence unit.test_evidence -v`

Expected: PASS.

```bash
git add tools/fixed/qnn_evidence.py tests/fixed/unit/test_qnn_evidence.py contracts/dynamic/acceptance.md
git commit -m "feat: verify QNN raw evidence archives"
```

### Task 4: Route Identity and Acceptance Dispatch

**Files:**
- Modify: `scripts/build.sh`
- Modify: `tools/common/summarize.py`
- Create: `contracts/fixed/qnn_aligned_acceptance.json`
- Modify: `tests/common/test_build_contract.py`
- Modify: `tests/common/unit/test_summarize.py`

**Interfaces:**
- `build-identity.txt` adds `route dynamic_a16_v1` and `performance_profile regression_default`.
- Produces: `read_build_identity(raw: Path) -> Tuple[Dict[str, str], bool]`, where the bool marks a legacy identity with inferred route
- Preserves: `check_build(raw: Path, identity: Dict[str, str]) -> str` returning only the 40-character source commit for the existing `build` verdict row
- Produces: `select_acceptance(route: str) -> Path`

- [ ] **Step 1: Add failing build identity tests**

Require the default build script to emit exact route/profile lines. Keep `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` rejected in stage 0 so an unused macro cannot mislabel dynamic code as fixed-route code.

- [ ] **Step 2: Add failing summarize dispatch tests**

Update the new fake bundle identity to include route/profile, and add a separate legacy fixture without either field. Test: legacy identity with no `-DDECODER_BLOCK_` flag is inferred as `dynamic_a16_v1`/`regression_default` and its `build` verdict row is byte-identical to the pre-change row; missing route with a variant flag fails; unknown explicit route fails; dynamic route with any `-DDECODER_BLOCK_` flag fails; fixed route selects `contracts/fixed/qnn_aligned_acceptance.json` and reports `contract.not_ready` rather than passing; route/flag mismatch fails.

- [ ] **Step 3: Run focused tests and confirm failure**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest test_build_contract unit.test_summarize -v`

Expected: FAIL because route fields and dispatch do not exist.

- [ ] **Step 4: Write default route identity and factor build validation**

Add these fields before flags in `build-identity.txt`:

```text
route dynamic_a16_v1
performance_profile regression_default
```

Add `read_build_identity()` before contract selection. If both route and performance profile are absent and neither flag field contains `-DDECODER_BLOCK_`, infer `dynamic_a16_v1` and `regression_default`; this is the only legacy inference. If either identity field is present alone, or legacy flags contain a route variant, fail closed.

Keep `check_build()` responsible for source, flag and executable validation, and keep its return value exactly the 40-character source commit. Pass the separately parsed identity into it instead of returning the identity dictionary. This preserves the existing `build` row's `observed` column and allows archived `verdict.tsv` files to remain byte-identical.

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

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest test_build_contract unit.test_summarize unit.test_evidence -v`

Expected: PASS.

```bash
git add scripts/build.sh tools/common/summarize.py contracts/fixed/qnn_aligned_acceptance.json tests/common/test_build_contract.py tests/common/unit/test_summarize.py
git commit -m "feat: bind result bundles to implementation routes"
```

### Task 5: Route-Aware QNN Target Contract v2

**Files:**
- Modify: `contracts/fixed/qnn_target.json`
- Modify: `tools/common/summarize.py`
- Modify: `tests/common/unit/test_summarize.py`
- Modify: `contracts/dynamic/acceptance.md`
- Modify: `docs/fixed/qnn-target-collection.md`

**Interfaces:**
- Produces: `judge_qnn_targets(route: str, performance_profile: str, scene_p50: Dict[str, float], contract: dict, registered_qnn_evidence: Dict[str, str]) -> List[tuple]`
- Status order: route mismatch -> `TARGET_NOT_APPLICABLE`; incomplete qualification/profile/baseline/gap -> `TARGET_PENDING`; otherwise `TARGET_MET` or `TARGET_MISSED`.

- [ ] **Step 1: Add failing target-order tests**

Cover dynamic route returning `TARGET_NOT_APPLICABLE` for every scene, fixed route with null gap returning `TARGET_PENDING`, fixed route with unqualified scene returning `TARGET_PENDING`, profile mismatch returning `TARGET_PENDING`, missing/unregistered evidence returning `TARGET_PENDING`, and fully qualified registered values using `limit = baseline_ms * (1 + allowed_gap)`.

```python
self.assertEqual(status("dynamic_a16_v1", "regression_default"), "TARGET_NOT_APPLICABLE")
self.assertEqual(status("qnn_aligned_fixed_a16_v1", "balanced", gap=None), "TARGET_PENDING")
self.assertEqual(status("qnn_aligned_fixed_a16_v1", "balanced", gap=0.05,
                        baseline=100.0, observed=105.0), "TARGET_MET")
```

- [ ] **Step 2: Run the focused tests and confirm failure**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest unit.test_summarize -v`

Expected: FAIL because the current contract has a global 0.10 gap and no route/profile fields.

- [ ] **Step 3: Replace `qnn_target.json` with the v2 shape**

Replace the contract with this complete v2 shape. Formal targets live at `profiles.<profile>.scenes.<scene>`; historical measurements never populate those baseline fields automatically.

```json
{
  "version": 2,
  "policy": "informational_until_qualified",
  "subject_route": "qnn_aligned_fixed_a16_v1",
  "profiles": {
    "balanced": {
      "allowed_gap": null,
      "scenes": {
        "short": {"baseline_ms": null, "qualified": false, "qualification": {"identity": "PENDING", "numeric": "PENDING", "collection": "PENDING"}, "evidence": null},
        "long": {"baseline_ms": null, "qualified": false, "qualification": {"identity": "PENDING", "numeric": "PENDING", "collection": "PENDING"}, "evidence": null},
        "prefill": {"baseline_ms": null, "qualified": false, "qualification": {"identity": "PENDING", "numeric": "PENDING", "collection": "PENDING"}, "evidence": null}
      }
    },
    "latency": {
      "allowed_gap": null,
      "scenes": {
        "short": {"baseline_ms": null, "qualified": false, "qualification": {"identity": "PENDING", "numeric": "PENDING", "collection": "PENDING"}, "evidence": null},
        "long": {"baseline_ms": null, "qualified": false, "qualification": {"identity": "PENDING", "numeric": "PENDING", "collection": "PENDING"}, "evidence": null},
        "prefill": {"baseline_ms": null, "qualified": false, "qualification": {"identity": "PENDING", "numeric": "PENDING", "collection": "PENDING"}, "evidence": null}
      }
    }
  },
  "legacy_candidates": {
    "legacy_burst_no_polling": {
      "profile_qualified": false,
      "source_report": {"path": "docs/validation/2026-12-07-qnn-phase0-3c-step-d-formal-d2/report.md", "sha256": "8ae7c1b7153cf88ad06585a405044e40d498d95ed609fe171f48afbd1c10c492"},
      "scenes": {
        "short": {"baseline_ms": 679.945, "status": "NUMERIC_REJECTED"},
        "long": {"baseline_ms": 923.138, "status": "QUALIFICATION_PENDING"},
        "prefill": {"baseline_ms": null, "status": "NOT_MEASURED"}
      }
    }
  }
}
```

Do not retain a global `allowed_gap`. A formal scene can be used only when `baseline_ms` is finite and positive, `qualified` is true, all three qualification fields are `PASS`, `evidence` names a registered `qnn-evidence/` archive, and the selected profile's `allowed_gap` is non-null.

- [ ] **Step 4: Implement ordered target judgement**

Extract target judgement from `summarize()` into `judge_qnn_targets()`. Ensure target status never changes the regression acceptance PASS/FAIL. Continue recording the target contract SHA-256 in every output row.

- [ ] **Step 5: Synchronize Chinese documentation**

Update `contracts/dynamic/acceptance.md` and `docs/fixed/qnn-target-collection.md` to describe both routes, both profiles, `qnn-evidence/`, the null gap state, short 9/512 rejection, and the new formula. Remove requirements that directly apply dynamic `2e-4` and FP32 K/V byte identity to the fixed route.

- [ ] **Step 6: Run tests and commit**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest unit.test_summarize -v`

Expected: PASS.

```bash
git add contracts/fixed/qnn_target.json tools/common/summarize.py tests/common/unit/test_summarize.py contracts/dynamic/acceptance.md docs/fixed/qnn-target-collection.md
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
rg -n 'TBD|TODO|适当|类似' contracts/fixed/qnn_aligned_numeric.json contracts/fixed/qnn_aligned_acceptance.json contracts/dynamic/acceptance.md docs/fixed/qnn-target-collection.md tools/fixed/import_qnn_numeric_contract.py tools/fixed/qnn_evidence.py
```

Expected: `git diff --check` exits 0; placeholder scan has no matches.

- [ ] **Step 2: Prove routine tests do not access the sibling repository**

Temporarily pass a nonexistent source path only to the importer CLI and confirm it fails; then run the checked-in contract tests without any source path environment variable.

Run:

```powershell
wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 tools/fixed/import_qnn_numeric_contract.py --source-repo /nonexistent --commit 52aae82b78f806693c5601d2700bf591087a5c32 --output build/should-not-exist.json
wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 -m unittest discover -s tests -p 'test_*.py' -v
```

Expected: the importer command exits nonzero and creates no output; unittest passes.

- [ ] **Step 3: Reverify the current formal evidence archive**

Require `build/reference/reference.sha256` to exist and match the current manifest/reference source. If it is absent, regenerate it first with `tools/dynamic/run_reference.py build/device-inputs build/reference`; `build/device-inputs` must contain the five manifest-bound device inputs.

Run:

```powershell
wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests python3 tools/common/evidence.py verify /home/maxin/Code/QNN/QCS8550_evidence/ee5770b-formal.tar.gz build/reference
```

Expected: `device evidence: PASS`; the regenerated `errors.tsv`, `timing.tsv`, and `verdict.tsv` are byte-identical to the archive.

- [ ] **Step 4: Run the full repository suite**

Run: `wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- env PYTHONPATH=tools:tests bash tests/run_all.sh`

Expected: all Python, call-guard, and attention tests pass.

- [ ] **Step 5: Verify changed-file scope and commit any verification-only fix**

Run: `git status --short` and confirm unrelated pre-existing worktree changes remain outside all Stage 0 commits. If Tasks 1-5 already left no Stage 0 changes, do not create an empty commit.

## Follow-On Plans

After Stage 0 passes, create separate plans in this order:

1. Stage 1 numeric reference: U16/U8/S8/S32 primitives, candidate constants, split MatMul/Add, encoded KV transaction, weight audit.
2. Stage 2 QNN evidence acquisition: controlled QNN export, `qnn-evidence/` archive, rounding qualification, first-divergence locator.
3. Stage 3 device route and performance: enable `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16`, implement fixed-route DSP/host path, freeze fixed acceptance, collect balanced/latency QNN and implementation results.
