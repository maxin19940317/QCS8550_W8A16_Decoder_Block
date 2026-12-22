# V0.3.1 validation — actual dual-suite checks

Date: 2026-12-21. This validation covers the V0.3.0 unified Skill Library plus the R15 `R14-P2-01` CLI contract alignment (`profile_tsv.py` canonical `--kv-length`, rejecting `--layer`) and deterministic probe hardening (`ondevice_thermal_monotonic.c`, `analyze_sustained_monotonic.py`, `target_concurrency_vtcm_probe.c`).

## Dual-suite unit tests (actual)

### 1. Skill Library suite
Command: `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s .agents/tests -v`

```text
Ran 19 tests in 0.341s

OK
```

### 2. Repository `profile_tsv.py` contract suite
Command: `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest tests/common/unit/test_profile_tsv.py -v`

```text
test_kv_length_and_warmup_filter (tests.common.unit.test_profile_tsv.ProfileTsvTest) ... ok
test_kv_length_requires_l_column (tests.common.unit.test_profile_tsv.ProfileTsvTest) ... ok
test_layer_is_not_an_alias_for_kv_length (tests.common.unit.test_profile_tsv.ProfileTsvTest) ... ok

----------------------------------------------------------------------
Ran 3 tests in 0.230s

OK
```

### 3. Repository layout & build contract
- `tools/common/check_repository.py`: `repository layout: PASS`
- `tests/common/test_build_contract.py`: `Ran 48 tests ... OK`
- `.agents/manifest.sha256` integrity verified via `.agents/tools/build_identity_verify.py --root .agents .agents/manifest.sha256`.

## Scope limitations

- 32 behavioral eval scenarios under `.agents/evals/scenarios.json` are specified and route-checked by `test_eval_routes`, NOT executed in an automated LLM harness; no agent pass rate is claimed.
- Skill Library validation does not substitute for target Hexagon v73 builds, QNN 17-node dumps, strict external runtime stack budgets, or real-device acceptance. Production promotion remains governed by the repository's P1 closure gates.
- `manifest.sha256` verifies integrity of listed `.agents/` files (excluding itself); it is not a cryptographic signature.
