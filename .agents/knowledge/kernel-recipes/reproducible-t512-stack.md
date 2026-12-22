# Reproducible SM8550/QCS8550 Fixed-Route T512 Stack (R12–R14)

- **Purpose**: End-to-end procedure to reproduce the R12 frozen baseline (`62.107474 ms` MAX / `69.775677 ms` TURBO), R14 hardened Base (`62.313750 ms` MAX / `69.822865 ms` TURBO), and R14 `QK_VTCM_LUT` experimental candidate (`61.481432 ms` MAX / `69.039088 ms` TURBO) on QCS8550/kalama (`soc_id=603`, Hexagon v73, SDK `6.6.0.0`, Tools `19.0.07`).
- **Scope**: Single quantized W8A16 decoder block (`qnn_aligned_fixed_a16_v1`). Production default promotion remains `BLOCKED` until formal `build` contract and external-symbol stack budgets close.

## 1. Exact Build Flag Stack (`BASE_T512_FLAGS`)

Pass these flags to `bash scripts/build.sh build/<variant_dir> ...`:

```text
-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512
-DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
-DDECODER_BLOCK_FIXED_T512_AV_PANEL -DDECODER_BLOCK_FIXED_T512_KV_PANELS
-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_QK_INTEGER
-DDECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT -DDECODER_BLOCK_FIXED_T512_SCORE_LUT
-DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE -DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
-DDECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT -DDECODER_BLOCK_FIXED_T512_QK_PIPELINE
-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER -DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX
-DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT -DDECODER_BLOCK_FIXED_T512_ROPE_MAP
-DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER
-DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_HVX
-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS -DDECODER_BLOCK_FIXED_T512_INPUT_HVX
-DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD
-DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL -DDECODER_BLOCK_FIXED_T512_FFN_GROUP=4
-DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL -DDECODER_BLOCK_FIXED_T512_AV_ZP0
-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
-DDECODER_BLOCK_FIXED_T512_PROJ_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
-DDECODER_BLOCK_FIXED_T512_RMS_HVX -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM
-DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD -DDECODER_BLOCK_FIXED_T512_RMS_OPT
-DDECODER_BLOCK_FIXED_T512_RMS_CENTERED -DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK
-DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK -DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT
-DDECODER_BLOCK_FIXED_T512_ADD_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=256
-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC -DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
-DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
```

Append exactly one corner flag:
- MAX: `-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX`
- TURBO: `-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO`

Optional single-factor additions:
- R14 retained experimental candidate: `+ -DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT`
- Clean diagnostic profile (NEVER use for release wall-time ABBA): `+ --profile -DDECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS`
- Dedicated RMS subprofile (separate build to avoid inflating `PREP` in main profile): `+ --profile -DDECODER_BLOCK_FIXED_T512_RMS_PROFILE`

## 2. Reproducibility & Provenance Checklist (Mandatory Order)

1. **Freeze single source snapshot BEFORE building**: run `python3 .agents/skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py freeze --root . --output build/<run>/frozen-source.sha256` (`PYTHONDONTWRITEBYTECODE=1`). Never edit tracked sources between ABBA arm builds or TSan.
2. **Host / Sim / TSan gates**: run `check_repository.py`, `test_build_contract.py`, `test_fixed_prefill_destroy.sh`, `test_fixed_lifecycle.sh`, `test_fixed_tsan.sh`, `tests/run_all.sh`, 4-layer lifecycle matrix + 6 mutations, and v73 65,536-index Gather + 8 mutations.
3. **Target build, provenance & concurrency**: build all variants (plus `dynamic_a16_v1` zero-regression via `compare_disassembly.py`), verify `0` SHA-256 mismatches with `verify_frozen_snapshot.py verify --root . --frozen ... --identity ... --tsan ...`, cross-compile `.agents/skills/npu-runtime-engineer/scripts/target_concurrency_vtcm_probe.c` for real-device multi-PD/multi-session/owner-thread validation, and record both `linked_image_status=PASS` (`5840/8192 B` entry, `3280/4096 B` worker) and strict `--require-external-budgets` (`UNVERIFIED`).
4. **Device execution (`tools/common/run_device.py --transport <id>`)**:
   - **Formal 2-scene acceptance**: `--mode formal --scenes short long` into its own directory (NEVER mix `prefill` into the formal directory!), then `tools/common/summarize.py <run_dir> artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz <summary_dir>` -> expect `bundle=PASS`, `6/6` numeric `PASS`, `2/2` repeat `PASS`, `build=FAIL`, `acceptance=FAIL` (preserve honestly).
   - **Clean Base Profile**: run `prefill` on `--profile -DDECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS` build; verify `vtcm_plan_bytes <= 4,194,304` and `vtcm_avail_bytes == 4,194,304` (`4.000 MiB` free).
   - **2×ABBA (`A1 B1 B2 A2` × 2, `n=20/arm`)**: verify `288/288` output tensors byte-exact against CPU Oracle (`prefill.{hidden_out,k,v}.u16`, `next.{hidden_out,k,v}.u16`), analyze with `.agents/tools/abba_analyzer.py`, plus continuous `short` & `long` Decode ABBA (`72/72` parity each).
   - **Unified `CLOCK_MONOTONIC` `1.000 Hz` sustained load**: cross-compile `.agents/skills/npu-power-engineer/scripts/ondevice_thermal_monotonic.c`, run alongside `sustained_runner` (`>= 120 s` Prefill+Next, `>= 90 s` Decode), and audit with `.agents/skills/npu-power-engineer/scripts/analyze_sustained_monotonic.py` -> verify `0.000 s` clock-domain offset, `>= 98%` overlap, `med_dt ~ 1.0000 s`, `0` read errors, `0` missed deadlines.
