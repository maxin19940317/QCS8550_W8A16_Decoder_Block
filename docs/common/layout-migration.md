# 目录重构对照

日期：2026-12-09

仓库里有两套方案：默认的动态 A16 路线（`dynamic_a16_v1`）和对齐 QNN 的固定 A16 路线
（`qnn_aligned_fixed_a16_v1`）。重构前两者的文件平铺在同一批目录里，从路径看不出归属。
重构后 `src/`、`tools/`、`tests/`、`contracts/`、`docs/` 下的每个文件都只属于
`common/`、`dynamic/`、`fixed/` 之一，`tools/common/check_repository.py` 强制检查。

## 归属规则

- `dynamic/`：只被动态路线构建或验证的文件，包括默认 HMX 投影（`linear_hmx.*`）、显式 HVX 参考构建及其探针；
- `fixed/`：只被固定路线构建或验证的文件，包括 QNN 宿主参考和证据工具；
- `common/`：两条路线都用的文件。`run_device.py`、`verify_bundle.py`、`summarize.py` 同时判定
  两条路线的结果包，`decoder_block.h` 和 `linear_hvx.*` 同时被两个 DSP 程序包含，所以都在 `common/`。

## 其他随之改动

- `scripts/build.sh` 按路线选择 `src/<route>/{dsp,host,rpc}`，并把 `src/common` 加入包含路径；
  构建清单（`build-identity.txt`）里的源文件路径随之变化，旧构建目录的清单仍是旧路径；
- 固定路线源文件的包含写法由 `"fixed/fixed_block.h"`、`"../decoder_block.h"` 改为裸文件名，由包含路径解析；
- Python 工具互相按裸模块名导入：每个 `tools/*/*.py` 自行把 `tools/common`、`tools/dynamic`、
  `tools/fixed` 加入 `sys.path`，测试同理；测试包名为 `common`、`dynamic`、`fixed`，
  例如 `python3 -m unittest common.unit.test_summarize`（`PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests`）；
- `docs/superpowers/{plans,specs}` 与 `docs/evidence` 按归属并入 `docs/{dynamic,fixed,common}`；
- `docs/` 下已提交的计划与证据报告里的路径已同步为新路径；`tools/common/export_from_legacy.py`
  和 `artifacts/source-files.sha256` 记录的“来源仓库路径 → 本仓库路径”里，本仓库路径只更新了
  当前仍存在的文件，已不存在的迁移产物保留原样。

## 路径对照

| 旧路径 | 新路径 |
| --- | --- |
| `src/dsp/decoder_block.h` | `src/common/decoder_block.h` |
| `src/dsp/linear_hvx.c` | `src/common/linear_hvx.c` |
| `src/dsp/linear_hvx.h` | `src/common/linear_hvx.h` |
| `src/rpc/qcs_decoder_block.idl` | `src/common/qcs_decoder_block.idl` |
| `src/dsp/decoder_block.c` | `src/dynamic/dsp/decoder_block.c` |
| `src/dsp/attention_hvx.h` | `src/dynamic/dsp/attention_hvx.h` |
| `src/dsp/attention_split.h` | `src/dynamic/dsp/attention_split.h` |
| `src/dsp/ffn_parallel.h` | `src/dynamic/dsp/ffn_parallel.h` |
| `src/dsp/kernels.h` | `src/dynamic/dsp/kernels.h` |
| `src/dsp/worker_pool.h` | `src/dynamic/dsp/worker_pool.h` |
| `src/dsp/quantize_amax.c` | `src/dynamic/dsp/quantize_amax.c` |
| `src/dsp/quantize_values.c` | `src/dynamic/dsp/quantize_values.c` |
| `src/dsp/scale_output.c` | `src/dynamic/dsp/scale_output.c` |
| `src/dsp/linear_hmx.c` | `src/dynamic/dsp/linear_hmx.c` |
| `src/dsp/linear_hmx.h` | `src/dynamic/dsp/linear_hmx.h` |
| `src/host/benchmark.c` | `src/dynamic/host/benchmark.c` |
| `src/host/profile.c` | `src/dynamic/host/profile.c` |
| `src/host/call_guard.h` | `src/dynamic/host/call_guard.h` |
| `src/rpc/service.c` | `src/dynamic/rpc/service.c` |
| `src/dsp/fixed/fixed_attention.c` | `src/fixed/dsp/fixed_attention.c` |
| `src/dsp/fixed/fixed_attention.h` | `src/fixed/dsp/fixed_attention.h` |
| `src/dsp/fixed/fixed_block.c` | `src/fixed/dsp/fixed_block.c` |
| `src/dsp/fixed/fixed_block.h` | `src/fixed/dsp/fixed_block.h` |
| `src/dsp/fixed/fixed_kernels.c` | `src/fixed/dsp/fixed_kernels.c` |
| `src/dsp/fixed/fixed_kernels.h` | `src/fixed/dsp/fixed_kernels.h` |
| `src/dsp/fixed/fixed_profile.h` | `src/fixed/dsp/fixed_profile.h` |
| `src/dsp/fixed/fixed_project.c` | `src/fixed/dsp/fixed_project.c` |
| `src/dsp/fixed/fixed_project.h` | `src/fixed/dsp/fixed_project.h` |
| `src/host/fixed.c` | `src/fixed/host/fixed.c` |
| `src/host/fixed_call.h` | `src/fixed/host/fixed_call.h` |
| `src/rpc/service_fixed.c` | `src/fixed/rpc/service_fixed.c` |
| `tools/evidence.py` | `tools/common/evidence.py` |
| `tools/stack_audit.py` | `tools/common/stack_audit.py` |
| `tools/compare_disassembly.py` | `tools/common/compare_disassembly.py` |
| `tools/check_repository.py` | `tools/common/check_repository.py` |
| `tools/run_device.py` | `tools/common/run_device.py` |
| `tools/verify_bundle.py` | `tools/common/verify_bundle.py` |
| `tools/summarize.py` | `tools/common/summarize.py` |
| `tools/export_from_legacy.py` | `tools/common/export_from_legacy.py` |
| `tools/decoder_block_ref.cpp` | `tools/dynamic/decoder_block_ref.cpp` |
| `tools/prepare_inputs.py` | `tools/dynamic/prepare_inputs.py` |
| `tools/run_profile.py` | `tools/dynamic/run_profile.py` |
| `tools/run_reference.py` | `tools/dynamic/run_reference.py` |
| `tools/adjudicate_qnn_constants.py` | `tools/fixed/adjudicate_qnn_constants.py` |
| `tools/analyze_qnn_reference.py` | `tools/fixed/analyze_qnn_reference.py` |
| `tools/check_fixed_host.py` | `tools/fixed/check_fixed_host.py` |
| `tools/compare_qnn_outputs.py` | `tools/fixed/compare_qnn_outputs.py` |
| `tools/fixed_host.c` | `tools/fixed/fixed_host.c` |
| `tools/import_qnn_numeric_contract.py` | `tools/fixed/import_qnn_numeric_contract.py` |
| `tools/locate_qnn_divergence.py` | `tools/fixed/locate_qnn_divergence.py` |
| `tools/pack_qnn_evidence.py` | `tools/fixed/pack_qnn_evidence.py` |
| `tools/prepare_fixed_inputs.py` | `tools/fixed/prepare_fixed_inputs.py` |
| `tools/qnn_candidates.py` | `tools/fixed/qnn_candidates.py` |
| `tools/qnn_evidence.py` | `tools/fixed/qnn_evidence.py` |
| `tools/qnn_evidence_data.py` | `tools/fixed/qnn_evidence_data.py` |
| `tools/qnn_fixed_ref.cpp` | `tools/fixed/qnn_fixed_ref.cpp` |
| `tools/qnn_fixed/block.hpp` | `tools/fixed/qnn_fixed/block.hpp` |
| `tools/qnn_fixed/codec.hpp` | `tools/fixed/qnn_fixed/codec.hpp` |
| `tools/qnn_fixed/linear.hpp` | `tools/fixed/qnn_fixed/linear.hpp` |
| `tools/run_qnn_reference.py` | `tools/fixed/run_qnn_reference.py` |
| `contracts/weight_format.md` | `contracts/common/weight_format.md` |
| `contracts/activation_format.md` | `contracts/common/activation_format.md` |
| `contracts/decoder_block.md` | `contracts/common/decoder_block.md` |
| `contracts/acceptance.json` | `contracts/dynamic/acceptance.json` |
| `contracts/acceptance.md` | `contracts/dynamic/acceptance.md` |
| `contracts/qnn_aligned_acceptance.json` | `contracts/fixed/qnn_aligned_acceptance.json` |
| `contracts/qnn_aligned_numeric.json` | `contracts/fixed/qnn_aligned_numeric.json` |
| `contracts/qnn_aligned_numeric.md` | `contracts/fixed/qnn_aligned_numeric.md` |
| `contracts/qnn_target.json` | `contracts/fixed/qnn_target.json` |
| `tests/test_build_contract.py` | `tests/common/test_build_contract.py` |
| `tests/test_repository_layout.py` | `tests/common/test_repository_layout.py` |
| `tests/test_export_from_legacy.py` | `tests/common/test_export_from_legacy.py` |
| `tests/unit/test_compare_disassembly.py` | `tests/common/unit/test_compare_disassembly.py` |
| `tests/unit/test_evidence.py` | `tests/common/unit/test_evidence.py` |
| `tests/unit/test_stack_audit.py` | `tests/common/unit/test_stack_audit.py` |
| `tests/unit/test_summarize.py` | `tests/common/unit/test_summarize.py` |
| `tests/unit/test_verify_bundle.py` | `tests/common/unit/test_verify_bundle.py` |
| `tests/test_default_configuration.py` | `tests/dynamic/test_default_configuration.py` |
| `tests/unit/test_attention_hvx.c` | `tests/dynamic/unit/test_attention_hvx.c` |
| `tests/unit/test_attention_hvx.sh` | `tests/dynamic/unit/test_attention_hvx.sh` |
| `tests/unit/test_prepare_inputs.py` | `tests/dynamic/unit/test_prepare_inputs.py` |
| `tests/unit/test_run_reference.py` | `tests/dynamic/unit/test_run_reference.py` |
| `tests/integration/test_call_guard.c` | `tests/dynamic/integration/test_call_guard.c` |
| `tests/integration/test_call_guard.sh` | `tests/dynamic/integration/test_call_guard.sh` |
| `tests/fake_adb/test_run_device.py` | `tests/dynamic/fake_adb/test_run_device.py` |
| `tests/fake_adb/test_run_profile.py` | `tests/dynamic/fake_adb/test_run_profile.py` |
| `tests/hmx_probe/probe.c` | `tests/dynamic/probes/hmx_probe/probe.c` |
| `tests/hmx_probe/run_device.sh` | `tests/dynamic/probes/hmx_probe/run_device.sh` |
| `tests/hmx_probe/run_sim.sh` | `tests/dynamic/probes/hmx_probe/run_sim.sh` |
| `tests/hmx_fault/fault.c` | `tests/dynamic/probes/hmx_fault/fault.c` |
| `tests/hmx_fault/hooks.h` | `tests/dynamic/probes/hmx_fault/hooks.h` |
| `tests/hmx_fault/run_device.sh` | `tests/dynamic/probes/hmx_fault/run_device.sh` |
| `tests/bandwidth_probe/probe.c` | `tests/dynamic/probes/bandwidth_probe/probe.c` |
| `tests/bandwidth_probe/run_device.sh` | `tests/dynamic/probes/bandwidth_probe/run_device.sh` |
| `tests/bandwidth_probe/summarize.py` | `tests/dynamic/probes/bandwidth_probe/summarize.py` |
| `tests/test_import_qnn_numeric_contract.py` | `tests/fixed/test_import_qnn_numeric_contract.py` |
| `tests/unit/test_analyze_qnn_reference.py` | `tests/fixed/unit/test_analyze_qnn_reference.py` |
| `tests/unit/test_fixed_block.c` | `tests/fixed/unit/test_fixed_block.c` |
| `tests/unit/test_fixed_kernels.cpp` | `tests/fixed/unit/test_fixed_kernels.cpp` |
| `tests/unit/test_fixed_route.py` | `tests/fixed/unit/test_fixed_route.py` |
| `tests/unit/test_locate_qnn_divergence.py` | `tests/fixed/unit/test_locate_qnn_divergence.py` |
| `tests/unit/test_pack_qnn_evidence.py` | `tests/fixed/unit/test_pack_qnn_evidence.py` |
| `tests/unit/test_prepare_fixed_inputs.py` | `tests/fixed/unit/test_prepare_fixed_inputs.py` |
| `tests/unit/test_qnn_block.py` | `tests/fixed/unit/test_qnn_block.py` |
| `tests/unit/test_qnn_candidates.py` | `tests/fixed/unit/test_qnn_candidates.py` |
| `tests/unit/test_qnn_codec.cpp` | `tests/fixed/unit/test_qnn_codec.cpp` |
| `tests/unit/test_qnn_codec.sh` | `tests/fixed/unit/test_qnn_codec.sh` |
| `tests/unit/test_qnn_evidence.py` | `tests/fixed/unit/test_qnn_evidence.py` |
| `tests/unit/test_qnn_evidence_use.py` | `tests/fixed/unit/test_qnn_evidence_use.py` |
| `tests/unit/test_qnn_linear.cpp` | `tests/fixed/unit/test_qnn_linear.cpp` |
| `tests/unit/test_run_qnn_reference.py` | `tests/fixed/unit/test_run_qnn_reference.py` |
| `tests/integration/fixed_images.py` | `tests/fixed/integration/fixed_images.py` |
| `tests/integration/fixed_loopback.c` | `tests/fixed/integration/fixed_loopback.c` |
| `tests/integration/test_fixed_service.c` | `tests/fixed/integration/test_fixed_service.c` |
| `tests/integration/test_fixed_service.sh` | `tests/fixed/integration/test_fixed_service.sh` |
| `tests/fake_adb/test_run_fixed.py` | `tests/fixed/fake_adb/test_run_fixed.py` |
| `tests/hmx_fixed_probe/probe.c` | `tests/fixed/probes/hmx_fixed_probe/probe.c` |
| `docs/superpowers/plans/2026-12-08-hmx-projection-offload.md` | `docs/dynamic/plans/2026-12-08-hmx-projection-offload.md` |
| `docs/evidence/hmx-projection-probe.md` | `docs/dynamic/evidence/hmx-projection-probe.md` |
| `docs/superpowers/plans/2026-12-08-qnn-aligned-stage0-contracts.md` | `docs/fixed/plans/2026-12-08-qnn-aligned-stage0-contracts.md` |
| `docs/superpowers/plans/2026-12-08-qnn-aligned-stage1-reference.md` | `docs/fixed/plans/2026-12-08-qnn-aligned-stage1-reference.md` |
| `docs/superpowers/plans/2026-12-08-qnn-aligned-stage2-evidence.md` | `docs/fixed/plans/2026-12-08-qnn-aligned-stage2-evidence.md` |
| `docs/superpowers/plans/2026-12-09-qnn-fixed-device-route.md` | `docs/fixed/plans/2026-12-09-qnn-fixed-device-route.md` |
| `docs/superpowers/plans/2026-12-09-qnn-fixed-hmx.md` | `docs/fixed/plans/2026-12-09-qnn-fixed-hmx.md` |
| `docs/evidence/qnn-evidence-adjudication.md` | `docs/fixed/evidence/qnn-evidence-adjudication.md` |
| `docs/evidence/qnn-fixed-reference-report.md` | `docs/fixed/evidence/qnn-fixed-reference-report.md` |
| `docs/evidence/qnn-weight-candidate-audit.md` | `docs/fixed/evidence/qnn-weight-candidate-audit.md` |
| `docs/qnn-target-collection.md` | `docs/fixed/qnn-target-collection.md` |
| `docs/evidence/migration-report.md` | `docs/common/evidence/migration-report.md` |
| `docs/decoder-block-pipeline.png` | `docs/dynamic/decoder-block-pipeline.png` |
| `docs/decoder-block-pipeline.svg` | `docs/dynamic/decoder-block-pipeline.svg` |
| `docs/superpowers/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md` | `docs/fixed/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md` |
| `docs/superpowers/specs/2026-12-09-qnn-fixed-numeric-gate-proposal.md` | `docs/fixed/specs/2026-12-09-qnn-fixed-numeric-gate-proposal.md` |
| `docs/superpowers/specs/2026-12-08-software-design-v1.2-update-design.md` | `docs/common/specs/2026-12-08-software-design-v1.2-update-design.md` |
| `tests/unit/__init__.py` | `tests/{common,dynamic,fixed}/unit/__init__.py` |
| `tests/fake_adb/__init__.py` | `tests/{dynamic,fixed}/fake_adb/__init__.py` |
