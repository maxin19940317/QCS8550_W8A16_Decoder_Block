# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Project scope, stable rules and engineering discipline live in AGENTS.md:

@AGENTS.md

## Environment

Everything runs inside WSL (`ubuntu-20.04`). From a Windows shell, wrap commands as
`wsl -d ubuntu-20.04 --cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block -- <command>`,
and run git there too: Windows git over the UNC path reports false file-mode changes.

The build calls Windows executables from `/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0` (hence `wslpath`).
Host Python is 3.8, so do not use 3.9+ APIs. There is no linter; C is compiled with `-Wall -Wextra -Werror`.

## Commands

```bash
bash tests/run_all.sh                       # all Python tests, then the C/simulator tests of both routes
bash tests/dynamic/integration/test_call_guard.sh   # dynamic route, gcc only
bash tests/dynamic/unit/test_attention_hvx.sh       # dynamic route, needs the Hexagon SDK
bash tests/fixed/integration/test_fixed_service.sh  # fixed route, needs the Hexagon SDK
bash tests/fixed/unit/test_qnn_codec.sh             # fixed route host reference, g++ only

# one Python test module / case (tools and tests are flat module paths; test packages are common/dynamic/fixed)
export PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests
python3 -m unittest common.unit.test_summarize
python3 -m unittest dynamic.fake_adb.test_run_device
python3 -m unittest common.test_build_contract.BuildContractTest.test_default_and_profile_are_separate

bash scripts/build.sh build/default             # the output directory must not exist yet
bash scripts/build.sh build/profile --profile   # also swaps the host to src/dynamic/host/profile.c
bash scripts/build.sh build/hvx-reference -DDECODER_BLOCK_LINEAR_HVX
g++ -std=c++17 -O2 -ffp-contract=off tools/dynamic/decoder_block_ref.cpp -o build/decoder_block_ref
```

README.md has the input preparation, device run (`run_device.py --transport ID`, never implicit),
bundle verification and summary commands.

## Two schemes, three trees

The repository holds two schemes. Every file under `src/`, `tools/`, `tests/`, `contracts/` and `docs/`
belongs to exactly one subtree, and `tools/common/check_repository.py` rejects a file outside them:

- `dynamic/`: the default dynamic-A16 route (`dynamic_a16_v1`): HMX projections and HVX attention;
  `-DDECODER_BLOCK_LINEAR_HVX` builds the former four-worker HVX projection reference.
- `fixed/`: the QNN-aligned fixed-A16 route (`qnn_aligned_fixed_a16_v1`, `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16`):
  its own DSP program, host, service, host reference (`tools/fixed/qnn_fixed/`) and QNN evidence tooling.
- `common/`: what both use. `src/common/` is the block API header (`decoder_block.h`), the HVX dot
  (`linear_hvx.*`) and the IDL; `tools/common/` is the runner, bundle verifier, summarizer and evidence code
  that judge both routes; `contracts/common/` is the weight and activation formats.

Only `scripts/build.sh` (one script; the route is chosen by `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16`), `artifacts/` and `tests/run_all.sh`
sit outside the trees. Plans, specs and evidence reports are under `docs/dynamic/` and `docs/fixed/`;
`docs/*.md` describe the whole repository. `docs/common/layout-migration.md` maps the old flat paths.

## Architecture

The dynamic route: one block call is one FastRPC data-plane RPC:

- `src/dynamic/host/benchmark.c` → `call_guard.h`: the RPC writes a staging buffer; caller output is committed
  only after transport, reply envelope (status, backend, worker count, KV length) and finiteness pass.
- `src/dynamic/rpc/service.c` and `src/common/qcs_decoder_block.idl`: session lifecycle and the mapping onto
  the block API. `qaic` generates the stub and skel into the build directory. The fixed route has
  `src/fixed/rpc/service_fixed.c`, `src/fixed/host/fixed.c` and `src/fixed/dsp/fixed_*.c` on the same IDL.
- `src/dynamic/dsp/decoder_block.c`: RMSNorm → q/k/v → RoPE → attention → o → residual → RMSNorm →
  gate/up → SwiGLU → down → residual. New KV rows are staged and the length advances only on success.
  `src/common/decoder_block.h` defines the model dimensions, image layouts, status codes and response struct.
- `tools/dynamic/decoder_block_ref.cpp`: independent CPU reference. It must not share DSP kernel code.

`contracts/` freezes the weight format, activation quantization and call semantics (including FP32
operation order). `docs/architecture.md` and `docs/design.md` describe the intent; the docs are in Chinese.

### Build variants

Defaults are `#define`s in `decoder_block.h` and `decoder_block.c`. `*_AB` builds select an arm per call
through bits 16+ of the `expected` RPC argument, and only one AB switch is allowed per build. `*_AUDIT`
and `DECODER_BLOCK_PROFILE` add fields to `struct decoder_block_response`, so DSP and host must be built
together.

## Constraints enforced by the tooling

- A new `-D` switch must be added to the allowlist in `scripts/build.sh`.
- A new source or header must be added to the `sources` list and/or the `build-identity.txt` hash list there.
- `run_device.py` refuses a host/skel pair whose hashes differ from `build-identity.txt`.
- The build fails if `tools/common/stack_audit.py` exceeds the budget (8192 bytes per call chain, 4096 per worker).
- `tools/common/check_repository.py` and the layout tests reject legacy identifiers (`w7`, `b1`, ...) in paths,
  current docs and DSP sources, files outside the `common/dynamic/fixed` trees, and require the promoted
  default macros.
- Python tool modules import each other by bare name; every `tools/*/*.py` puts the three tool directories on
  `sys.path` itself, and tests do the same, so a new tool needs no packaging.

## Provenance

The code was migrated from a historical repository at a fixed commit (`docs/provenance.md`,
`artifacts/source-files.sha256`). `docs/common/evidence/migration-report.md` lists what is and is not yet
verified in this repository; all timing there is advisory.
