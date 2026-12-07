# QCS8550 W8A16 Decoder Block

This repository contains a single, complete quantized decoder block for
QCS8550 / SM8550 Hexagon v73. The implementation is intentionally separated
from the historical research repository so the default route, its contracts,
and its evidence are unambiguous.

The block uses signed per-output-channel INT8 weights and signed per-token
INT16 activations. The promoted default combines HVX QK/AV with prefetch,
four-worker projections, eight-token prefill blocks, and parallel prefill FFN
quantization. KV storage remains FP32.

Supported validation scenarios are:

- short-KV decode from length 0 through 511;
- long-KV decode from length 3968 through 4095;
- one T512 prefill followed by a decode step consuming the committed KV.

## Prerequisites

- Qualcomm Hexagon SDK `6.6.0.0` with Hexagon tools `19.0.07`;
- Android NDK r25c bundled by that SDK;
- Python 3.8 or newer, GCC/G++ and WSL path conversion tools;
- an explicitly selected QCS8550 device transport for device runs.

## Build and test

```bash
bash tests/run_all.sh
bash scripts/build.sh build/default
bash scripts/build.sh build/profile --profile
g++ -std=c++17 -O2 -ffp-contract=off tools/decoder_block_ref.cpp \
    -o build/decoder_block_ref
```

All generated files stay under `build/`. The default build enables the promoted
route. Reference variants require explicit `-DDECODER_BLOCK_*` arguments to
`scripts/build.sh`.

## Prepare external inputs

Large model and tensor files are not stored in Git. Their accepted hashes are
in `artifacts/input-sources.sha256` and `artifacts/manifest.sha256`.

```bash
python3 tools/prepare_inputs.py MODEL_SAFETENSORS WEIGHT_DIRECTORY \
    ROPE_TABLE_F32 HIDDEN_DIRECTORY build/inputs
```

The hidden directory contains `hidden_short.f32` and `hidden_long.f32`. The
tool creates the device images and derives `hidden_next.f32` from the long
sequence after verifying all available hashes.

## Device run and summary

```bash
python3 tools/run_device.py --transport TRANSPORT_ID --build build/default \
    --inputs build/inputs --output build/device-smoke --mode smoke
python3 tools/verify_bundle.py build/device-smoke

python3 tools/run_device.py --transport TRANSPORT_ID --build build/default \
    --inputs build/inputs --output build/device-formal --mode formal
python3 tools/run_reference.py build/inputs build/reference
python3 tools/summarize.py build/device-formal build/reference build/summary
```

The runner rejects implicit device selection, mismatched local/device hashes,
missing outputs and missing completion sentinels. Formal mode uses one warm-up
and five recorded repetitions per scene.

## 验收

`tools/summarize.py` 按 `contracts/acceptance.json` 判定结果包（说明见
`contracts/acceptance.md`），逐项结果写入 `verdict.tsv`。任一项不满足即非零
退出，因此 smoke 结果包不会通过验收。锁频、温度上限、持续运行、功耗、降频和
模型质量记为 `NOT_MEASURED`。

## Evidence status

The migrated implementation and key DSP functions are build- and
disassembly-equivalent to the fixed source commit. The new runner has completed
all three smoke scenes on a hash-verified kalama device and removed its remote
workspace afterward. All timing remains ADVISORY because clocks were not locked
and the formal repetition protocol has not been run in this repository.
