# AGENTS.md - QCS8550 W8A16 Decoder Block

## Project scope

This repository implements one quantized decoder block for QCS8550 / SM8550
(Hexagon v73). It covers short-KV decode, long-KV decode, and T512 prefill.
It does not claim full-model token throughput.

## Stable rules

- Main arithmetic is signed per-output-channel INT8 weight times signed
  per-token INT16 activation.
- The default implementation is HMX projections plus HVX attention with
  prefetch, four-worker attention head splitting for visible histories of at
  least 64 rows, eight-token prefill blocks, and four-worker prefill FFN
  quantization. The HVX projection implementation is an explicit reference
  variant.
- Reference variants require explicit build flags and never replace the
  default silently.
- Kernel accuracy and model quality are separate results.
- Performance is complete-call wall time and is reported per scenario.
- Device claims require archived device output and full identity binding.
- External model, weight, state, and device-output files are accepted only
  when their SHA-256 matches `artifacts/manifest.sha256`.
- Failed calls must not commit output or KV length.
- New runner behavior requires unit or fake-adb regression coverage.
- Do not add QNN graph-conversion workflows, GGML, llama.cpp, or whole-model
  generation tooling to this repository.

## Engineering discipline

- Keep source and generated build outputs separate; all generated files live
  under `build/`.
- Use overflow-safe size calculations and reverse-order cleanup.
- Preserve numerical expression order unless a change has an explicit test and
  evidence record.
- Documentation and measured numbers must agree with checked-in reports.
- 文档为中文；文档数字必须与代码/报告一致，review 逐项复算。
