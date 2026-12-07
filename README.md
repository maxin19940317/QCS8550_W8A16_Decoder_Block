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

Build, input preparation, tests, and device commands will be added as the
fixed source migration is completed. Large model and tensor artifacts are not
stored in Git; their required hashes live in `artifacts/manifest.sha256`.
