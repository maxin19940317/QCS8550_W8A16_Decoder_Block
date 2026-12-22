# softmax-saturation-contract

- Owner domain: HVX/quantization
- Provenance: R6-P1-03; R7 §3 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Maintain consistency between probability panel and row metadata.

## Algorithm / implementation pattern
Clamp words to actual U16 range before pack and accumulate those same codes, or sum actual packed codes. One peak may produce 65536 before pack→65535.

## Numerical and resource contract
AV correction uses stored-code sum, not mathematical probability nor pre-saturation sum. Preserve mask and normalization oracle.

## Evidence and limitations
R6 arithmetic model: sum 65536 vs 65535, AV 34089 vs 34090; R7 source fix. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
One-hot, all masked per contract, quantized sum extremes, scalar vs panel sum identity, AV byte diff; mutation pre-saturation sum must fail. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
