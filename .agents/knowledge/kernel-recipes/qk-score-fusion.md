# qk-score-fusion

- Owner domain: HMX/HVX
- Provenance: R3 §7; R4 §6; R6 §6 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Remove intermediate QK→scale→mask traversal without changing graph nodes numerically.

## Algorithm / implementation pattern
Compose exact finite-code LUT from reference quantized transitions; consume QK code directly and apply causal/mask; retain dump/reference mode. GQA weight reuse separately.

## Numerical and resource contract
Preserve scaling, mask encodings, intermediate rounding, all-mask behavior and node observability. LUT domain/indices validated.

## Evidence and limitations
R4 reported raw samples recomputed QK/Score 968.050→892.848 ms; profile field meaning changed. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Exhaustive LUT domain, mask boundaries, causal visible prefix, 17 node dump/CPU comparison, memory/layout/tail, target ABBA. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
