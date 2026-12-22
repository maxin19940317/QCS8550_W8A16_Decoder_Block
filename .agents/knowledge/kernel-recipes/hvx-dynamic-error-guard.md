# hvx-dynamic-error-guard

- Owner domain: HVX/quantization
- Provenance: R6 §4.2; R7 §4.1; R8 §4 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Guard qf32 RMS/input vector path with proven pre-op range.

## Algorithm / implementation pattern
Check all input/params/intermediates; sanitize/reject invalid lanes before vector arithmetic; conservative interval to output code; lazy original Binary64 root once per rejected row.

## Numerical and resource contract
Read guard-proof-obligations. R8 row_scale [2^-32,2^32] only part of full proof. Accepted lanes must account for approximate root; exact fallback original root.

## Evidence and limitations
R6/R7 constructed Host counterexamples, R8 static domain fix; target proof not independently replayed. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Extreme finite operands with intermediate overflow, cancellation, exact roots, target PRM behavior, target edge/mutation; do not change oracle or guard threshold. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
