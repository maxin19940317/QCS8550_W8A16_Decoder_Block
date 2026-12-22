# guarded-reciprocal

- Owner domain: HVX/quantization
- Provenance: R3 §4; R5 §5; R6 §4; R8 §4 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Replace hot double division only where exact codes can be preserved.

## Algorithm / implementation pattern
Prepare reciprocal/row coefficient; estimate g; accept only if certified interval maps to one final code; otherwise original division and original rounding. Keep input float range/float span definition.

## Numerical and resource contract
Math equality is insufficient at floor boundary. Include every intermediate rounding, cancellation and domain. No unproved 0.125 guard.

## Evidence and limitations
Historical probe 50528→50527→50528 and R3 host counterexample; subsequent target candidate reported. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Exact boundary, saturation, all-safe/all-reject, original oracle, guard mutation, real target differential, fallback ratios and cost. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
