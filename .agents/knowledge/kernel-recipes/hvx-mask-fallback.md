# hvx-mask-fallback

- Owner domain: HVX/quantization
- Provenance: R8 §4; R9 §3 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Sparse exceptional lanes without scanning entire vector.

## Algorithm / implementation pattern
Map predicate to unsigned bit mask, while(mask){lane=ctz(mask); mask&=mask-1; repair(lane);} zero bypasses helper. Keep exact root and oracle; use mask relative to correct base.

## Numerical and resource contract
No ctz(0), no signed shift bit31, normal lanes untouched, guard unchanged. Whole-vector fallback can be optimal at very low rejection rates.

## Evidence and limitations
R8 reported 4168 mask cases; 42412/917504 rejected lanes, 1024/1024 exact roots. TURBO combo 92.455→91.217 ms; R9 MAX/MASK workload tradeoff. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Zero/all/alternating/bit31/random masks, sentinels, target mapping, exact compare, counters, stack and ABBA incl T1. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
