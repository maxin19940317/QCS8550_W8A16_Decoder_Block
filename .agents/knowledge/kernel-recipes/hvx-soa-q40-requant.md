# hvx-soa-q40-requant

- Owner domain: HVX/quantization
- Provenance: R2 §4.2; R5 §6; R6 §2 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Full vector Projection epilogue with prepared per-channel correction/multiplier.

## Algorithm / implementation pattern
M=floor(multiplier*2^40); split M into m0,m1,m2 base 2^16; reconstruct signed product via wide partial products/unsigned carry. For supported B and M use shifted product +0x80800000, low word remainder guard, high word rounded, offset/clamp/pack. Verify actual intrinsic lane mapping.

## Numerical and resource contract
Existing guard uses |B|<2^22, valid M up to 2^40 and remainder margin |B|+4096; not universal proof. Preserve original double-floor exact fallback, prove bounds including correction/shift. Avoid treating Q31 as equivalent.

## Evidence and limitations
R2 mathematical model; R3–R5 target candidate evidence. R3 user-reported 22/202752 vectors rejected (0.010851%); no blind lane-level rewrite. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Negative carry, rounding ties, aligned/tail, overflow, vector pack order, injected bad lanes/statistics, actual disassembly spills; choose row/col/block traversal by same-corner ABBA. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
