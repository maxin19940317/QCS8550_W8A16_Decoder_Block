# projection-no-stage

- Owner domain: Runtime/HVX
- Provenance: R5 §5–6; R6 §3 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Eliminate redundant staging only within internal transactional boundary.

## Algorithm / implementation pattern
Internal direct output into private graph workspace; outer final commit preserves public failure atomicity. Retain four-worker disjoint outputs. Blocked SoA may improve locality; no unmeasured register residency assumptions.

## Numerical and resource contract
No public partial write on failure; alias and bounds verified; disable unsupported macro combinations, release unused stage allocation, join before error.

## Evidence and limitations
R5 no-profile 415.744→399.302 ms (combined NO_STAGE + col-outer), 24.75 MiB cumulative logical stage read/write removed; not physical DDR. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Fault injection after partial output, alias, worker error, scalar differential, actual stack and spills, build matrix and no-stage memory counters. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
