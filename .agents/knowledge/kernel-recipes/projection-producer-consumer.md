# projection-producer-consumer

- Owner domain: Runtime/HMX
- Provenance: R6-P1-01; R7 §3; R9 §6 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Overlap HMX producer and HVX requant consumer without losing parallelism.

## Algorithm / implementation pattern
Initialize immutable base pointer/context before workers or first publish only; write payload and chunk descriptor, release publish count, acquire then process disjoint rows/cols; bounded descriptors and join on all paths.

## Numerical and resource contract
Same-value pointer rewrite is a race. Hardware visibility/completion separate from C atomics. No reuse before join/drain.

## Evidence and limitations
R6 reported 343.869→310.126 ms; R6 race static; R7 source fixed; R9 raw Host TSan fake coverage only. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
128/256/512 publish chunk, intentional race mutation, producer/consumer failure, partial publish, duplicate job, destroy busy, target HMX/QK visibility and stack. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
