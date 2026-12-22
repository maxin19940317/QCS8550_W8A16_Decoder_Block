# gqa-weight-residency

- Owner domain: HMX/VTCM
- Provenance: R7 §3/§5; R8 §8 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Reuse same K/V group across Query heads with explicit VTCM lifetime.

## Algorithm / implementation pattern
Pack once per immutable KV group and valid prefix; use for seven Q heads in project shape, invalidate on group/generation or resource overwrite.

## Numerical and resource contract
No reuse solely on pointer equality. Ensure HMX completion before reuse; output head mapping unchanged.

## Evidence and limitations
R7 QK logical weight write 0.281 MiB, prior repeated copy; AV potential not automatically retained (R8 mixed experiment). Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Group/head/prefix boundaries, mutation stale panel, K/V exact output, memory trace, actual end-to-end; AV independently test. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
