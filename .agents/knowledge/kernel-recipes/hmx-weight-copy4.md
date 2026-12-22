# hmx-weight-copy4

- Owner domain: HMX
- Provenance: R7 §2/§5; R9 §7–8 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Reduce packed weight copy cost while preserving dataflow.

## Algorithm / implementation pattern
Measured candidate COPY4 unroll; keep reuse across group4 activation tiles, chunk256 as experiment baseline. Profile copy, activation pack, clear/MM, readback, merge, publish separately.

## Numerical and resource contract
Respect align/tail/ownership; no API latency→hardware busy conversion. COPY4 is empirical not ISA rule.

## Evidence and limitations
R7 same TURBO 94.380→91.858 ms, n20 each, recomputed; COPY8/GROUP8/CHUNK512 rejected historical. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Exact copy bytes, alignment/tail, real disassembly, VTCM capacity, same-policy ABBA; investigate DMA only with actual SDK support. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
