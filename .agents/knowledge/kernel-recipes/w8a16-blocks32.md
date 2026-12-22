# w8a16-blocks32

- Owner domain: HMX/quantization
- Provenance: R2 §4.1; R3–R9 candidate history (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Replace full I64 raw product with I32 partial blocks for the fixed-route downstream truncation, not arbitrary GEMM.

## Algorithm / implementation pattern
For U16 a=lo+256hi, signed I8 w, P=dot(lo,w)+256dot(hi,w); floor(P/256)=dot(hi,w)+floor(dot(lo,w)/256). K4864 plane bound 158760960; merged bound 159381120. Add correction separately with proved width.

## Numerical and resource contract
Keep floor for negative values, correction floor((sum(w)*offset+127)/256), exact double-floor oracle. Distinguish legacy raw I64 API from Blocks32 and compile-guard incompatible decode.

## Evidence and limitations
R2 scalar/model tests and later device candidate history; not proof of all SDK packing. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Plane swap mutation, negative low sum, maximal K, correction overflow, fake/real parity, legacy decode negative build, target readback lane order. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
