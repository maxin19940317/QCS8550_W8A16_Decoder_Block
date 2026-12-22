# rope-sign-lut

- Owner domain: HVX
- Provenance: R4 §4.2; R5 §4/§8 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Avoid repeated signed swap conversions with LUT matched to actual sign.

## Algorithm / implementation pattern
Bind map to actual real-sign values and encoding; uniform half-sign optimization only if checked all lanes. Nonuniform/mixed-sign fall back using true per-lane sign, not a map built for another sign. Keep swap/signed/cos/sin/add node contracts.

## Numerical and resource contract
Do not assume ±1 after quantization. Preserve layout (row/head-major), exact floor and saturation.

## Evidence and limitations
R4 Host mismatch mixed sign; R5 Host regression rerun PASS; R4 RoPE ABBA 801.815→593.016 ms for that historical stack. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
Mixed sign including ±1 embedded in non-unit halves, sign map key/invalid, boundaries, target vector + scalar parity, all intermediate codes. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
