# av-epilogue-hvx

- Owner domain: HMX/HVX
- Provenance: R2 §3.5; R3 §6; R4 §6 (bundled under `evidence/reviews/`).
- Status: reusable pattern from project review, not a drop-in validated production kernel; verify applicability to current SDK, shape, encoding, hardware and workload.

## Problem / applicability
Specialize AV zero-point correction and vector epilogue.

## Algorithm / implementation pattern
If pe.offset==0, omit probability-offset column term; keep V correction. Derive row sum from actual stored probabilities. If validated sum≤65536 and |V−Zv|≤255, centered dot bound 16711680; otherwise use wide safe path.

## Numerical and resource contract
Do not assume probability sum bound from softmax mathematics (quantization can alter sum). Keep exact LUT miss/floor path and no duplicate conversion.

## Evidence and limitations
R4 AV epilogue historical 887.923→803.151 ms, reported samples recomputed; R6 saturation counterexample. Historical reports retain their original scope and evidence labels; no device run performed for this library release.

## Failure modes / acceptance
ZP0 vs nonzero path, adversarial row sums, one-hot saturation, positive/negative correction, LUT boundaries and target compare. Read related failure cases and release-gates; only promote after applicable target/Oracle/identity gates.
