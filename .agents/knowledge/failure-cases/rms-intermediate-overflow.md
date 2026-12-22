# rms-intermediate-overflow

- Classification: PROOF_GAP (historical, scoped)
- Source: R7-P1-01; R8 §4, see `evidence/reviews/`.

## Observation
Finite input parameters do not exclude first multiply overflow; saturated binary32 model differs. Not actual V73 failure.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Prove domain pre-op, target conversion proof, R7 counterexample.
