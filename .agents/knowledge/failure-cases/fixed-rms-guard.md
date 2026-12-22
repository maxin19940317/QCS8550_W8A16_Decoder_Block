# fixed-rms-guard

- Classification: CORRECTNESS (historical, scoped)
- Source: R3 §4, see `evidence/reviews/`.

## Observation
Fixed margin can accept wrong integer after FP cancellation.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Pre-operation bounds and complete error propagation, targeted mutation/edge tests.
