# full-l2fetch

- Classification: PERF_REJECT (historical, scoped)
- Source: R7 §5; R9 §8, see `evidence/reviews/`.

## Observation
Full prefetch variant rejected historically.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Measured cache/bandwidth contention hypothesis.
