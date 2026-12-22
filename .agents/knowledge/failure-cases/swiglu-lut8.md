# swiglu-lut8

- Classification: PERF_REJECT (historical, scoped)
- Source: R8 §8.2, see `evidence/reviews/`.

## Observation
Historical 92.217→92.844 ms reported; no promotion.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
New layout/locality hypothesis and actual target profile.
