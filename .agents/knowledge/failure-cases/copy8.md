# copy8

- Classification: PERF_REJECT (historical, scoped)
- Source: R9 §8–10, see `evidence/reviews/`.

## Observation
Historical COPY8 rejected; no direct independent samples here.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Changed target/compiler/memory alignment with measurement.
