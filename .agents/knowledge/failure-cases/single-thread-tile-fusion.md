# single-thread-tile-fusion

- Classification: PERF_REJECT (historical, scoped)
- Source: R5 §6.3, see `evidence/reviews/`.

## Observation
Reduced intermediate memory but lost four-worker throughput; do not repeat unchanged.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
New schedule retaining concurrency, measured critical path and isolated ABBA.
