# exact-root-once

- Classification: PERF_REJECT (historical, scoped)
- Source: R9 §3.2, see `evidence/reviews/`.

## Observation
PREP 10.3577→10.0459 ms but T512 80.756562→80.775495 ms.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Changed workload/fallback distribution, separately reviewed variant and fresh ABBA.
