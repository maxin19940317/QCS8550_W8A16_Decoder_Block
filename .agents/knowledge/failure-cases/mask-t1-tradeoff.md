# mask-t1-tradeoff

- Classification: TRADEOFF (historical, scoped)
- Source: R9 §3.1, see `evidence/reviews/`.

## Observation
T512 81.4489585→80.870521 ms, T1 6.320703→6.778750 ms; causality unknown.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Isolated T1 and continuous decode; retain only for measured workload.
