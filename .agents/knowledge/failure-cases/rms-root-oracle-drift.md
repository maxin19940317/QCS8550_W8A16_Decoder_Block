# rms-root-oracle-drift

- Classification: CORRECTNESS (historical, scoped)
- Source: R6-P1-02, see `evidence/reviews/`.

## Observation
Optimized square sum root used in exact fallback, Host output 58631 vs 58632.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Use original scalar root and bound accepted lanes; target regression.
