# busy-destroy-vote

- Classification: LIFECYCLE (historical, scoped)
- Source: R7-P1-02/03; R8 §5, see `evidence/reviews/`.

## Observation
Ignoring busy destroy risks UAF; dropping vote state after cleanup failure loses recovery.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Parent teardown stops; retryable ownership state, fault injection and real target test.
