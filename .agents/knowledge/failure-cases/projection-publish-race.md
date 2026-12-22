# projection-publish-race

- Classification: CORRECTNESS (historical, scoped)
- Source: R6-P1-01; R7 §3, see `evidence/reviews/`.

## Observation
Repeated write to shared blocks pointer races with consumer even if same value.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Immutable context, explicit release/acquire and TSan/target stress.
