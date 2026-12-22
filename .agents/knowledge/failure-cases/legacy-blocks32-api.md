# legacy-blocks32-api

- Classification: CORRECTNESS (historical, scoped)
- Source: R2-P1-01; R3 §2, see `evidence/reviews/`.

## Observation
Blocks32 disabled raw I64 API while legacy Decode depended on it. Fake could hide regression.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Explicit variant contract/compile rejection or separately migrated API, test both.
