# rope-mixed-sign-lut

- Classification: CORRECTNESS (historical, scoped)
- Source: R4-P1-02; R5 §8, see `evidence/reviews/`.

## Observation
LUT constructed for actual signs but fallback reused on ±1 lanes with different sign.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Bind map signs/encoding, mixed-sign regression.
