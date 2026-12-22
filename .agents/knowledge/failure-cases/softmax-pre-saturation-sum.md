# softmax-pre-saturation-sum

- Classification: CORRECTNESS (historical, scoped)
- Source: R6-P1-03, see `evidence/reviews/`.

## Observation
65536 word packs to 65535, panel sum differs; AV correction one-code counterexample.

## Engineering rule / disposition
Do not silently reintroduce this pattern. For performance REJECT or DEFER, retain the successful control until a new isolated experiment proves benefit. For correctness/proof/lifecycle, close the specific defect with current source and regression; never mistake historical model evidence for real device failure or a report for a new test.

## Reopen / acceptance
Sum after saturation, one-peak mutation and AV compare.
