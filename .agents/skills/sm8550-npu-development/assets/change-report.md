# NPU Change / Review Report

## Scope & Evidence
- Task / files / current build variant:
- Measured evidence (units, conditions):
- Source evidence (file:line, actual call path):
- Hypothesis and unknowns:

## Change & Numerical Contract
- Implementation / rationale / rollback:
- Input/output encodings, rounding, saturation, accumulator bound:
- Memory / layout / lifetime / fallback:

## Verification
| Check | Status | Actual command / evidence |
|---|---|---|
| Target build | | |
| Scalar oracle / differential tests | | |
| Full graph regression | | |
| Hardware verification | | |
| QNN comparison (if applicable) | | |

Statuses: PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A (explain).

## Benchmark
| Metric | Baseline | Candidate | Conditions / notes |
|---|---|---|---|
| Full invocation p50 / min / p95 / max | | | |
| Hot stage p50 (independent) | | | |
| Fallback rate | | | |
| VTCM / workspace / traffic | | | |

## Conclusion
- Verified results vs estimates:
- Remaining risks / blockers / next experiment:
- Merge readiness (candidate only if required evidence missing):
