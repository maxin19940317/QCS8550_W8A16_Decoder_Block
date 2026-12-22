# R__ Code Review
- Scope / exact bundle SHA / source commit + dirty diff / artifact / SDK / device:
- Read-only unless specifically authorized. Evidence type / gate status / disposition separated.
- Summary: candidate and release separately.
## Identity and limitations
Available matches / missing / mismatches; raw/REPORTED/REPLAY.
## Prior finding closure
ID, prior issue, current evidence, scope, lifecycle/gate.
## Performance
Raw ABBA manifest, same-policy per-arm identity, n/warmup/min/p50/p95/max, T512/T1/paired/continuous, profile scope, power/thermal, changes vs historic separate.
## Findings
ID | severity (P0–P3) | status | evidence. For each: source:line, condition, repro, expected/actual, risk, fix, acceptance and owner; distinguish defect/risk/opportunity/gate.
## Verification matrix
Oracle/real QNN, mutation, fake/real, concurrency/ownership, runtime stack, build isolation, device/workload/thermal. Actual commands/exit/logs; missing gates.
## Backlog / release decision
P1 first, rejected history, one hypothesis per experiment, no release until approval and gates.
## Skill Library Knowledge Delta
Use knowledge-delta.md; proposal only.
## Reviewer actual work and limitations
No invented testing, no changes to source during read-only review.
