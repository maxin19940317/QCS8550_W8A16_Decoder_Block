# R11 Knowledge Delta — PROPOSED (NPU Skill Library v0.2.x)

Review date 2026-12-20. Source R11 bundle SHA-256 `f114bc09bb423903dad2954a4e79c1f6459937d66f474332d6dc7f48298445ad`, identity commit field `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee` with working-tree changes. Refer to `SM8550_W8A16_CODE_REVIEW_R11.md` and companion reproducible scripts/logs. This is not a Skill installation or approval. R10 Knowledge Delta remains proposed; avoid duplicate records when merging.

## L1 — New stable knowledge candidates

1. **Quarantine must retain ownership.** Skipping free when DMA may be active is necessary but insufficient: destroying the sole resource owner loses retry handles and makes success reporting false. Preserve reachable ownership or explicit durable quarantine, propagate failure through parent teardown; no irreversible teardown before preflight, or track each completed cleanup exactly once. This is a general resource invariant. Specific DM0 drain/reset/fence semantics remain SDK-dependent. Evidence STATIC + actual destructor-body REPLAY-HOST.
2. **Commit certainty is orthogonal to execution health.** A known business rejection and unchanged KV length only prove non-commit under the declared protocol; a fatal accelerator fault may still render session unusable. Model outcome and health independently; fail closed for unknown status; reject new work before touching resource workspace if fault not drained. R11 source shows RESOURCE may be allowlisted while DMA state FAILED_UNDRAINED. Do not automatically retry merely because output was not committed.
3. **Parallel partition follows storage granularity, not logical tensor rows alone.** A row split must align to actual 4-row/128B stores and tile ownership. Model interval coverage/disjointness plus target lane permutation and device visibility. A CPU semaphore join establishes software schedule, not automatically an HMX visibility proof. No fake-only test claim for real target packing.
4. **Candidate composition and energy evidence.** Separate workpoints and flags. A measured optimization at two corners does not prove unmeasured combined variants or best energy efficiency. Use paired same-stack experiment, per-sequence stats, sustained power/temperature. Numeric subgate PASS ≠ acceptance PASS.

## L2 — Validated pattern proposal: `projection-act-parallel-pack.md`

Problem: serial Q6/HVX pack leaves helper workers idle prior to HMX producer. Scope: V73 HVX128, W8A16 Lo/Hi planes, 64 rows per tile, group4 measured, 4 execution participants. Keep existing HMX/HVX projection pipeline.

Algorithm: use synchronous four-part pool for independent VTCM packing; wait for all done; start three consumers only after pack completes; producer reuses the prepacked activation exactly once and preserves existing QKV/gate-up scope. 64 rows -> 4 strips of 16; group4 256 rows -> four separate 64-row slots. For partial rows not divisible by 16 use serial path. Input 128B aligned; K multiples 128. Prove address formula per store and nonoverlap; current model 12/12 passes for K896/4864 and rows16/32/48/64/256/512. This does not prove all shape combinations accepted or actual lane ordering. Real `vlsr/vpack/vshuff/vmem` observed in disassembly. Production target differential reported only; current fake pack no-op. Numerical contract: same U16 split, same HMX plane semantics/Blocks32/Q40, exact serial parity. Resource contract: caller + three helpers only, no second background job, all join before context expires, no VTCM after fatal fault; actual SDK/HMX visibility verified separately. One-shot residency token invalidation all failure paths; no stale pointer reuse across jobs.

Evidence: MAX ABBA 71.567839 -> 68.974505 ms (-3.624%, 379/400); paired 78.381328 -> 75.529479 ms; historical profile act pack 3.351 -> .929844 ms (~3.60x), producer 10.600677 ms and tail .662188. No additional logical payload reduction (7.375 MiB writes /20 packs derived); no hardware utilization/bandwidth claim. GROUP8 not newly accepted; not a universal hardware recipe. Acceptance: serial/parallel target packed planes byte compare, extreme U16/sentinel, group4/8/partial/failure/residency, missing worker or plane mutation, target visibility contract, full oracle diff and ABBA. Provisional RETAIN for normal-path engineering experiment; production gates blocked.

## L2/L3 — Failure cases

- `dma-failed-undrained-owner-loss`: actual destructor free(h) while retaining descriptor, weights and compute context, no durable retry owner; parent reports success. Reproduced by current function-body Host resource mock; hardware fault not reproduced. Fix preserve owner, propagate pending, resource preflight and exactly-once cleanup; mutation free owner while busy.
- `noncommit-rejection-fatal-engine`: RESOURCE unchanged KV classified REJECTED, DMA still failed; new ACTPAR work before stream guard. Conditional static risk, no overlapping write proven. Require separate health gate and recovery.
- `fake-noop-pack-coverage`: Fake pack returns 0 and does not pack/dispatch. Host pipeline correctness cannot establish target packing. Add real sim/device diff and missing-worker mutation. This is coverage gap not evidence target is incorrect.
- `numeric-subgate-not-release`: supplied 6 numeric gates PASS, overall build/acceptance FAIL. Never relabel aggregate acceptance as PASS.

## L3 — Experiment ledger append proposals

| stable ID | control -> candidate | condition | result / decision | evidence |
|---|---|---|---|---|
| r11-turbo-dma-sync | 91.271953 -> 79.822187 ms | TURBO/MASK, COPY4 vs SYNC, n20/arm | -12.545%, 400/400, paired 98.473073 -> 87.227994, T1 7.107995 -> 7.299323; RETAIN T512 | RAW steps `build/r10-phase2-20261220/turbo-*` |
| r11-max-actpar | 71.567839 -> 68.974505 ms | MAX/MASK/DMA_SYNC, n20/arm | -3.624%, 379/400, p95 70.328333, paired 78.381328 -> 75.529479; RETAIN | RAW `build/r10-actpar-20261220/s*` |
| r11-max-sync-decode | historical comparison only; current short 6.135547, long 17.362318 ms/token p50 | pre-ACTPAR MAX/DMA_SYNC; n5 sequences each | coverage established; no strict causal noninferiority, numeric verdict subgates pass, overall fail | RAW timing, supplied verdict |

All records link correct identity snapshot; 155/155 available hash matches, 30 missing. No direct energy or TURBO+ACTPAR result. Do not replace R10/R9 records. R10 DMA logical payload correction retained: 38.9375 MiB, 1176 descriptors; exposed kick/wait ≠ physical bandwidth. R10 ASYNC, EXACT_ROOT_ONCE remain rejected.

## L4 — Project state proposal

- MAX/MASK/DMA_SYNC/ACTPAR engineering baseline 68.974505 ms; p95 70.328333. R10 MAX/DMA_SYNC baseline 71.461224; TURBO/DMA_SYNC 79.822187; R9 COPY4 80.870521. No release default changes. Performance target <70 p50 achieved; no tail guarantee.
- R10 P1-01 closed by actual Host regression and mutation line197. R10 P1-02/03 partial; R11-P1-01 owner loss, P1-02 health state, P1-03 target pack proof, P1-04 production gates open. Strict stack external budget still unverified (10/10 exit2); 5832/3240 static accounting. Full SDK, actual target fault/release, HTP 17 nodes, continuous thermal/power, production client remain blocked.
- R12 priority: teardown/health -> target pack tests -> matched TURBO/ACTPAR and full workloads/thermal -> profile SwiGLU first. No blind speed target. 65ms optional research budget only.

## Skill updates and eval proposals

- `npu-runtime-engineer`, `vtcm-memory-planner`: quarantine owner and stateful release; terminal vs retryable resource failure; no reuse after undrained fault.
- `hmx-kernel-engineer`, `hvx-kernel-engineer`: prepack partition recipe, row store granularity and actual target visibility, one-shot residency.
- `npu-verification-engineer`, `npu-code-reviewer`: check all ancestors propagate failed cleanup; distinguish FAKE no-op coverage, actual SDK vs host mocks; numeric verdict vs overall acceptance.
- `npu-performance-engineer`, `npu-power-engineer`: same-stack working point matrix and full workload/energy, phase-dependent worker count and critical path; track T512 P50 vs P95 explicitly.

Suggested evals (NOT RUN as Agent evals): (1) destructor skips child free but frees owner: agent flags ownership loss even without UAF; (2) RESOURCE noncommit + faulted engine: agent blocks subsequent work, separates health; (3) parallel 4-row stores: derives disjoint spans and tail eligibility, no arbitrary row split; (4) fake returns success: agent refuses target coverage; (5) missing TURBO+ACTPAR: no sum of gains or energy claim; (6) numeric PASS with build FAIL: gate stays blocked; (7) P50 <70 / P95 >70: no SLO claim; (8) external stack exit2: preserve budget and runtime UNVERIFIED.

Maintainer decision: **PROPOSED**, pending review/approval. Do not modify official v0.2.0 or auto-publish. Merge with R10 delta only after source and evidence consistency check; real Agent behavior evals and device tests remain NOT RUN.
