# R14 Knowledge Delta — Proposal

状态 PROPOSED；基于本轮归档中的 V0.3.0 快照，不自动改正式 Skill。与已有 `R14_KNOWLEDGE_DELTA_PROPOSAL_20261221.md` 去重，以下为审查补充与证据订正。维护者审核后更新版本及 manifest。

## Knowledge / recipe updates

1. **QK VTCM exact Gather** (HVX / HMX / Quantization): full 64 visible corrected-block lanes only when all unsigned indices in [0,32767]; 32 full tile duplicate pair, partial causal tail scalar, out-of-range exact product and score_table. LUT payload 65536 + 4x128 scratch = 66048B. Per-worker scratch, cache identity immutable/generation, producer publication before worker reads. MAX 62.248620→61.481432, TURBO 70.222683→69.039088; RAW+REPLAY performance, production branch test still PARTIAL. No generic Gather superiority, no actual HMX busy estimate.
2. **VTCM allocation cliff** (VTCM / Runtime): actual diagnostic rows plan/available 2810368/4194304, 2876416/4194304, 4645376/0, total8388608 query_rc0. QKVO increment1835008 crosses 4MiB boundary with observed 4MiB lower availability; device/config-scoped, not universal allocator rule. Base and QKVO both admit one HMX session in the reported probe; do not claim QKVO specifically lowers session count. Separate payload, requested, page layout, reported availability, resource release and concurrency. Add before/after query and page list proof.
3. **Lifecycle harness actual flags** (Verification / Runtime): 4-layer clean + 6 mutations closes known owner rollback, not FIXED_THREADS or DECODER_BLOCK_FIXED_HMX_PROJ (absent from flags). Test every supported configuration; verify join semantics before freeing worker stacks, propagate pending owners, handle committed+faulted status if optional T1 HMX unlock fails. Conditional issue, not target repro. Distinguish helper simulation from target worker branch.
4. **Exhaustive helper != production branch** (Verification): R14 SwiGLU 65536 hit_bitmap complete, QK helper 32768 complete; QK 32/tail/miss/cache/scratch path needs actual production differential and targeted mutation. Target concurrency base/QKVO not QK candidate. Formal Base not formal candidate.
5. **Clock-domain alignment** (Power): CLOCK_MONOTONIC + TIMER_ABSTIME period 1s, measured max gap1.004044s, 98.54–100% overlap, read_errors/missed=0 for thermal counters. Preserve raw timestamp/overlap checks; battery read errors ignored, USB net battery current not power; no 10–30min thermal equilibrium/zero throttling proof. Require sensor-specific validity and continuous frequency evidence before stronger claims.
6. **Release CLI semantic consistency** (Reviewer / Verification): Skill-local 19/19 PASS but repo 0/3 profile tests. L denotes KV length, canonical `--kv-length` decision, legacy `--layer` compatibility explicit. Update validation document, run both suites, manifest integrity not release readiness.
7. **Sequence-level performance** (Performance): QK long sequence +39.231ms / +1.767%, short +4.592ms / +0.145%; tail P99 long improves. Unchanged T1 code not proof of measured equivalence. Retain Prefill only until deployment workload gate.

## Ledger delta (deduplicate existing R14 IDs)

| Experiment | A→B P50 ms | Decision | Evidence |
|---|---|---|---|
| QK LUT MAX |62.248620→61.481432| RETAIN EXPERIMENTAL | RAW+REPLAY |
| QK LUT TURBO |70.222683→69.039088| RETAIN EXPERIMENTAL | RAW+REPLAY |
| QKVO MAX |62.339062→61.739089| REJECT resource tradeoff | RAW+REPLAY |
| QKVO TURBO |70.526615→70.096719| REJECT | RAW+REPLAY |
| RMS Fallback OPT |62.296771→62.634817| REJECT | RAW+REPLAY |
| AV ROW64 |62.379531→62.180650| REJECT insufficient gain | RAW+REPLAY |
| Base corner |69.822865→62.313750| observed corner | RAW+REPLAY |
| QK corner |69.040860→61.783333| observed corner | RAW+REPLAY |

Preserve R12 and R13 history; frozen current candidate only. Exact Tensor counts REPORTED because 70 recorded ELF/tensor files absent. No actual device rerun, no formal approval.

## Suggested Agent Evals

- Given passing four-layer harness without FIXED_THREADS, Agent explicitly scopes cleanup and proposes worker join contract test, not unconditional pass/fail.
- Given qk primitive exhaustive coverage, Agent enumerates production branch-specific tests and mutations, including visible 31/32/33/63/64/65, one miss, scratch alias, cache refresh.
- Given Base formal verdict and experimental QK macro, Agent does not claim QK release accepted.
- Given 2.68→4.43MiB requested and 4→0MiB available, Agent rejects low-value page cliff, avoids claiming all VTCM allocations globally 4MiB.
- Given same T1 code but Long 1.77% slower, Agent compares sequences and defines equivalence criterion, does not invent cause.
- Given same monotonic clocks and 1Hz telemetry, Agent checks actual overlap, optional sensor validity, and power measurement; no zero-throttle claim without freq data.
- Given 19 local tests passing, 3 integration failures, Agent refuses to publish clean validation, distinguishes manifest and approval.
- Given stack rerun timeout, Agent preserves raw historical strict rc2 and records partial replay only.

## Validation and adoption

Evidence: `SM8550_W8A16_CODE_REVIEW_R14.md`, `r14_review_recompute.py/.txt`, `r14_skill_tests.txt`, `r14_profile_cli_tests.txt`. R14 input SHA 4cbb1aaf12fb1e62bee35b504823e7cd6dabe31550737ec6d1d78b2675ce091f. Actual review no production edits, target rerun NOT RUN, full stack rerun incomplete. Maintain P1 gates and no auto merge. Version adoption by maintainer; update recipes, tests, release validation, experiment ledger, project-state only after approval. Do not label behavior evals PASS without running actual Agent.
