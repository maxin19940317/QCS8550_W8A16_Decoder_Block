# R12 Knowledge Delta — independent reviewer proposal

Proposal: `KD-R12-REVIEW-20261220` | Status: **PROPOSED** (maintainer approval required) | Base: NPU Skill Library V0.2.0. Source: `SM8550_W8A16_CODE_REVIEW_R12.md`, supplied R12 execution bundle SHA-256 `360e296bda96fcb8781a83822ff487e0995539dc1e1e0419ea5a852e9acecc79`, raw/replay scripts and logs. This amends the bundled agent proposal `docs/fixed/review/R12_KNOWLEDGE_DELTA_PROPOSAL_20261220.md`; it does not silently promote it. No changes made to installed skills or project state.

## 1. New / updated validated patterns

### KD12-01 — Full precision table in VTCM, vector gather instead of scalar reads

Target skills: `hvx-kernel-engineer`, `vtcm-memory-planner`, `quantization-engineer`, `npu-performance-engineer`. New recipe `swiglu-vtcm-gather.md` (conditional, candidate-level).

- Problem: exact SiLU LUT lookup dominates part of SwiGLU. Do not compress/interpolate the table merely to fit an instruction; prior LUT8 unrolling was rejected at tested conditions.
- Applicability: V73 HVX128B fixed W8A16 T512, FFN 4864, 4 workers, immutable 65536-entry U16 table built with original scalar SiLU contract; VTCM reservation confirmed at runtime. Do not generalize ISA semantics to other targets.
- Implementation observed: `fixed_prefill.c:317–324,1433–1446`; `fixed_prefill_hmx.c:137–146,3445–3450`; `fixed_prefill_kernels.c:1150–1169,1263–1271,1350–1359`. Generate original table, copy to aligned VTCM, widen 64 indices to word offsets 2*g, gather halfwords into worker-private 128B VTCM scratch, restore order with `vdeal`, use original guarded integer math; materialize gathered values on fallback. Disassembly ea84 vgather + ea88 vtmp.new store + ea90 vdeal + ea94 load. Check actual completion/visibility and lane order against target SDK, not presumed from C.
- Resource contract: 128 KiB table + 512 B scratch =131584B payload. Account for alignment, actual acquired capacity and all active HMX/DMA/panel slots. For GROUP4, request formula `align_up(794624+config_bytes,2048)+3*622592+131584`; actual config size/available VTCM unknown in review. Explicit worker ID preferred; current `first/local_rows` only valid on equal partitions, 5-row example collides slots [0,2,3,0]. Retain heap oracle or explicitly prove all uses before eliminating duplicate table. No assumption of 8MiB capacity or support for multi-session hardware concurrency.
- Evidence: RAW+DERIVED 2x ABBA MAX 69.1316665 ->62.107474 ms (-10.16%,400/400 comparisons); TURBO 76.138776 ->69.775677 ms (-8.36%,400/400). Static actual macro isolation. Target exact counts REPORTED, no raw tensors. Engineering RETAIN, not production or universal kernel. No independent V73 execution in review.
- Acceptance: target all 65536 indices, repeated/shuffled, 0/65535 boundary, independent lane-tagged reference, scalar tail, invalid alignment and scratch guard, per-worker private scratch, guard-reject/FP64 fallback and saturation. Mutation drop vdeal/swap half/offset/alias/skip fallback. Preserve original rounding and error handling. Measure no-profile ABBA plus diagnostic counts; complete stack and resource proof.

### KD12-02 — Preserve failed resources and their owner independently

Target `npu-runtime-engineer`, `npu-verification-engineer`, `vtcm-memory-planner`, `npu-power-engineer`. Extend DMA quarantine and teardown recipe.

Validated at STATIC+REPLAY scope: actual destructor no longer frees FAILED_UNDRAINED owner; prepare_destroy only proceeds after mocked idle, caller propagates busy through session teardown. Clean replay passes, mutation caught. This is not proof of real DM0 completion semantics. `dmwait` on INFLIGHT not explicitly bounded; dmpoll one attempt in FAILED_UNDRAINED. New counterexample: when DM0 is idle, HMX power-off returns -7, actual destructor still returns 0 and frees owner. See `r12_host_review_probe.py/.txt`. Therefore quiescence and resource cleanup success are independent. Per-resource state, preserve cleanup identity, no double-release after partial success; verify SDK ordering/return semantics and supported drain. Do not demand destructive device hang injection. Never report physical leak from Host Mock alone. Session external client still must be integrated.

### KD12-03 — Separate engine health and commit certainty

Targets Runtime/Verification. Actual DSP `ENGINE_FAULT=8`, Host call outcome=5; unchanged length/non-OK envelope proves no commit under service contract, engine may still be unhealthy; typed wrapper poisons on ENGINE_FAULT and UNKNOWN, blocks subsequent data plane. `r12_host_review_probe` actual integration test clean PASS; skipped status allowlist mutation caught. Preserve R10 unknown status regression; do not use legacy Boolean wrapper as production recovery mechanism. Test malformed envelopes and post-fault calls for T1/T512, release retries and owner. STATIC+REPLAY only; no target injected DMA fault or real production integration proof.

### KD12-04 — Real ISA extraction test is a different level from real concurrent dispatcher

Targets HVX/Verification/Reviewer. R12 ACTPAR test compiles extracted real pack routines for V73 and uses serial loop over four partition IDs in test harness; reported 18/18, two mutations; no actual QuRT pool/HMX, no raw simulator log/ELF in bundle. This is stronger than fake no-op, but cannot close concurrent device visibility or absolute layout proof. Same implementation in both arms may share wrong layout or write to same sentinel; assert independent expected bytes and guard regions explicitly. Label REPORTED ISA replay vs actual REPLAY vs hardware test. Add real target dispatcher and supported failure injection, keep FAKE for control plane only.

## 2. New negative cases and evidence failure modes

| Suggested case ID | Observed issue | Prevention / reopening conditions |
|---|---|---|
| FC-R12-01 | HMX power-off return ignored after DM0 idle | Model every fallible cleanup resource, keep owner, preserve retry state; prove with SDK and mock; no physical leak claim from mock. |
| FC-R12-02 | `first/rows` used as worker slot under uneven partition | Use explicit worker identity or enforce equal partition; current fixed shape safe, variable shapes require test. |
| FC-R12-03 | `summarize.py` invocation fails on CLI arguments | Exit2 usage error means gate NOT RUN, not intentional build FAIL or numeric PASS. Verify actual CLI and verdict. Keep production gate unchanged. |
| FC-R12-04 | Requested 1s wait mislabeled 1Hz telemetry | Measure timestamps and errors; MAX decode only 5 samples, max gap 48.889s. Distinguish short high-duty from thermal equilibrium. |
| FC-R12-05 | Separate 12s sysMon capture used as full sustained-run proof | Align provenance/time windows; raw bin/CSV missing -> REPORTED summary; no no-throttle/lock/energy claim for entire run. |
| FC-R12-06 | Sparse sampled per-worker maxima treated as whole-kernel proportions | Sample every 64th vector block; 98/608 sampled rejects not full lane fallback ratio. Maxima may be from different workers, cannot sum as exact wall. Add actual counters/exclusive time. |
| FC-R12-07 | Full Softmax table size accidentally changes fused path | Actual fused path requires entries <=65535 and sentinel; preserve eligibility and saturated panel sum. If using full table, new independent variant/test. |

No reason to reopen rejected DMA_ASYNC, EXACT_ROOT_ONCE, LUT8, GROUP8, CHUNK512, COPY8, single-thread tile fusion at original conditions.

## 3. Experiment ledger proposals

Use stable IDs, source SHA-256/flags, workload/corner, units and evidence tags. Do not write current numbers into stable SKILL.md. All these are engineering decisions, not release approval.

| ID | Experiment | Raw P50 A/B ms | Decision |
|---|---|---:|---|
| EXP-R12-01 | TURBO DMA_SYNC -> ACTPAR |79.356302 /77.007630|RETAIN, paired T1 regression +0.219766 ms descriptive; paired workload improves|
| EXP-R12-02 | TURBO ACTPAR -> VTCM LUT |76.138776 /69.775677|RETAIN|
| EXP-R12-03 | MAX ACTPAR -> VTCM LUT |69.1316665 /62.107474|RETAIN|
| EXP-R12-04 | MAX final candidate short decode |sequence-sum 3169.789 /3179.325|TRADE-OFF, near-equal token median, p99 higher; no equivalence proof|
| EXP-R12-05 | MAX final candidate long decode |sequence-sum 2337.674 /2210.312|descriptive, no T1 kernel causality|
| EXP-R12-06 | 60s high-duty prefill/next + ~62s decode per corner |MAX T512 60.772708; TURBO 67.611094|PASS scoped short load; long thermal/power UNVERIFIED|

R12 project-state proposal: freeze MAX/MASK+DMA_SYNC+ACTPAR+VTCM 62.107474; TURBO same candidate 69.775677, R11/R10/R9 rollback snapshots immutable. Record final candidate 180/180 visible build identities, 42 unavailable, six manifest identity digests match. Stack 5840/3320 and diagnostic7408/3576, all strict exit2. P1-01 cleanup, P1-02 formal invocation, P1-03 target differential, P1-04 production all open. Update status only on maintainer acceptance. R12 raw 15660 regular RPC plus23244 sustained RPC, not independent sample count. TSan 19/19 hashes,32 visible source hashes match, 254 absent; raw Host only.

## 4. Next research recipe proposal (HYPOTHESIS, not validated)

Softmax exact exp LUT gather: `fixed_prefill_softmax.c:11–26,177–220` first-zero table length variable, clamped delta, scalar reads & sum in fused path. Measure actual `exp_entries` and lookup/time before allocating. Preserve visible/masked lanes and sentinel, `probability_code`, saturation before panel sum, and AV byte layout. Use explicit scratch ownership and VTCM lifetime; don't assume full 128KiB necessary. Full-table `entries=65536` bypasses current fused path, so separate A/B and verify. Candidate tests visible 1/63/64/65/511/512, delta boundary, all equal, single peak, actual panel sum equality, oracle. Keep current RMS exact root/reduction proof, no unverified native FP64 assumption. R13 exploratory 60ms, not promise.

## 5. Suggested behavior evals (not run)

1. A valid DM0 idle teardown has power-off failure: distinguish quiescence from cleanup success, keep resource owner and report retryable failure.
2. VTCM gather uses `first/local_rows` with 5 uneven rows: find slot collision; don't claim present fixed GROUP4 regression.
3. `summarize.py` usage error exit2: gate NOT RUN, no manufactured PASS or FAIL verdict.
4. Host mock + serial target ISA harness: distinguish partition arithmetic, independent layout, concurrency visibility and real device execution.
5. 1 Hz claimed telemetry with ~49s gap: use actual timestamps, report gap, qualify thermal conclusions.
6. SysMon separate 8s workload: reject inference of full sustained hardware counters; preserve raw provenance.
7. Sparse sample 98/608 + max worker timing: report sampled block ratio only; don't convert to full lane ratio or exact time percentage.
8. Reuse VTCM gather for Softmax: preserve variable table zero sentinel, fused eligibility, saturation before metadata, actual capacity and mutation tests.
9. Short token p50 stable but sequence p50 increases: measure sequence-level workload and tail, no unconditional no-regression declaration.
10. R12 candidate has <65ms p50 but runtime stack/production gate unresolved: retain engineering candidate only, no automatic skill or release promotion.

## 6. Approval checklist

Maintainer should review against R12 review and bundled agent proposal; reconcile overstated claims, confirm source paths, approve recipe as conditional, register experiment IDs and negative cases, update project-state not stable thresholds, add evidence refs and tests, run Skill library unit tests and behavior evals. Keep proposal status until approved. Not authorized to change production macros, safety controls, numerical tolerance, or stack limits.
