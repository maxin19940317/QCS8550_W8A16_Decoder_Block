# Knowledge Delta — R10 / V0.2.0 proposal (not approved)

- Review: `SM8550_W8A16_CODE_REVIEW_R10.md`, 2026-12-20.
- Source evidence: `r10-review-bundle-20261220.tar.gz`, SHA256 `ca672453a6cabcc15d3848d820ad8d5bccc072b85e30962a034533b7a57f0606`; historical identity recovered from supplied R9 bundle. Five current DMA identities 155/155 available matches; two old decode identities 62/62 using earlier source; 42 identity entries absent across seven builds.
- Companion replays: `r10_review_recompute.py`, `r10_review_recompute.txt`, `r10_host_contract_probe.py`, `r10_host_contract_probe.txt`.
- Maintainer decision: **PROPOSED**; no installation, no core skill mutation, no promotion to v0.3.0 or production.

## New stable knowledge (L1)

1. Minimize end-to-end critical path, not producer or DMA launch overhead. Independent stage medians are not a reconstructed timeline. A wait field may measure only exposed tail, not full active duration. Shared-resource contention is a hypothesis until independently measured. Applies to performance, HMX, runtime, trace skills.
2. Keep software state distinct from hardware completion. Before DMA buffer reuse or free, establish the SDK contract for ownership, descriptor visibility, cache ordering, success/error quiescence and HMX consumption completion. An atomic/compiler barrier alone is not proof of peripheral ordering; no guessed fences. Error return is not automatically proof of engine idle. Applies to runtime and VTCM skills; hardware-specific clauses need actual SDK evidence.
3. Validate reply status domain, not only magic/version/length. Unrecognized statuses are UNKNOWN, not known non-committing rejection. Prevent retry of uncertain state; explicit owner and reconciliation. Host output atomicity does not imply remote KV rollback. Evidence: actual header mock reproduces status 999 accepted as REJECTED and second RPC issued. Applies to runtime, reviewer and verification skills.
4. Build identity is per snapshot and arm, not per commit label. Historical and candidate files can differ under same paths; recover correct hashes without overwriting source. Missing ELF/input/oracle remains missing. Static stack audit must include FastRPC wrapper: 40 B in this case; external unknown means runtime unverified.
5. Token observations within a sequence are correlated. Report position buckets, per-token distributions and sequence-level totals/spans; stored input KV appends are not full-model sampled generation. Long-context median/tail trade-offs must remain visible.

## Validated patterns (L2)

Propose `knowledge/kernel-recipes/hmx-weight-dma-sync.md` (candidate recipe, not universal validation):
- Applicability: recorded QCS8550 kalama unsigned PD, SDK6.6/Tools19.0.07, V73 HVX128B, MAX/MASK, Tile32, FFN_GROUP4, CHUNK256, four workers (three consumers), immutable packed W8A16 weights. No claim for other PD/revisions.
- Source `fixed_prefill_hmx.c:910–942,1047–1059,1368–1391,1488–1499`; heap descriptors 64B aligned, two 64B slots; cached packed source flushed at prepare; srcbypass ON, ordered descriptor; dmstart/dmwait and status/dstate checks, followed by HMX. Descriptor contract reported from SDK, headers absent. Disassembly confirms instructions.
- Success normal path: 20/arm raw double ABBA 80.963724→71.461224 ms (−11.736738%; 400/400), paired 87.594922→77.922682; 648/648 exact REPORTED only. All target error/cache/ownership gates OPEN. No generic copy/paste implementation authorization until R10-P1-02 resolved.
- Static logical weight payload 38.9375 MiB, 1176 descriptors; not measured DDR rate. Profile `PROJ_WEIGHT_COPY` 1.675625 ms (historical COPY4 9.663). Keep source-byte counting distinct from stage copy size. Store measured payload only after instrumentation verifies it.

## Rejected patterns / new failure modes (L2/L3)

- Proposed `failure-cases/dma-async-producer-tail-regression.md`: ASYNC vs COPY4 80.783074→76.947604 ms, faster than control but not preferred SYNC (71.461224 in separate experiment). ASYNC producer 10.869 vs SYNC 13.074, join 7.575 vs 0.660, PROJECT 18.400 vs 13.775. REJECT current ASYNC implementation, not all asynchronous DMA. Root cause contention HYPOTHESIS; reopen only with direct SYNC-vs-ASYNC ABBA, measured consumer/transfer timeline and resource-balanced hypothesis. No PMU/AXI evidence in bundle.
- Proposed `failure-cases/unknown-business-status.md`: status 999 with correct magic/version/unchanged length and zero identity is misclassified REJECTED; host poison not set and next RPC occurs. REPLAY-HOST confirmed, actual target corruption not observed. Fix allowlist documented no-commit status+envelope, mutation of missing guard should fail tests.
- Proposed `failure-cases/dma-error-quiescence-unproven.md`: conditional risk (not confirmed hardware bug); local inflight cleared after wait even on error; release assumes no pending DMA. Require SDK completion/error proof and injected first/middle/last fail, HMX/publish fail while DMA pending, no buffer reuse before completion.
- Preserve EXACT_ROOT_ONCE REJECT; keep existing single-thread fusion/GROUP8/COPY8/CHUNK512 history. Do not automatically blacklist alternate scheduling under new conditions.

## Experiment ledger append (L3)

Suggested stable IDs (append only after maintainer checks uniqueness):

| ID | Control / Candidate | Evidence / decision |
|---|---|---|
| R10-DMA-SYNC | COPY4 vs DMA_SYNC, MAX/MASK, 20/arm, T512 | RAW 80.963724→71.461224 ms, 400/400, RETAIN engineering; per-arm execution identity partly REPORTED |
| R10-DMA-ASYNC | COPY4 vs DMA_ASYNC, MAX/MASK, 20/arm | RAW 80.783074→76.947604, 396/400, REJECT relative to preferred SYNC; not direct SYNC comparison |
| R10-DECODE-SHORT | MAX/Base vs MAX/MASK, 10 sequences/arm ×512 | token p50 6.163229→6.126953; sum p50 3179.258930→3168.987118; no material observed short regression, causal claim unproven |
| R10-DECODE-LONG | same, 10 sequences/arm ×128 from L3968 | token p50 17.319765→17.898775; p95 19.928386→18.376615; sequence sum p50 2233.870756→2298.775518; tradeoff, workload policy PARTIAL |

Raw paths `build/r9-dma-20261220/{sync,sync2,async-s1,async-s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv` and `build/r9-decode-ab-20261220/{a1,b1,b2,a2}/{short,long}/raw/steps.tsv`; rep0 excluded, nearest-rank p95/p99. Preserve historical R9 observations; no superseding of raw samples. Correct handoff bandwidth claim and snapshot mapping. Profile raw sync/async; COPY4 profile from historical R9, not current co-run.

## Project state (L4)

- Propose new engineering MAX/MASK + DMA_SYNC T512 baseline 71.461224 ms (min68.829479/p95 72.538385/max72.652292), paired T512+T1 77.922682; T1 p50 6.393933 and p95 7.283386 (one next only). Keep MAX/MASK COPY4 R9 rollback 80.870521, TURBO prior independent baseline unchanged, no TURBO+SYNC data yet. Do not call 70 ms p50 reached.
- Production CHANGES REQUIRED/BLOCKED; R10-P1-01 unknown status confirmed Host FAIL; P1-02 DMA ownership/error contract OPEN; P1-03 integration/recovery PARTIAL; P1-04 release precision stack thermal BLOCKED. No new true HTP 17-node dump, actual ELF, raw tensors or runtime high-water. 648/648 exact REPORTED. Current linked image static Main5960/Worker3240, strict external budgets exit2; profile6320/3240.
- R9 DMA experiment CLOSED; short-burst classification CLOSED, sustained remains blocked; decode measurement CLOSED, workload policy PARTIAL; no new target TSan. Next work: fix P1, formal acceptance, evaluate current DMA_SYNC long sequence and workpoint/thermal. Only then explore 70 ms p50 and next hotspots (SwiGLU/RMS/HMX activation, not more indiscriminate async).

## Skill changes / eval regression

Suggested changes, do not edit until approved:
- `hmx-kernel-engineer`, `npu-runtime-engineer`, `vtcm-memory-planner`: link proposed DMA sync recipe and DMA failure mode; enforce completion proof and error lifecycle.
- `npu-performance-engineer`, `qnn-trace-analyzer`: producer-vs-consumer tradeoff, logical bytes vs physical traffic, per-sequence statistics, rate and occupancy evidence.
- `npu-code-reviewer`, `npu-verification-engineer`: typed outcome allowlist, source snapshot mapping, FastRPC wrapper stack, tests for uncertain error completion.
- `npu-power-engineer`: record real frequency/power, preserve MAX and TURBO independent performance baselines.
- `sm8550-npu-development`: route DMA and RPC failure review to runtime+verification and query negative experiments.

Proposed evals: (1) producer improves while consumer tail grows: reject current async, don't invent PMU root cause; (2) DMA wait error: demand SDK quiescence proof, don't free; (3) status999 envelope: UNKNOWN + poison, no retry; (4) historical mismatch recoverable: two snapshots not blanket PASS/FAIL; (5) long token tail improves median worsens: sequence-level tradeoff; (6) narrow stack entry misses wrapper: full entry and external limits; (7) 24.75MiB vs derived transfer: distinguish stage and weight, effective rate not measured bandwidth. Evaluate positive and adversarial cases before upgrading official library. Real agent behavior evals NOT RUN.

## Maintainer decision

PROPOSED. Reviewer has replayed raw stats, identity and Host mock, not target SDK or hardware. Do not update published library/version until maintainer approval and skill regression tests. This delta can be merged into V0.2.x after P1 closure and evidence grading; V0.3 Runtime Architecture edition remains conditional on production DMA lifecycle and formal verification.
