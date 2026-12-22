# SM8550 W8A16 Decoder — R10 Code Review

- Review date: 2026-12-20; framework: NPU Skill Library v0.2.0 / npu-code-reviewer.
- Input: `r10-review-bundle-20261220.tar.gz`, SHA256 `ca672453a6cabcc15d3848d820ad8d5bccc072b85e30962a034533b7a57f0606`.
- Historical source recovery: previously supplied `r9-review-bundle-20261220.tar.gz`.
- Reported base commit `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee` with uncommitted candidate changes. No .git/ELF/SDK supplied; do not equate this with a reproducible release commit.
- Route `qnn_aligned_fixed_a16_v1`, QCS8550 kalama, transport 1, reported SDK 6.6.0.0 / Tools 19.0.07, V73 HVX128B, MAX, 4 workers. Build identities show `-O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize`.
- **Performance decision: RETAIN `PROJ_WEIGHT_DMA_SYNC` as an engineering candidate; REJECT current `PROJ_WEIGHT_DMA_ASYNC` versus the preferred sync variant. Do not promote default production build.** Code review disposition CHANGES REQUIRED (new Host contract defect); formal production acceptance BLOCKED (missing target evidence).
- Scope: read-only review, two prior/current snapshots, raw TSV, recorded build identities and disassembly, stack replay, independent Host RPC mock. No production edits, no target recompile or device execution. No device precision claim beyond supplied evidence.

## 1. Evidence contract and identity

Use `STATIC` (source/disassembly), `DERIVED` (arithmetic from source or raw), `RAW` (provided raw observations independently recomputed), `REPLAY-HOST` (local Host execution), `REPORTED` (summary without raw proof), `HYPOTHESIS`, `BLOCKED`. A pass of one scope never promotes another. Performance candidate is not production release.

### Identity audit

| Build | R10 matching | R10 mismatch | Absent |
|---|---:|---:|---:|
| var-a-copy4 |31|0|6|
| var-b-dma-sync |31|0|6|
| var-b-dma-sync-profile |31|0|6|
| var-c-dma-async |31|0|6|
| var-c-dma-async-profile |31|0|6|
| max-base |28|3|6|
| max-mask |28|3|6|
| Total |211|6|42|

R10 Handoff §1 claim of a single snapshot matching all seven builds is incorrect. All five new DMA builds match 31/31 accessible items. Historical `max-base` / `max-mask` each mismatch `src/fixed/dsp/fixed_prefill_hmx.c`, `src/fixed/host/fixed_call.h`, `scripts/build.sh`. Recovered the exact earlier versions from R9 archive; all six mismatch entries resolve to their recorded hashes. Thus 217/217 available entries match **when using correct snapshot per build**. Do not overwrite newer source with old snapshot. Missing 6 per build: `hexkl_micro.h`, `libhexkl_micro.a`, `decoder_block_host`, `libqcs_decoder_block_skel.so`, generated RPC stub/skel C. Recorded disassembly and symbols verified against identity, not regenerated from ELF. Manifest lists `artifacts/source/r9-execution-20261220.tar.gz` hash but actual nested archive absent; cannot independently verify it. Per-arm ELF, input/weights/constants hashes, actual clock/power logs and raw reference/output tensors absent. Single-factor source/flags comparisons supported, execution binding depends partly on report.

Flags: B vs A adds only `DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC`; C vs A only `...DMA_ASYNC`; profiled variants additionally `DECODER_BLOCK_PROFILE` and `...PRODUCER_PROFILE`. MAX/MASK vs MAX/Base adds SPLIT/MASK. No proof of actual frequency equality from flags alone. DMA sync/async can be compiled only with pipeline and blocks32; exclusivity checked in `scripts/build.sh:140–141`, `fixed_prefill_hmx.c:5–12`.

## 2. Performance audit (RAW)

`r10_review_recompute.py EXTRACTED_R10_ROOT [EXTRACTED_R9_ROOT]` (standard library) checks all 26 steps files / 15,576 rows: measured, transport/status=0, magic=1463239217, backend=2, workers=4, length=L+T, increasing interval; validates exact rep/position coverage per workload. Exclude rep0 per file. Time ms=(end_ns-start_ns)/1e6. Median standard; p95/p99 nearest rank ceil(q*n). Pair T512/T1 by same rep, never sum independent medians. Pairwise B<A is descriptive, not independent trials/confidence. Profile ticks /19200 ms (prior established 19.2 MHz). See `r10_review_recompute.txt` for per-arm stats and exact values.

### DMA double ABBA

Source `build/r9-dma-20261220/{sync,sync2,async-s1,async-s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`, 20/arm per comparison.

| Comparison | Metric | A P50 | B P50 | A P95 | B P95 | B<A |
|---|---|---:|---:|---:|---:|---:|
| COPY4 vs SYNC |T512|80.963724|71.461224|81.419687|72.538385|400/400|
| |T1|6.424791|6.393933|6.937187|7.283386|206/400|
| |paired|87.594922|77.922682|88.287292|79.418021|400/400|
| COPY4 vs ASYNC |T512|80.783074|76.947604|81.469739|78.414791|396/400|
| |T1|6.418620|6.457943|7.008542|6.904947|197/400|
| |paired|87.249974|83.288308|88.480520|85.044895|390/400|

SYNC T512 min/max 68.829479/72.652292 ms; A min/max 78.463542/81.507917. SYNC −9.502500 ms, −11.736738%; paired −9.672240 ms, −11.042010%. T1 mean nearly identical (6.522193/6.522065); p95 increases; no general Decode improvement claim. ASYNC still faster than COPY4, rejected relative to superior candidate, not a correctness failure or universally inferior strategy. SYNC/ASYNC are distinct ABBA comparisons to COPY4, not directly paired vs each other. Historical R9 MAX/MASK 80.870521 ms; R2 1645.857 ms -> 23.0315× mixed-workpoint gain. 70 ms min reached but median not reached. Freeze SYNC engineering candidate 71.461224 ms, retain prior 80.870521 rollback. All data engineering/advisory; lock/power/long-run acceptance not established.

### Continuous Decode: distinguish per-token and per-sequence

`build/r9-decode-ab-20261220/{a1,b1,b2,a2}/{short,long}/raw/steps.tsv`; each arm 10 complete sequences after warmup. Short 512 sequential KV appends L=0..511 (5120 tokens/arm); long imports prefix 3968 and appends L=3968..4095 (1280 tokens/arm). `fixed.c:149–168,306–359`: each call uses recorded hidden input, repeated prefix reset, not sampled full-model autoregressive generation; time includes input memcpy and host checked call, excludes prefix reset, final KV export and file output. Sequence span first start to final end includes between-call gaps. Raw logs confirm lengths/status, not output bytes.

| Metric | MAX/Base | MAX/MASK | Change |
|---|---:|---:|---:|
| short token P50 |6.163229|6.126953|−0.589%|
| short token P95 |7.126510|7.019635|−1.50%|
| short token P99 |8.420208|8.415417|similar|
| short sequence sum P50 |3179.258930|3168.987118|−0.323%|
| short sequence span P50 |3214.321093|3205.426822|−0.277%|
| long token P50 |17.319765|17.898775|+3.343%|
| long token P95 |19.928386|18.376615|−7.787%|
| long token P99 |20.253489|19.035000|−6.01%|
| long token Max |34.911042|21.637761|lower|
| long sequence sum P50 |2233.870756|2298.775518|+2.905%|
| long sequence span P50 |2245.994661|2307.987838|+2.760%|

Short evidence alleviates prior concern. Long trade-off remains (tail improved, median worsened); cannot prove no causal regression or attribute difference uniquely to bus fluctuation. T512 macro not on `run_one` path (`fixed_block.c:906–922`), but build layout, preceding setup, workpoint and input conditions can affect measurements. Tokens correlated by sequence and position; 5120/1280 not independent ABBA repetitions. Use position buckets and sequence-level repeats, predeclared workload acceptance. New DMA_SYNC continuous Decode not measured in R10; old MASK vs Base tests cannot certify current candidate. R9 P2-01 measurement CLOSED, performance policy PARTIAL. R9 P2-05 complete generation workload still PARTIAL.

## 3. DMA implementation review

`fixed_prefill_hmx.c:104–139,910–942,1047–1059,1368–1391,1394–1578`. Packed static weights aligned 2048; source cache flush at prepare returns error; descriptors heap allocation 128 bytes aligned 64 with 2 slots; `srcbypass=ON`, `dstbypass=OFF`, ordered, incomplete before kick; sync waits and checks DM0 error and descriptor COMPLETE before HMX. Disassembly `var-b-dma-sync/disassembly.txt:15820–15826`, addresses `0x11f24 dmstart`, `0x11f28 dmwait`, checks status bit and descriptor completion before HMX clear. Async disassembly has two start sites and error drain wait. VTCM slot 0 uses existing region, async slot 1 extends planner by 152 KiB plus alignment. No QKVO_VTCM or ACT_PARALLEL in candidate flags. SDK descriptor placement rule and unsigned-PD capability reported; actual SDK headers and hardware completion contracts unavailable. Do not generalize to other Hexagon revisions/PDs. Normal path preserves HMX/HVX producer-consumer, 3 background HVX workers plus caller producer; not 4 background consumers.

### Profile (RAW; COPY4 historical R9 baseline)

| Field (ms) | COPY4 R9 | SYNC R10 | ASYNC R10 |
|---|---:|---:|---:|
| Host wall |82.028|72.143646|77.941927|
| PROJECT |22.041|13.775052|18.400156|
| QKV_BIAS_WORK producer |21.373|13.074115|10.869219|
| ROPE_WORK tail join |0.627|0.660417|7.574583|
| PROJ_WEIGHT_COPY |9.663|1.675625|0.160625|
| PROJ_HMX_MM |4.718|4.498646|3.853646|
| PROJ_ACT_PACK |3.354|3.350781|3.332135|
| PROJ_READBACK |1.553|1.560677|1.553125|
| PROJ_MERGE |1.608|1.532292|1.470885|

Profile independent medians, nested producer timings; don't sum or calculate physical hardware utilization. ASYNC copy field = measured start/wait overhead (not full DMA busy time); apparent rate computed from it is not physical bandwidth. ASYNC tail +6.914 ms vs SYNC, producer −2.205 ms, measured project +4.625 ms; plausible DDR/AXI contention, but no PMU, clock, queue timeline, stall or DMA occupancy proof. Other hypotheses: cache behavior, publication cadence, producer/consumer imbalance, worker scheduling. Reject current async config without claiming causal proof. Reopen only with new hypothesis and direct SYNC-vs-ASYNC ABBA, per-chunk timeline plus resource measurements.

### Weight byte correction (DERIVED)

Handoff reports 24.75 MiB and ~14.8 GB/s; this is not the candidate's static weight transfer total. `fixed_prefill.c:1197–1199,1343,1388–1389,1420,1500–1505`, `fixed_prefill_hmx.c:58–59,1406–1407,1442–1443,1489–1494`: 8 attention tiles of 64 rows, 2 FFN groups of 256 rows. Each op transfers K*32 per output tile, K*N per invocation. Q/K/V/O weights 1.75 MiB x8 =14 MiB; gate/up/down weights 12.46875 MiB x2 =24.9375 MiB. Total 40,828,928 B =38.9375 MiB, 1176 descriptors (512 QKVO +664 FFN). 24.75 MiB is not the complete weight total. For full normal successful candidate, modeled logical payload / measured SYNC copy P50 =24.37 decimal GB/s (22.69 GiB/s), **not measured physical DDR bandwidth**. Add DMA bytes/kicks/wait/error counters; verify against memory instrumentation. Actual cache/AXI traffic and bus utilization unknown.

## 4. Findings (ordered)

### R10-P1-01 — Unknown reply status misclassified as safe rejection (FAIL, REPLAY-HOST)

Source `src/fixed/host/fixed_call.h:87–127,156–168`, `src/common/decoder_block.h:231–233`, `service_fixed.c:313–355`. New checked outcome API handles transport failure, invalid magic/version, success envelope mismatch, and changed length. However any nonzero status with acceptable identity fields and length==expected returns REJECTED, including an undefined status 999. Contract says malformed/untrusted envelope must be UNKNOWN and poison session. Current implementation accepts unrecognized status and client calls again. Host output is not committed, but caller may retry against unknown remote state.

Executed `python3 r10_host_contract_probe.py /tmp/r10` (compiles actual header with minimal generated SDK RPC mocks, not actual DSP). Output:

```
mode=0 rc=0 expected=0 poison=0 length=513 output_unchanged=0
mode=1 rc=2 expected=2 poison=0 length=512 output_unchanged=1
unknown_status subsequent_rc=2 rpc_calls=2
mode=2 rc=2 expected=3 poison=0 length=512 output_unchanged=1
mode=3 rc=3 expected=3 poison=1 length=512 output_unchanged=1
mode=4 rc=3 expected=3 poison=1 length=512 output_unchanged=1
```

Exit 1 expected finding. Not observed real transport corruption. Fix allowlist of documented non-committing business statuses for current route/version (including diagnostic STOP only if contract explicitly permits it); any undefined/untrusted status -> UNKNOWN. Validate exact error envelope identity per service semantics; do not merely allow any nonzero status. Add test for unknown status, mixed invalid status/length/backend/workers, committed response lost, malformed success, known rejection, no output modification, poison blocks later RPC, mutation catches missing guard. Do not change DSP oracle/thresholds. Acceptance: probe exit 0 and integrated production recovery tests; preserve legitimate documented rejection semantics.

### R10-P1-02 — DMA error completion and ownership proof missing (OPEN, STATIC risk)

`fixed_prefill_hmx.c:1381–1390` compiler barrier + dmstart/dmwait; `1475–1479` clears local inflight before checking wait result; `1493–1498` sync error returns; `1570–1577` async drain ignores dmwait status; `945–957` destroy frees descriptor/source and releases VTCM without separate DMA state. Success-path checks sensible. On error, code assumes dmwait return always means engine quiescent and DMA-visible descriptor and payload ordering correct. Cannot verify SDK guarantee with current bundle; not a confirmed UAF or cache fault. `qurt_user_dma_dmsyncht()` listed in handoff but not called in candidate source; no claim required or optional without SDK. Need explicit SDK rules for DM0 scope/ownership, descriptor memory attributes, cache clean, ordering, dstate visibility, successful completion vs error quiescence, reset/drain and slot HMX read completion; compiler barrier not independent hardware fence proof. If dmwait error does not guarantee quiescence, retain state `FAILED_UNDRAINED`, poison session, drain/reset per SDK before reuse/release. Require engine-level arbitration or proof of thread/session isolation, especially multiple sessions. Do not blindly add guessed intrinsics or relax timeouts. Fault injection at first/middle/last DMA, incomplete descriptor/error, HMX failure while next transfer inflight, publish failure, join, reset/retry/close and resource failures. Verify no early output/KV commit, no memory reuse before proven completion, no deadlock; device tests and SDK evidence required. Retain SYNC as normal-path experimental candidate.

### R10-P1-03 — Production client state machine not integrated / recovery incomplete (PARTIAL, STATIC)

`fixed_call.h:137–193`: typed client struct + poison state and retryable release added. Good direction. `fixed.c:149–168,193–245,385–407` benchmark still uses stateless wrappers and direct load/close, aborts on failures; it does not test the new persistent client wrapper. `client_close_retry:171–193` keeps `open` after ambiguous raw close, subsequent calls attempt release again; distinguish release pending vs close unknown vs closed, reconcile handle generation/domain reset according to SDK. No open/load/truncate/write_kv typed wrapper in this file; public mutable state must be synchronized or explicitly single owner. Existing DSP session owner checks do not solve Host-side races or ambiguous transport completion. Known `REJECTED` only safe for documented no-commit status and trusted length; RPC reply transport OK not sufficient. Test lost reply after commit, invalid envelope, close response lost after successful release, retry release on same owner, handle invalidation/domain reset, concurrent calls and prefix updates. Formal recoverable client integration + owner/thread contract and multi-session device arbitration required. Do not mark P1 closed because wrapper exists.

### R10-P1-04 — Formal release / QNN precision / runtime stack / sustained power (BLOCKED)

Carry R9 P1-01..04. Source flags do not prove default build unchanged; actual release commit and default/dynamic isolation regression missing. 648/648 EXACT, permission success and SDK observations REPORTED; raw outputs, input identity and oracle bytes not present. No new 17-node HTP dump, full QNN aligned acceptance, 10–30 min continuous thermal/power/clock record or current DMA_SYNC long Decode. No target compile/replay on reviewer side. Require formal build, independent reference bytes and all applicable numerical gates; real runtime stack and external budgets; continuous thermal and power workload at MAX/TURBO with HMX frequency status, latency drift and actual session owner lifecycle. No fabricated PASS; freeze experimental candidate, keep default unmodified.

### R10-P2-01 — Snapshot identity statement and archive completeness (STATIC CONFIRMED)

See §1. Recoverable historical mismatches, not new DMA candidate hash failure. Update Handoff to two snapshots; include per-arm identity and raw artifact/hash mapping, not only representative build flags. Supply missing dependencies where licensing permits; record exact SDK revision/header hash if redistribution prohibited. Check `.git`/release and actual ELF. Acceptance tool must return BLOCKED for absent artifacts, distinguish history from current.

### R10-P2-02 — Weight bandwidth and contention attribution (STATIC/DERIVED)

See §3. Correct 38.9375 MiB / 1176 modeled descriptors, verify counts independently; report GB/s vs GiB/s and distinguish logical effective rate from physical bandwidth. `PROJ_WEIGHT_COPY` ASYNC is kick/wait profile, not elapsed DMA transfer. HMX API time not occupancy. Add non-perturbative per-chunk publish/consume and DMA start/complete timestamps, PMU if available, control clocks. Avoid claim that SYNC eliminates all L2 effects or ASYNC cause is proven. Preserve rejected recipe with reopen condition.

### R10-P2-03 — Workload-level Decode policy (RAW)

See §2. Short token median and sequence totals slightly improve; long median +3.34%, sequence sum +2.91% despite better tail. Do not declare no causal regression. Benchmark new DMA_SYNC vs COPY4 for both independent and continuous KV appends, per-position buckets, full Prefill + N next calls and workload distribution. Report paired totals and per-sequence dispersion, not pooling correlated tokens as independent samples. Predefine p50/p95/energy acceptance and do not invent a universal throughput claim.

### R10-P2-04 — Retain synchronous DMA; defer async until resource-balanced hypothesis (RAW/HYPOTHESIS)

Current preferred B. C still better than A but lower than B. Do not spend next round optimizing producer alone. On new hypothesis only: measure consumer active time, queue backlog and publication cadence, investigate rate limiting/batched DMA, worker count or dataflow with same workload and direct A/B; evaluate complete PROJECT and full workload, maintain numerical and stack contracts. Do not sacrifice 3 background consumers without controlled experiment. Prefer release gates now.

### R10-P2-05 — Next hotspots and setup overhead (DERIVED)

SYNC raw profile host p50 72.143646 ms; PROJECT 13.775052, SWIGLU 11.749740, PREP 10.096875, QK_WORK 7.165, SOFTMAX_WORK 6.459740, MIDDLE 5.935781, BIAS_ROPE 5.927292, AV_WORK 3.796354, COMMIT 2.784792. KV_CONVERT .864844. Independent medians not additive. Projection weight copy now 1.676 ms; additional reduction alone cannot save much more than its exposed cost. Producer dominant next HMX MM/clear 4.499, activation pack 3.351; instrument completion and actual dataflow. SwiGLU, RMS, QK next hotspots; reuse V0.2 recipes, query rejected experiments (EXACT_ROOT_ONCE, LUT8, single-thread fusion, GROUP8, CHUNK512, COPY8). First close P1, then isolate one change; 70 ms p50 exploration (~1.46 ms improvement), no performance promise. Record prepare/load time including cache flush; warm/cold and session reuse separately. Evaluate TURBO + SYNC for energy/latency tradeoff independently, not extrapolate MAX gain.

### Stack audit scope reconciliation (REPLAY; no new stack defect)

14 strict audits over seven recorded disassemblies using `tools/common/stack_audit.py path qcs_decoder_block_skel_handle_invoke 8192 --require-external-budgets` and `... fixed_worker_main 4096 ...`. No-profile main **5960 B**, worker 3240 B (max-base 3304); profile main **6320 B**, worker 3240 B. Initially auditing the narrower `qcs_decoder_block_run` entry returned 5920/6280 B; default FastRPC wrapper contributes exactly 40 B. Handoff values are correct for the full entry; do not report a discrepancy or omit wrapper. All 14 linked-image subtotals PASS, strict exit 2 because external budgets unknown. Main deepest `av_backend -> hexkl_micro_hmx_rm_to_wh_i8 -> _HAP_debug_v2 -> vsnprintf`; worker RoPE -> floor; Base RMS -> sqrt. External calls include `qurt_mem_cache_clean` in new DMA builds. Static direct-call subtotal is not complete runtime high-water. R9 stack gate remains BLOCKED. Audit load, failure, release and all worker entry paths on target; no budget relaxation.

## 5. R9 closure matrix and execution backlog

| ID | Decision |
|---|---|
| R9-P1-01..04 | BLOCKED; R10 P1-01..04 |
| R9-P2-01 | measurement CLOSED, workload policy PARTIAL (long tradeoff) |
| R9-P2-02 | CLOSED classification, sustained thermal remains blocked |
| R9-P2-03 | retain prior RAW Host TSan scope, no new TSan evidence |
| R9-P2-04 | CLOSED experiment; SYNC RETAIN, ASYNC REJECT current config; production DMA contract OPEN |
| R9-P2-05 | PARTIAL; continuous recorded-input KV appends, not full model generation |
| R9-P2-06 | DEFER pending release gates |
| EXACT_ROOT_ONCE | retain prior REJECT |

Agent execution order:

1. Freeze R10 MAX/MASK + DMA_SYNC 71.461224 ms engineering candidate and R9 COPY4 rollback. Reverify exact current source and compiler flags. Do not promote default.
2. Fix typed Host status allowlist; integrate production client recovery/owner state machine; execute Host mock and mutation plus target fault injection. Separate local output atomicity from remote KV commit.
3. Document SDK DMA completion/cache/ownership/error contract, check descriptor limits and VTCM plan, add fault tests and multi-session arbitration; never free uncertain inflight buffers. Preserve SYNC candidate if gates pass.
4. Resolve evidence mapping, output hashes/CPU+QNN reference tensors, formal release/dynamic isolation, Stack High-water and external budgets, sustained thermal/power and continuous Decode for actual candidate. Separate short-burst from sustained. Use two workpoints independently.
5. Correct weight counters and root-cause grade, record SYNC/ASYNC performance decision in evidence ledger. Only after correctness and baseline stability, investigate HMX activation/producer or SwiGLU/RMS hotspots with new hypotheses. No blanket optimization of async; no unjustified macro promotion.
6. Submit Knowledge Delta for maintainer approval. Do not self-update Skill Library core rules or promote reported evidence to validated universal recipes.

## 6. Verification matrix

| Item | Status |
|---|---|
| Archive extraction and input SHA | PASS |
| Five DMA identities | 155/155 available match |
| Two historic identities | 56/62 current match; six recovered exactly from R9; 62/62 historical match |
| Absent identity records | 42 (6/build), BLOCKED full reproduction |
| RPC steps | 15,576/15,576 validation; 26 files |
| Double ABBA / sequence stats / profiles | RAW recomputed PASS |
| Host status Mock | FAIL unknown status; success/known reject/transport/malformed magic controls passed |
| 14 strict FastRPC/worker-entry stack audits | linked subtotal PASS, 14 exit 2 (external budgets) |
| Actual DMA target compile/runtime faults | NOT RUN |
| 648/648 byte exact | REPORTED; raw tensor evidence absent |
| Real QNN 17-node dump | UNVERIFIED |
| Continuous actual DMA_SYNC Decode | UNVERIFIED beyond paired one T1 |
| Sustained thermal and power | BLOCKED |
| Production release | CHANGES REQUIRED / BLOCKED |

Reproduction commands: safely extract both archives to separate directories; `python3 r10_review_recompute.py R10_ROOT R9_ROOT > r10_review_recompute.txt`; `python3 r10_host_contract_probe.py R10_ROOT` (expected exit 1 on current source); supplied script runs stack audits as above. No SDK/device dependencies for these commands. Do not use mocks as target evidence.

## 7. Agent Handoff

For each finding: ID/severity/status, changed files and SHA, enabled flags, source line evidence, input/shape and oracle contract, failure and mutation tests, resource ownership and error drain, target assembly and stack proof, raw ABBA per-arm identity and power state, workload-level latency and accuracy, remaining limits. Use PASS/FAIL/BLOCKED/NOT RUN/UNVERIFIED separately from RETAIN/REJECT. No relaxation of precision/stack/release gates; do not claim QNN bit-exact without same-node reference. Keep all historical negative results condition-scoped. See `R10_KNOWLEDGE_DELTA.md` for maintainer proposal, not installed skill update.
