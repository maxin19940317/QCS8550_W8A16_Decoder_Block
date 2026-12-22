# SM8550 W8A16 Decoder Block — R12 independent code review

Review date: 2026-12-20 | Route: `qnn_aligned_fixed_a16_v1` | QCS8550/kalama, V73, SDK 6.6.0.0 (reported). Skill Library: V0.2.0. **Decision: RETAIN `ACT_PARALLEL` at TURBO and `SWIGLU_VTCM_LUT` at MAX/TURBO as engineering candidates. Production promotion: BLOCKED / CHANGES REQUIRED.** No production code modified.

## 1. Scope, evidence and frozen baselines

Input `r12-review-bundle-20261220.tar.gz`, SHA-256 `360e296bda96fcb8781a83822ff487e0995539dc1e1e0419ea5a852e9acecc79`. Read actual archive including `docs/fixed/review/R12_EXECUTION_HANDOFF_20261220.md` (handoff), agent Knowledge Delta proposal, sources, disassembly, build identities, raw TSV, diagnostic JSON, test scripts/logs. `artifacts/manifest.sha256` is the project artifact manifest, not a manifest of every bundle file. Do not treat absent referenced artifacts as verified. All paths below are relative to extracted bundle unless noted. `P = build/r12-phase2-20261220`, `P1 = build/r12-phase1-20261220`. The audit uses the supplied source snapshot, not an assumed checkout of its stated commit.

Evidence types per V0.2.0: STATIC (read actual code), DERIVED (calculation), MODEL (assumed/mathematical model), RAW (archive records), REPLAY (reviewer executed), REPORTED (summary or claim only). Status separate from experiment decision. PASS is scoped, not full release.

| Configuration | T512 P50 ms | Decision |
|---|---:|---|
| R9 historical MAX/MASK COPY4 | 80.870521 | rollback |
| R10 historical MAX/MASK DMA_SYNC | 71.461224 | rollback |
| R11 frozen MAX/MASK DMA_SYNC ACTPAR | 68.974505 | historical, immutable |
| R11 frozen TURBO/MASK DMA_SYNC | 79.822187 | historical, immutable |
| R12 TURBO/MASK DMA_SYNC ACTPAR | 77.007630 | RETAIN (Exp1 B); Exp2a A separately 76.138776 |
| R12 TURBO/MASK DMA_SYNC ACTPAR SWIGLU_VTCM_LUT | 69.775677 | RETAIN engineering |
| R12 MAX/MASK DMA_SYNC ACTPAR SWIGLU_VTCM_LUT | 62.107474 | RETAIN engineering |

Single block, not complete LLM generation. Historical R2-to-R12 ratio ~26.50x, including working-point changes. Do not change earlier baseline values or infer a per-kernel contribution from historical deltas. Both current builds use explicit experimental macros. No fixed-clock or energy claim.

## 2. Independent performance audit (RAW + DERIVED)

`r12_review_recompute.py <extracted-root>` emits `r12_review_recompute.txt`. Independent parser validates 33 `steps.tsv`, 15,660/15,660 rows: transport/status 0, magic 1463239217, backend 2, workers 4, length=L+T, positive elapsed, ok=1. Wall time `(end_ns-start_ns)/1e6`; discard rep0 per run, pool per arm; P95/P99 nearest-rank, pair within same rep before calculating median. No silent dropping outliers. Flags differ only by ACT_PARALLEL (Exp1) or SWIGLU_VTCM_LUT (Exp2a/2b). Source/flags checked; executed ELF/input artifacts omitted, so full device attestation unavailable.

| Experiment | T512 A min / p50 / p95 / max ms | T512 B min / p50 / p95 / max ms | delta p50 | B<A comparisons |
|---|---|---|---:|---:|
| TURBO DMA_SYNC vs ACTPAR | 76.909 / 79.356 / 80.932 / 81.768 | 75.011 / 77.008 / 78.469 / 78.817 | -2.3486725 (-2.96%) | 380/400 |
| TURBO ACTPAR vs VTCM LUT | 74.877 / 76.139 / 78.861 / 79.382 | 66.523 / 69.776 / 71.294 / 71.668 | -6.363099 (-8.36%) | 400/400 |
| MAX ACTPAR vs VTCM LUT | 66.953 / 69.132 / 69.658 / 69.662 | 60.748 / 62.107 / 62.802 / 63.180 | -7.0241925 (-10.16%) | 400/400 |

20 samples/arm per experiment (2x ABBA). P99 is max at n=20; pairwise wins are descriptive, not p-values or independent observations. MAX candidate all 20 effective samples <65 ms; TURBO p50 <70 but p95 >70. Do not promise p99 SLA.

| Experiment | T1 A/B p50 | T1 A/B p95 | paired A/B p50 | paired A/B p95 | B<A T1 |
|---|---:|---:|---:|---:|---:|
| TURBO ACTPAR | 6.929 / 7.148 | 7.285 / 7.854 | 86.454 / 84.252 | 87.970 / 85.820 | 76/400 |
| TURBO VTCM | 7.071 / 7.199 | 8.458 / 7.878 | 83.175 / 77.030 | 86.272 / 79.068 | 170/400 |
| MAX VTCM | 6.422 / 6.372 | 6.685 / 6.867 | 75.469 / 68.623 | 76.269 / 69.403 | 181/400 |

ACTPAR is Prefill optimization; paired T1 increases by 0.219766 ms in TURBO experiment (3.17%). Candidate still improves pair. Do not claim T1 causality. R11 68.974505 vs R12 MAX control 69.1316665 differs ~0.157 ms across runs; no isolated hardening experiment, so only no obvious regression, not demonstrated equivalence. MAX/TURBO final candidates are not a direct same-config corner ABBA; do not rank energy efficiency from latency.

## 3. R11 closure matrix

| Prior finding | Review status | Evidence / remaining gap |
|---|---|---|
| R11-P1-01 owner lost when FAILED_UNDRAINED | original defect CLOSED at STATIC + REPLAY scope; hardware proof PARTIAL | `fixed_prefill_hmx.c:1002–1069`, `fixed_prefill.c:175–207`, `service_fixed.c:208–241`; actual function body clean passes, mutation caught. Preserve owner, lock, vote and children if poll non-IDLE. New cleanup failure issue R12-P1-01. |
| R11-P1-02 noncommit vs engine health | CLOSED for tested Host RPC contract + guarded candidate data path; production integration PARTIAL | `fixed_call.h:149–161,314–330`; `fixed_block.c:743,925–943`; `fixed_prefill.c:1231,1372,1422,1459,1525–1526`. Host integration replay normal PASS and skipped allowlist mutation FAIL. |
| R11-P1-03 actual ACTPAR test | PARTIAL | v73 extraction simulator test is REPORTED 18/18, missing logs/ELF; not full actual dispatcher or target semaphore/memory visibility test. See R12-P1-03. |
| R11-P2-02 prepack token clear | STATIC fixed | `project()` clears `fixed_prefill_hmx_projection_end` on background begin failure; keep fault injection for retry/residency. |
| R11-P2-01 TURBO ACTPAR | RAW + DERIVED RETAIN | Exp1; final TURBO candidate additionally has VTCM LUT. |
| R11-P2-03 SwiGLU | RETAIN | Exp2a/2b; correctness evidence scoped to reported outputs, need independent gather tests. |
| R11-P1-04 production | BLOCKED | Formal CLI error, target resource proof, stack, actual external client, QNN node dump, long-duration power/thermal. |

Host replay: ran archived `P1/test_r11_p1_01_02.py` clean PASS, mutation exit166. Standalone `build/r11-phase1-20261220/r10_host_contract_probe.py` failed to compile here (generated `qcs_decoder_block.h`/SDK absent); re-used actual R12 integration test with minimal RPC declarations in `r12_host_review_probe.py`, clean `FIXED_READ_KV_TRANSACTION PASS`, skip allowlist mutation exit197. Do not confuse mocked SDK calls with silicon. The extra reviewer replay catches the same owner mutation with exit164 due to line offsets. Target compiler/simulator not available in supplied bundle, not rerun. No forced physical DMA hang is requested.

## 4. P1 findings — acceptance blockers

### R12-P1-01 — HMX power-off failure is silently discarded during otherwise quiescent teardown

**FAIL (STATIC + REPLAY), specific software defect; not a confirmed physical leak.** Prior owner fix is correct for non-IDLE DM0, but destructor still loses an independently failing resource state.

Evidence: `src/fixed/dsp/fixed_prefill_hmx.c:940–945` `power(context,on)` returns `HAP_power_set(context,&request)`. In `:1025–1069`, after prepare_destroy succeeds, context is released; `:1039–1042` calls `power(h,0); h->powered=0;` without checking return. Then frees `h` and returns 0. `fixed_prefill.c:203–207` calls void `fixed_prefill_hmx_unlock` before destructor; `:1172–1178` clears locked state unconditionally. The exact return signatures/semantics of compute-resource unlock/release must be verified from actual SDK; do not invent them. The explicitly int-returning HMX power() failure is demonstrated regardless.

Independent probe: `python3 r12_host_review_probe.py <extracted-root>` extracts actual destructor from source, uses supplied mock harness and changes ONLY `power` mock return to -7 with DM0 IDLE. Result `power_off_mock_rc=-7 destroy_rc=0 owner_free=1 res_release=1 power_offs=1`. The probe exits 0 to indicate defect reproduced, NOT product correctness. This shows software loses retry identity and reports successful cleanup despite failed HMX power request. Actual HAP vote release semantics unknown; do not claim physical power leak, UAF, or require arbitrary reset.

Required fix: define per-resource teardown state for HMX lock, compute resource, HMX power client, descriptor, packed weights, owner. Verify SDK ordering and which operations can fail, distinguish completed/unknown/retryable. Only report success when mandatory cleanup is confirmed. Do not clear powered or free the context identity on non-success unless documented as terminal and safe. Preserve `RELEASE_PENDING` or controlled quarantine across Prefill/Block/Session. Remove duplicated unlock where safe and propagate return status; allow already-released children to stay NULL so retry never double releases. `service_fixed.c:208–221` uses `closing=1` before preflight and vote_end; preserve its blocking behavior. Test each step failing alone and combinations, subsequent successful retry, no premature pointer free, no compute after failed release, mutation that ignores power result. SDK may dictate alternate ordering; no assumption that `HAP_power_destroy` is required for HMX client without evidence.

Also still open: `fixed_prefill_hmx_prepare_destroy():1006–1011` uses `dmwait` on INFLIGHT; there is no explicit time bound. FAILED_UNDRAINED uses one dmpoll per attempt (not a spin). A claim of bounded teardown is unsupported for INFLIGHT without SDK proof. Verify DM0 idle proves no device access even on failed descriptor, owner/thread/channel exclusivity, cache/fence semantics and close/recovery time bound. Do not issue unsafe fault injection on physical hardware; use mocks and supported fault/simulator facilities. Do not change DMA_SYNC fast path or resurrect DMA_ASYNC absent evidence.

### R12-P1-02 — Formal acceptance did not execute; correct CLI and evidence chain

**BLOCKED / invocation FAIL (RAW)**. `P/formal-summarize-r12-max-cand.log` records command `summarize.py --results ... --evidence ... --output ...`, exit=2, `error: unrecognized arguments`. `tools/common/summarize.py:497–507` requires positional `raw reference output` (optional `--workers`). `P/parse_diag_and_formal.py:70–85` launches incorrect interface. Therefore no actual formal `build` verdict or numerical verdict produced by that invocation. Handoff's “build FAIL by design” is a valid STATIC expectation, NOT RAW verdict for R12. Source `summarize.py:103–132` requires only route's default macros and committed source/device hash matches; current experimental candidates would fail that unchanged build gate. Do not mark numerical sub-gates PASS based on CLI failure or previous build. Prior successful R11 sub-gates do not transfer to R12.

Agent: execute correct positional interface with actual raw/reference/output directory layouts and frozen formal contract. Archive stdout/stderr, exit status, `verdict.tsv`, references, contract and tool hashes, device input/executable hashes, actual CPU/QNN outputs and candidate identities. Separately record CLI error vs gate outcome. Candidate flags expected to block production until maintainer approval; never weaken default gate or thresholds to manufacture PASS. If artifact missing, BLOCKED, not substitute summary. Build and run final candidate with real SDK; QNN 17-node intermediate dump UNVERIFIED. Scope single-block; no model quality claim.

### R12-P1-03 — Target data-movement verification incomplete: Gather and ACTPAR

**PARTIAL, no new numerical mismatch confirmed.** Target disassembly confirms real gather implementation, performance and output summary justify engineering RETAIN. New data path should have independent per-op correctness gate before production.

Actual gather: `fixed_prefill_hmx.c:137–146` reserves 65536 U16 entries plus four 128-B scratch slots; `fixed_prefill.c:317–324` generates full scalar SiLU table in heap then copies to reserved VTCM after lock; `:1433–1446` passes VTCM table and scratch to row pool. `fixed_prefill_kernels.c:1150–1169` unpacks gate U16 into word offsets (`2*g`), issues `Q6_vgather_ARMWw` with byte range 131071, reads scratch and `Q6_Vh_vdeal_Vh`; `:1263–1271` materializes gathered lanes for guarded exact fallback. `P/r12-max-dma-sync-actpar-swiglu-vtcm/disassembly.txt:12329–12337` shows `vtmp.h = vgather(r16,m0,v3:2.w).h`, `vmem(r21+#0x0) = vtmp.new`, `vdeal` and scratch load (addresses ea84/ea88/ea90/ea94). This is not scalar gather masquerading as vectorization. Compiler-issued packet and V73 gather semantics still need direct target proof; no assumption about fence based solely on compiler memory clobber.

No standalone gather boundary/parallel differential logs or raw candidate tensors in archive; reported 288/288 per ABBA and 144/144 decode not independently byte-compared. Need full 65536-index target lookup parity using a lane-identifying table, shuffled repeated indices, 0/1/32767/32768/65534/65535, sentinel bytes per scratch region, non-multiple-of-64 counts, multiplier disabled, alignment/fallback, negative/positive centered products, saturating outputs and guard reject lanes. Compare to independent scalar table and `fixed_prefill_swiglu_codes` not only current optimized implementation. Mutations: drop vdeal, wrong high half/offset, stale scratch, alias scratch, corrupted fallback materialization. Prove gather completion and table visibility for all worker threads on real VTCM; test two sessions serial and supported concurrent arbitration, lock loss/reacquire or recovery as applicable. Do not assume 8 MiB is actual available VTCM.

ACTPAR: `P1/test_actpar_v73.py:42–78,88–120,129–169` extracts real `store_rows`, `load_activation_rows`, `load_activation` and serially loops `w=0..3` in a *test mirror* over heap buffers; tests 2 widths x9 row cases. Does not invoke actual `fixed_prefill_hmx_pack_activation_parallel`, `fixed_pool_prefill_rows` or true concurrent QuRT/HMX path. Compares whole serial and partitioned buffers (helps detect different writes), but identical bad writes in both would not prove sentinel unchanged or correct absolute lane mapping. Its 18/18 and two mutation outcomes REPORTED, raw simulator stdout and ELF omitted; no SDK rerun here. Retain this meaningful ISA replay, add independent expected byte layout and explicit untouched sentinel assertions, GROUP8 only if supported/tested, exact target actual dispatch/visibility and missing-worker mutation on production seam. Do not confuse fake-noop, serial ISA simulator and real parallel hardware tests. No need to undo ACTPAR performance result.

### R12-P1-04 — Runtime stack, production client and long-duration hardware acceptance

**BLOCKED.** Six variants static subtotal passes, strict 12/12 exit2 (section 8). Full runtime external stack budgets and high-water not demonstrated. Diagnostic configuration close to engineering budget. Keep 8192 main /4096 worker engineering thresholds; actual QuRT allocated stack may differ. `fixed_project.c:23` allocates STACK=8192, but engineering 4096 remains independent. `runtime.tsv` shows FastRPC attr_stack_size=16384, query hmx_rc=-3, stack_base/size query -1; not high-water. Do not loosen engineering policy.

Production client must actually integrate typed `ENGINE_FAULT/UNKNOWN/RELEASE_PENDING/CLOSE_UNKNOWN`, rather than calling legacy boolean wrapper and losing outcomes. Preserve owner thread/session contract, reconcile ambiguous commits, handle retries only where proven safe, block post-fault data-plane access. External application not in bundle. TSan with HMX/HAP doubles is not hardware proof. Close real SDK resource proof and long-duration workload; see sections 5/8. QNN actual intermediate dump not included. Single decoder block output equality does not establish full model quality.

## 5. Sustained load audit: real high-duty workload, not full thermal steady-state

Four `P/sustained-*.tsv` hash matches corresponding `r12-sustained-summary.json`. Independently computed wall from timestamps; all ok, `wall_ms` within rounding. Active RPC=sum durations; span=last end-first start, including cycle0 for duty; stats exclude cycle0. 23,244 total rows (1724+1552+10240+9728). Note actual total is **23,244**; includes repeated T512/T1 calls and single-token decode, not independent trials. Duty is RPC wall occupancy, NOT NPU/HMX utilization. Short/long decode ABBA separate section.

| Corner | mode | total rows | active RPC s | span s | duty % | effective samples | p50 / p95 / p99 / max ms | half p50 drift |
|---|---|---:|---:|---:|---:|---:|---|---:|
| MAX | prefill+next | 1724 | 58.696547 | 60.023330 | 97.7896 | 861 T512 | 60.773 /64.710 /65.096 /66.403 | -0.211 |
| TURBO | prefill+next | 1552 | 58.853148 | 60.061092 | 97.9888 | 775 T512 | 67.611 /73.075 /74.291 /75.909 | +0.027 |
| MAX | decode | 10240 | 62.603169 | 62.836397 | 99.6288 | 9728 T1 | 6.101 /6.949 /8.289 /15.288 | +0.107 |
| TURBO | decode | 9728 | 62.181191 | 62.380286 | 99.6808 | 9216 T1 | 6.316 /7.687 /8.956 /17.804 | +0.177 |

High duty and short-duration stability PASS at measured conditions. Handoff first/last exact flags REPORTED only; raw outputs and runner source/ELF omitted. Do not claim every intermediate output compared; runner summary only first/last (script docstring says every cycle, not proved). No independent proof of entire continuous-run thermal behavior.

### R12-P2-01 — telemetry cadence and sysMon provenance

**FAIL for claimed complete 1 Hz coverage; no evidence of actual thermal failure.** `P/telemetry-*.json` wall_ts audit:

| Corner/mode | during samples | median interval | max interval | sampled NSP peak |
|---|---:|---:|---:|---:|
| MAX prefill |18|3.402 s|3.709 s|47.9 C|
| TURBO prefill |18|3.409 s|3.517 s|45.9 C|
| MAX decode |5|5.312 s|48.889 s|43.6 C|
| TURBO decode |19|3.416 s|3.602 s|42.8 C|

`P/run_r12_sustained.py:120–138` sampling is sequential `adb` read + `wait(1.0)`, exceptions swallowed, so 1-second requested sleep is not 1 Hz acquisition. MAX decode large gap prevents continuous thermal characterization. Battery state changes Charging->Not charging during both prefill runs; no isolated rail power or energy/inference comparison. Temperature peaks are observed sampled peaks, not absolute maxima.

`capture_sysmon():140+`, call near :236, launches separate 12-second profiler with 8-second `sustained-prefill` workload; not simultaneous raw counters for entire 60+60s test. Raw sysMon BIN/CSV not bundled, only JSON summaries/hashes: MAX Q6 mean1418.4/max1478.4 MHz, BIMC3993.9/max4237.3 MHz; TURBO Q6 1346.8/max1478.4, BIMC3002.6/max4237.3; minima Q6 460.8, BIMC 547.35; thermal throttle field reported 0. No full clock lock, no HMX busy or no-throttle proof over all load. Do not infer physical DDR utilization from AXI summary or energy from battery current. `runner_stdout` elapsed matches span approximately, not proof of fixed hardware duty.

Agent: collect on-device monotonic telemetry with actual timestamps and sample errors; enforce max allowed gap and report missingness; choose cadence overhead independently. Same time base align counter and RPC samples (or label separate capture). Do matched corner/variant order with stable charging/cooling and 10–30 min load, record thermal slope and frequency/time drift, P50/P95/P99 by time buckets and sequence, power/energy if instrument available; do not disable safety controls. Short high duty PASS; formal sustained thermal/power UNVERIFIED.

## 6. Decode: do not confuse token metrics with sequence metrics

Independent MAX candidate ABBA (one ABBA per mode, 10 sequences/arm after rep0; use whole sequences as analysis unit). `P/max-actpar-vs-swiglu-vtcm-{short,long}-*/.../steps.tsv`. No full model sampling, recorded input KV append. 

| workload | token n/arm | A/B token p50 | A/B p95 | A/B p99 | A/B sequence-sum p50 | A/B sequence span p50 |
|---|---:|---:|---:|---:|---:|---:|
| short L0..511 |5120|6.159479/6.154661|6.990468/7.042969|8.144583/8.423489|3169.789/3179.325|3206.375/3211.408|
| long L3968..4095 |1280|17.863958/17.207396|20.044531/19.287656|20.393959/19.939427|2337.674/2210.312|2351.192/2219.007|

Short per-token p50 near equal but sequence sum +0.301%, p99 +3.42%; long sequence sum -5.45%. Not evidence of directly accelerated T1: candidate VTCM LUT is in prefill path; possible layout/cache/temperature effects, cause unverified. No formal equivalence margin or paired workload randomized inference; do not say no regression proven. Preserve separate measurements and report trade-offs. Same-candidate TURBO short sustained only, no TURBO full short/long comparison against same-corner control yet. R13 test both corners/long decode as product requires.

## 7. Kernel and resource findings / optimization roadmap

### R12-P2-02 — VTCM scratch ownership encoded in incidental row partition

STATIC / MODEL, **not a current T512 defect**. `fixed_project.c:151–171` computes `count=rows/PARTS`, `extra=rows%PARTS`, first/length; `fixed_prefill_kernels.c:1350–1359` derives scratch index `((first/rows)&3u)` with `rows` being local part length. For current fixed FFN_ROWS=256 and PARTS=4, first=0,64,128,192 / length=64 -> 0,1,2,3; groups1/2/4/8 are divisible by4. But public dispatcher accepts arbitrary `rows<=512` (`fixed_project.c:454–466`); e.g. 5 total rows partitions (0,2),(2,1),(3,1),(4,1), gives 0,2,3,0; simultaneous workers may overwrite same gather scratch. Also no explicit scratch alignment check in `swiglu_hvx_impl:1110–1117` (checks gate/up/table/product). Current allocated scratch aligned by plan, no reported collision. Prefer pass explicit worker index/slot, or enforce equal partition on VTCM path, make compile-time four-worker assumption and scratch count explicit, verify alignment, lengths, alias, nonoverlap before dispatch. Test variable rows and no-op/fallback; don't generalize fixed schedule to arbitrary shape. Add P1 target checks from section 4. `build.sh:271–274` requires OPT/HVX/INTEGER/PARALLEL and excludes LUT8; mirror dependency checks in C for direct build and stats/mutation incompatible variants; test both macros, no silent scalar fallback during performance claim.

### R12-P2-03 — VTCM plan, duplicated table, and cold-path profiling

STATIC + DERIVED. VTCM payload 65536*2 +4*128 = 131584 B (128.5 KiB). In current GROUP4 plan: HI_AT=311296, CONFIG_AT=794624, grouped_stride=622592. Given config C, exact requested plan bytes (no optional QKVO/ASYNC) = align_up(794624+C,2048) +3*622592+131584. For illustrative C=4096 -> 2,798,080 bytes (~2.6685 MiB). Actual hexkl config size/acquired available VTCM not provided; report symbolic and request on-target actual address/size/capacity and multi-session admission. 8MiB is not independently measured. Keep LUT/scratch disjoint with all live HMX/DMA buffers, test allocation rejection and failure atomicity. Heap `p->silu` (128KiB) still allocated and copied at create (`fixed_prefill.c:253,317–324,230`); retain independent scalar oracle, consider freeing duplicate only with dump/fallback/lifetime proof or build table directly into VTCM with test/reference separately. This saves residency/setup, not established inference benefit.

Raw diagnostic `P/diag-actpar-swiglu-vtcm-run/prefill/raw/` Host P50 64.323281 ms, instrumented not 62.107. Top-level/attention substage independent P50 ms: PROJECT 10.974792; PREP 10.880781; QK_WORK 7.145677; SOFTMAX_WORK 6.395625; MIDDLE 6.017448; BIAS_ROPE 5.946406; SWIGLU 5.266146; AV_WORK 3.814635; COMMIT 2.703385; KV_CONVERT 0.864427. PROJECT producer alias QKV_BIAS_WORK 10.273750 and join tail ROPE_WORK .660052; do not interpret as QKV bias/RoPE respectively or sum nested fields as total. AV children pack .836302, HMX .072917, readback .112083, requant 2.472187; API time not busy.

SwiGLU `fixed_prefill_kernels.c:1143–1146,1179–1185,1256–1276` samples at `(begin&4095)==0`, every 64th 64-code block. 2,490,368 codes /64 =38912 blocks; 608 sampled per full T512, 98 rejected sampled blocks (16.12% of sampled, NOT overall lane/block fallback). Per-rep maxima across four workers from raw `swiglu.tsv` median ~0.005990 lookup /0.064063 math /0.025052 fallback ms (sampled maxima, per worker may differ). Handoff first rep values .0059/.0641/.0253 are examples; ratios of maxima not actual full-stage time share. Historical 11.828 ->5.266 ms is cross-build diagnostics, not matched isolated stage experiment; exact end-to-end ABBA strongest. Do not extrapolate timing from sparse sampled max or infer entire cost share. Improve counters total blocks, bad blocks, invalid lanes, scalar lanes/true double fallback, per-worker time, gather count, exclusive timers with calibration. Measure instrumented separate from no-profile, include lane distribution. Consider mask cold fallback or split/spill optimization only with actual cost evidence, don't reopen LUT8 without new hypothesis.

RMS raw rows stage0/1 512 each, 23,777 /18,635 rejected lanes, all rows exact root, whole_rows=0. Exact root and fallback maxima over worker independent; no guarantee additive critical path. Preserve `RMS_HVX_SUM`, Lazy Exact Root and proven domain; EXACT_ROOT_ONCE rejected R9. Focus on reducing guarded repair overhead, not approximate root or changing summation order; verify precise FP64 or other arithmetic supported before claiming vector double. No basis to assume target HVX has native FP64 arithmetic. Keep independent scalar oracle and all reduction/sqrt/round contracts.

### R12-P2-04 — Next optimization: Softmax lookup dataflow, not blindly clone SwiGLU

Source `fixed_prefill_softmax.c:11–26,37–40,177–220`: exp table is *variable-length*, first zero sentinel (or optional full table direct lookup). Fused HVX path is explicitly `entries <= UINT16_MAX` and aligned visible >=64, vector delta clamped to entries-1, then scalar 4-lane table reads/stores and sum. Padding/visibility, saturation and panel sum are critical (R6 bug already fixed at :49–57). This is an evidence-based next experiment. Instrument actual exp_entries, lookup/normalization/panel pack time, histogram/shape. Compare actual valid LUT bytes vs padded gather table; use 128B alignment, explicit boundary, zero sentinel, and exact U16 sum bound (512*32768=16,777,216). Preserve original integer `probability_code`, saturated output sum, masked lanes zero and one-hot 65535. Gather scratch per worker cannot reuse concurrent activation/weight buffers unless proven exclusive; compute plan using actual acquired size and liveness. Do NOT turn on `SOFTMAX_DIRECT_LOOKUP` full table without revisiting fused path eligibility: `entries == 65536` would currently skip fused path. Validate visible 1/63/64/65/511/512, extreme delta, truncated/full LUT, all-equal, single peak, panel bytes and sum, exact AV downstream. First try lookup-only A/B, then optional vector sum, then full fusion. No projected gains asserted. QK score LUT and RoPE LUT possible later, profile before copying any additional table. P2 priorities: Softmax ~6.4ms, RMS ~10.9ms, QK ~7.15ms, projection ~11ms (keep DMA_SYNC and ACTPAR, no further speculative DMA async), AV requant ~2.47ms. 60ms p50 next exploratory target; already 60.773 on 60s burst, not <60 controlled baseline. Preserve all rejected cases in ledger.

### R12-P2-05 — reproducible workload/identity evidence and corner comparison

See sections 2,5,6,8. Freeze both candidates separately. Add same-config MAX vs TURBO ABBA with actual frequencies, ambient and energy if available; pair workload sequence and prefill. No cross-corner energy claim. Preserve raw input/reference/outputs (or independently verifiable digest chain), all arm executable identities and measurement scripts. Archive runner source/ELF and telemetry sample error log. Explicit numerical PASS, execution PASS and production default gate separate. Keep full HAP/QuRT SDK contracts and artifact versions, not only manifest path names.

## 8. Stack, build identity and tests

Six build identities: 30 matching visible records each =180/180, 42 missing (7 each), 0 mismatches; six identity file digests match `P/builds-manifest.json`. Missing actual ELF/host binaries, generated RPC sources, SDK/HEXKL and dynamic runner; no device push identity attestation. `source_commit` recorded, cannot verify git commit from reduced bundle. No assumption entire manifest valid.

Strict stack audit command per build: `python3 tools/common/stack_audit.py <disassembly.txt> qcs_decoder_block_skel_handle_invoke 8192 --require-external-budgets` and worker entry `fixed_worker_main 4096`. All 12 independent runs return2, linked image subtotals PASS only:

| variant | main B | worker B |
|---|---:|---:|
| TURBO DMA_SYNC |5960|3240|
| TURBO ACTPAR |5832|3240|
| TURBO VTCM LUT |5840|3320|
| MAX ACTPAR |5832|3240|
| MAX VTCM LUT |5840|3320|
| diagnostic VTCM |7408|3576|

Diagnostic margins 784B main, 520B worker; VTCM worker path `swiglu_hvx_impl` frame 2960 B + fallback to `floor` external. Not just vsnprintf/floor: audit lists every reachable external (e.g. HAP power, QuRT, soft FP). External stack unknown, no budget invention. Audit teardown and failure paths too, and obtain high-water, target external bounds. Stack regression from ACTPAR worker3240 to VTCM3320 accepted only within static budget, runtime not proved. Do not use compiler spill fixes without exact code and benchmark.

TSan `build/fixed-tsan.gGcuR0/evidence.sha256` 19/19 log/manifests match; source-before == source-after, 32 matching visible source hashes, 254 missing, 0 mismatches; exit-status=0, health mutex/race, pipeline 128/256/512 and lifecycle five variants logs pass as appropriate. RAW HOST only, not rerun. `P1/gate-python-unit-tests.log` 100 tests OK; `gate-fixed-qk-pipeline.log`, repository log, `dynamic-isolation-r12.json` 114/114 funcs and9/9 sections are archive results, not independently regenerated. Missing underlying dynamic ELF/disassembly and test sources. Do not label them as this review replay. Lifecycle logs 4 variants archived; no actual SDK simulator/target rerun. Formal `summarize` exit2 usage error as above.

## 9. Execution Backlog / definition of done

| ID | Priority | Action | Acceptance |
|---|---|---|---|
| R12-P1-01 | P1 | HMX power failure + DM0 teardown proof | Host replay and new power-failure mutation, retry exactly once, confirmed owner state, SDK documented completion and safe bounded recovery; no destructive hardware hang |
| R12-P1-02 | P1 | fix formal invocation/identity | correct CLI, real verdict and raw reference/dump, default flags untouched until approved, no invented PASS |
| R12-P1-03 | P1 | gather + ACTPAR differential | real target independent LUT/layout expected data, edge cases and mutation, thread/VTCM completion proof, real device outputs |
| R12-P1-04 | P1 | production integration and runtime stack | external clients, unknown completion/release, stack external proof + high-water, complete precision and sustained thermal/power gates |
| R12-P2-01 | P2 | telemetry actual cadence | time-aligned timestamps, gaps/error counts, long sustained matched corners, raw sysMon and power conditions |
| R12-P2-02 | P2 | explicit gather worker slot & macro guards | actual 4-worker fixed case + uneven partition tests; no alias/alignment error, static compile rejection of invalid macro combos |
| R12-P2-03 | P2 | resource budget and diagnostic decomposition | actual VTCM acquire/plan, counters for all blocks vs sampled, fallback + stack, no disabled path mislabel |
| R12-P2-04 | P2 | Softmax exact VTCM lookup, RMS/attention | one-factor ABBA; preserve fused eligibility/sentinel/saturated panel metadata; keep oracle and rejected list |
| R12-P2-05 | P2 | complete workload and evidence | same-corner/current variants continuous sequences, matched corner sweep, artifact hashes and time provenance |

P1 cannot close by relabeling. No production default path changes without maintainer authorization. First establish safe R12 candidate after fixes (re-run both MAX/TURBO no-profile double ABBA; exact CPU intermediate/final outputs plus true QNN dump when available). Retain R11 rollback. Only then independent performance experiments: Softmax LUT first; RMS fallback and QK dataflow as parallel research tasks, AV epilogue if measured bottleneck. No reintroduction of DMA_ASYNC, EXACT_ROOT_ONCE, LUT8, GROUP8, CHUNK512, COPY8, single-thread fusion absent new evidence/hypothesis. No unsupported absolute performance target.

## 10. Agent Handoff / Knowledge Delta

Use `$sm8550-npu-development` V0.2.0; route runtime+verification for cleanup, HVX+VTCM+quantization for gather, performance+power for thermal. Read AGENTS.md, knowledge index, negative cases, this review and `R12_KNOWLEDGE_DELTA.md`. Each finding: id, status, evidence type, source hash/lines, actual command, stdout/stderr/exit, variant macros, oracle and precision, raw benchmark, limitations, rollback; mark BLOCKED/UNVERIFIED as appropriate. Include new Knowledge Delta proposal with validated patterns, failed patterns, evidence limits. No automatic changes to formal skill library. The bundled agent proposal is useful but should be amended by independent reviewer delta before approval.

## 11. Reviewer actions and limitations

Executed: safe archive extraction/read; SHA-256; independent TSV/identity/diagnostic/sustained analysis; 12 strict Stack Audit; archived Host destructor+mutation; extra power-off failure mock; actual host RPC integration+mutation with minimal declarations; TSan log hash verification. No production source edits. SDK/target build, simulator, silicon tests, real output byte comparison, physical DMA faults, power measurements, new TSan runs NOT RUN. Reported 3x288/288 and144/144 exact counts not independently revalidated; formal CLI FAIL (NOT RUN for numerical gates). `r12_review_recompute.py/.txt` and `r12_host_review_probe.py/.txt` supplied. Supplemental Host replay failure on archived R10 probe due to absent generated header was resolved only for integration test via mock declarations, not a real SDK build. Review conclusions limited to supplied fixed route and measured workloads.
