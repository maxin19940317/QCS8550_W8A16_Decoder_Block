# SM8550 W8A16 Decoder — R11 Code Review

- Review date: 2026-12-20; Skill Library v0.2.0; read-only production source review.
- Input: `r11-review-bundle-20261220.tar.gz`, SHA-256 `f114bc09bb423903dad2954a4e79c1f6459937d66f474332d6dc7f48298445ad`.
- Route `qnn_aligned_fixed_a16_v1`; source_commit field `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee` with working-tree changes (not a clean-release attestation). QCS8550/kalama, transport 1, SDK 6.6.0.0, Tools 19.0.07, v73, HVX128, four execution participants (caller + three helpers), GROUP4, CHUNK256. No new device run performed in this review.
- Decision: RETAIN MAX/MASK/DMA_SYNC/ACT_PARALLEL as engineering performance candidate; RETAIN TURBO/MASK/DMA_SYNC as separate working point. CHANGES REQUIRED for DMA teardown, production acceptance BLOCKED. Preserve COPY4 recovery baseline and REJECT current DMA_ASYNC and EXACT_ROOT_ONCE.
- Evidence vocabulary: STATIC (inspected source/disassembly), RAW (recomputed supplied original records), REPLAY-HOST (executed actual source with mocks), MODEL/DERIVED (address or arithmetic model), REPORTED (supplied summary, no underlying raw tensor/log replay), UNVERIFIED/BLOCKED/NOT RUN. A normal-path candidate can be retained for engineering experiments without being promoted to production.

## 1. Evidence and build identity

All five identities were checked directly against the extracted bundle: 155/155 accessible files matched, 0 mismatches; 30 entries missing (six per build: HEXKL header/library, host executable, skel ELF and generated skel/stub C). All supplied disassembly and symbol file hashes matched. The manifest lists `artifacts/source/r10-execution-20261220.tar.gz` with SHA-256 `8ff00a5a105837e42e827281e28d80527bbf8d32b84996a54ccd3b4ab3f9e2e3`; that nested artifact is not present in this review bundle and cannot be rehashed. Do not confuse the nested hash with the outer archive hash above. Input/reference tensors, per-arm binaries/identity and raw clock/temperature data are absent. Same snapshot and flag set difference are verified for supplied build identities, not independently for every device run's executable. Source_commit field is not a substitute for tree identity. Keep each run bound to executable/model/input/flags/device hashes in future.

| Identity | Accessible match | Missing | Main static | Worker static |
|---|---:|---:|---:|---:|
| max-dma-sync | 31 | 6 | 5960 | 3240 |
| turbo-copy4 | 31 | 6 | 5960 | 3240 |
| turbo-dma-sync | 31 | 6 | 5960 | 3240 |
| max-dma-sync-actpar | 31 | 6 | 5832 | 3240 |
| max-dma-sync-actpar-profile | 31 | 6 | 6320 | 3240 |

Flag set comparison: MAX candidate adds only `DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL`; TURBO candidate adds only `DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC`. Profile identity is separate. MAX vs TURBO is not a direct matched comparison of final candidate configurations (ACT_PARALLEL absent on TURBO). No claim of clock lock or energy advantage.

## 2. Performance — RAW recomputation

Script `r11_review_recompute.py EXTRACTED_ROOT` checks phase, `ok`, transport/business status, magic, backend, worker count, L+T length and positive interval, expected per-rep shape/order. 19 steps.tsv, 4044 rows. Each paired ABBA arm has 20 T512 and 20 T1 effective samples, rep0 excluded; median uses even middle average; nearest-rank p95/p99. Pair by rep before computing distribution, not sum of marginal medians. Wins are descriptive pairwise comparisons, not p-values. Time is host timestamp difference in ms. No assumption of independent tokens.

| Experiment / metric | Control min / p50 / p95 / max (ms) | Candidate min / p50 / p95 / max (ms) | Candidate wins / 400 | P50 delta |
|---|---|---|---:|---:|
| MAX ACTPAR T512 | 68.123177 / 71.567839 / 72.891875 / 72.985468 | 65.953177 / 68.974505 / 70.328333 / 71.166041 | 379 | -3.623602% |
| MAX ACTPAR T1 | 5.757708 / 6.646693 / 6.917031 / 6.929739 | 6.159792 / 6.410703 / 6.888230 / 6.944063 | 227 | -3.550480% |
| MAX ACTPAR paired | 74.226510 / 78.381328 / 79.664427 / 79.719635 | 72.143281 / 75.529479 / 76.779375 / 77.947916 | 374 | -3.638429% |
| TURBO DMA T512 | 88.044687 / 91.271953 / 92.763542 / 94.346406 | 76.998802 / 79.822187 / 81.831979 / 83.421197 | 400 | -12.544670% |
| TURBO DMA T1 | 6.399166 / 7.107995 / 7.545417 / 7.703177 | 6.666042 / 7.299323 / 7.832709 / 9.457657 | 163 | +2.691730% |
| TURBO DMA paired | 94.905260 / 98.473073 / 100.150208 / 101.430469 | 83.664844 / 87.227994 / 90.424634 / 91.289636 | 400 | -11.419445% |

Raw paths: `build/r10-actpar-20261220/{s1,s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`; `build/r10-phase2-20261220/turbo-{s1,s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`. Profile separate. Historical R2 1645.857 -> R11 68.974505 ms = 23.86x combined speedup (includes power setting). R10 71.461224 -> R11 68.974505 historical cross-run reduction ~3.48%, not the single-factor ABBA reduction 3.624%. P50 <70 achieved, p95 not <70, no SLO implication. Engineering performance RETAIN even with sample overlap because repeated ABBA and paired directions consistent; no causal conclusion from T1 alone. TURBO T1 median and tail worse despite strongly improved T512; do not promote whole generation solely on T512.

### 2.1 Continuous Decode

`build/r10-phase2-20261220/decode-max-dma-sync/{short,long}/raw/steps.tsv`: complete lengths 0..511 / 3968..4095, 6 reps including rep0, five effective sequences each. Timing distribution independently recomputed.

| Scenario | Tokens / sequences | min / p50 / p95 / p99 / max (ms) | Sequence sum p50 (ms) |
|---|---|---|---:|
| short | 2560 / 5 | 4.716145 / 6.135547 / 7.118541 / 8.878021 / 16.581980 | 3189.937668 |
| long | 640 / 5 | 15.925 / 17.362318 / 20.046823 / 20.340729 / 24.938646 | 2242.720523 |

`decode-max-dma-sync-summary/verdict.tsv`: six numeric subgates PASS, short/long repeat PASS (reps=6), `build FAIL` (flags differ from route), `acceptance FAIL`. Short hidden relative_l2=0.00497226, median=0.000470331, max_abs=0.0138912; long hidden 0.00153943, 0.000429486, 0.0044474. All six rows report zero out-of-limit rows. These are aggregate numeric checks and repeat verdicts, not independent byte comparisons; no original tensors. Historical R10 Base short sequence median 3179.259 vs current 3189.938, long 2233.871 vs 2242.721; different runs and n, no strict non-inferiority claim. Accept coverage of DMA_SYNC workload with supplied verdict, not proof of no regression. This decode evidence is for pre-ACTPAR MAX/DMA_SYNC, not final MAX/ACTPAR or TURBO/ACTPAR. Candidate-specific continuous decode and mixed T512+long append remain pending. Replay uses recorded hidden inputs, not whole model autoregressive generation or user-visible tokens/sec.

### 2.2 Profile — independent instrumentation run

`build/r10-actpar-20261220/b-profile/prefill/raw/profile.tsv`, rep1..5 L=0, 19.2MHz as established prior review contract; host wall p50 69.980937 ms. Stage medians are independent and nested; not additive.

| Stage | R10 DMA_SYNC historical (ms) | R11 ACTPAR (ms) |
|---|---:|---:|
| PROJECT | 13.775 | 11.307813 |
| SWIGLU | 11.750 | 11.645156 |
| PREP (RMS) | 10.097 | 10.062344 |
| QK_WORK | 7.165 | 7.166875 |
| SOFTMAX_WORK | 6.460 | 6.429844 |
| MIDDLE | 5.936 | 5.961458 |
| BIAS_ROPE | 5.927 | 5.908646 |
| AV_WORK | 3.796 | 3.799740 |
| COMMIT | 2.785 | 2.743333 |
| KV_CONVERT | 0.865 | 0.863437 |
| ATTENTION (outer residual) | — | 0.417917 |

Projection nested fields: QKV_BIAS_WORK producer wall 10.600677, ROPE_WORK join tail 0.662188, PROJ_ACT_PACK 0.929844 (R10 3.351, ~3.60x), WEIGHT_COPY 1.671406, HMX_MM 4.435156, READBACK 1.581250, MERGE 1.540677 ms. The labels are historical; ROPE_WORK here is not actual RoPE compute. HMX MM/Clear API wall time is not hardware PMU Busy. Input check 1.003125, encode 1.064948, residual1 1.764167, residual2 2.097552. AV pack .821250, HMX .070781, readback .118958, requant 2.473021. R10 vs R11 profile uses separate instruments/runs and should not be treated as exact decomposition of the ABBA delta.

## 3. Prior review closure

| R10 | R11 status | Evidence |
|---|---|---|
| P1-01 unknown status | CLOSED | actual current integration test replay normal PASS, allowlist mutation captured line 197 |
| P1-02 DMA quiescence | PARTIAL / CHANGES REQUIRED | state added, new teardown ownership defect below |
| P1-03 production recovery | PARTIAL | benchmark host uses typed client; production integration and resource failure recovery remain open |
| P1-04 release | BLOCKED | default build gate FAIL, no HTP 17-node dump, strict stack/thermal unavailable |
| DMA_SYNC continuous short/long | RAW timing + supplied verdict PASS for six subgates, overall acceptance FAIL | section 2.1 |
| TURBO DMA_SYNC | RETAIN | independent ABBA |
| ACT_PARALLEL | RETAIN | independent ABBA; target differential reported, fake gap below |
| logical weight bytes | CLOSED DERIVED | 38.9375 MiB, 1176 descriptors, not physical DDR rate |
| current DMA_ASYNC | REJECT remains | do not reopen without new resource scheduling hypothesis |

## 4. P1 findings (release blockers)

### R11-P1-01 — FAILED_UNDRAINED destroys the only resource owner and reports teardown success

Severity P1, STATIC + REPLAY-HOST, concrete error-path ownership loss; actual device fault not reproduced. R10-P1-02 remains open. Evidence `src/fixed/dsp/fixed_prefill_hmx.c:979–1024`, `:1440–1449`, `:1554–1564`; `fixed_prefill_hmx.h:60` void destructor; `fixed_prefill.c:184–218`; `fixed_block.c:439–447`; `service_fixed.c:208–245`.

`dma_wait_weight_tile()` sets FAILED_UNDRAINED for non-IDLE or incomplete descriptor; sync returns error, async drain uses same state helper. Destructor only calls dmwait when INFLIGHT; FAILED_UNDRAINED is not retried. It correctly skips free of dma_desc/packed weights and resource release/power-off when not quiescent, BUT always unlocks HMX if locked, frees row sums and other buffers, then `free(h)`. The only tracking object has been lost; no quarantine registry or retry token is present in this path. Prefill destroys projector first, calls unlock then void HMX destroy, frees own buffers and returns 0. Block then frees and service clears block/loaded/owner; release returns success, subsequent close may free registry session. Outer vote reset precedes block destroy. A successful release reply cannot mean all resources were released in this error case.

Host evidence: `r11_host_review_probe.py` extracts actual real-HMX destructor body (not FAKE), compiles with minimal struct + resource mocks; starts at FAILED_UNDRAINED. Observed `owner_free=1 desc_free=0 weights_free=0 unlocks=1 resource_release=0 power_off=0 wait=0`. This confirms software ownership loss independent of actual hardware dmwait behavior. It is not a full-system or actual DMA execution test. With all 7 packed allocations present, retained weight payload alone is 14,909,440 B = 14.21875 MiB, plus descriptor 128 B allocation, compute resource and possible power state; actual leak duration/driver cleanup is unknown. Do not infer a hardware UAF or permanent hardware leakage across PD restart. The skipped frees avoid an obvious immediate DMA buffer free, but unreachable ownership is not a valid recovery contract.

Required fix: separate `prepare_to_destroy/drain` and destruction or introduce return-valued destructor that can return retryable/fatal non-quiescent. Before destroying pool or removing session, check/drain under correct owner and preserve all state if incomplete. Keep handle/session reachable in RELEASE_PENDING; if hardware cannot recover, explicitly quarantine resources with a durable owner and documented PD reset/recovery policy. Do not mark success or unlock/release/revote before appropriate SDK contract. Ensure repeated teardown does not double free or dereference a freed pool: preflight before irreversible destruction, or null and track each successful resource release. Coordinate session power_vote_end order with SDK; do not blindly swap order. `Q6_R_dmwait`, status/descriptor visibility, cache maintenance, inter-session DM0 ownership and HMX completion must be confirmed from actual installed SDK/device, not compiler barrier alone. Avoid infinite retry on sticky hardware fault.

Acceptance: real destructor or test-double of production state transitions (normal IDLE, INFLIGHT success/error, FAILED_UNDRAINED retry failure then success, unrecoverable quarantine, release retry and close). Assert no owner/free/release success before quiescence; exactly-once cleanup after success; no double-free; all pool workers joined. Mutation deliberately free owner despite outstanding DMA must be caught. Hardware SDK proof and device fault injection required; failure injection must use supported mock/simulator/diagnostic facilities, not arbitrary writes to hardware registers. Re-audit stack with error path and external SDK functions.

### R11-P1-02 — Non-committing RESOURCE is not necessarily a reusable execution state

Severity P1, STATIC, conditional fault-path contract gap. `fixed_prefill_hmx.c:1375–1416` pack only validates lock and shape; `:1460–1465` stream rejects non-IDLE *after* pack, `:1444–1446` sets sticky fault. `fixed_prefill.c:1042–1067` runs ACTPAR before stream; `:1203–1210` and `:1394–1400` return generic RESOURCE; `:1499–1526` starts next prefill without terminal health check. `fixed_block.c:906–963` does not commit KV on failed prefill. `fixed_call.h:84–101,144–151,300–317` allowlists RESOURCE and poisons only UNKNOWN. Thus unchanged-length RESOURCE can legitimately be classified REJECTED (commit certainty), but client is still READY although HMX state is FAILED_UNDRAINED. In current config a later T512 can do RMS and ACTPAR VTCM writes before stream rejects; T1 route may bypass HMX entirely. Pack writes activation region, DMA writes weight slot; no evidence of overlapping addresses in current layout. The risk is using an engine with unconfirmed resource ownership and retrying a sticky fault; not proof of memory corruption.

Required fix: distinguish commit certainty from engine health. Introduce explicitly non-retryable fault status or health flag/terminal session state; reject further compute/mutations before touching any potentially faulted workspace. Existing REJECTED semantics for healthy transient non-committing errors can stay. Conservative poison on ambiguous fatal RESOURCE is acceptable if protocol cannot distinguish, but don't change all local errors arbitrarily. Preserve output/KV atomicity; expose close/release retry with correct ownership. Check `dma_state` before ACTPAR (and any HMX/VTCM path), invalidate residency on failure including bg_begin failure. No unsafe COPY4 fallback on failed undrained engine. Define T1 behavior on a faulted session explicitly.

Acceptance: fault mock triggers DMA wait incomplete, confirms status/length unchanged, run/pack counters do not advance on subsequent attempted calls, truncate/write_kv behavior documented, only safe read/teardown allowed per contract. Verify recovery after drained/recreated session. Test both sync and async build variants even if async rejected. Production state-machine integration test with transport failure, unknown reply and hardware fatal state. Do not equate status white-list with global resource safety.

### R11-P1-03 — Target activation pack synchronization/ownership and real execution verification

Severity P1 release evidence gate, not a confirmed new normal-path race. `fixed_prefill_hmx.c:1135–1175,1349–1417,1484–1506`; `fixed_project.c:137–190,428–462`; `fixed_prefill.c:1042–1067`. Real ACTPAR writes VTCM from caller and three helpers, then synchronous dispatch waits on all done semaphores before starting background consumers/HMX. Address model below shows disjoint coverage for supported shapes. However, semaphore memory ordering for Q6 threads, VTCM visibility to HMX, owner/compute resource scope across worker threads, and hardware completion are not established solely by C control flow. Target output exactness is reported (324/324) but original dumps and target per-pack tests not supplied. FAKE branch at `fixed_prefill_hmx.c:624–634` returns 0 without packing or dispatch; host pipeline PASS cannot validate ACTPAR memory layout. A real disassembly is present but not an execution proof.

Required: validate serial vs parallel packed buffers with actual V73 sim/target, compare both planes lane-by-lane and sentinel gaps, width 896/4864, rows 16/32/48/64 and grouped 256/512, partial/fallback rows 1,3,4,63; alignment reject; all allowed GROUP4/8 build combos. Check every 128B store ownership, real `vpack/vshuff` lane order, cross-worker barriers and resource ownership. Include randomized/extreme U16, same pointer different input across scope, Q/K/V and gate/up reuse, no-op/missing worker mutation, swap-plane mutation, semaphore delayed worker, failure/abort before consumer starts. FAKE needs functional packing model or explicit NOT COVERED; never claim fake path verified real packing. Reconfirm normal output exactness and downstream KV/commit and target parallel scheduling. Evidence acceptance requires actual target tests, not only host address model.

### R11-P1-04 — Production release and long-running lifecycle remain blocked

Severity P1 release gate. `decode-max-dma-sync-summary/verdict.tsv`: numeric subgates PASS but build and acceptance FAIL. No release commit/default config approval, HTP 17 node tensors, SDK external stack budgets/high-water, sustained thermal/power run, multi-session target arbitration. Benchmark `fixed.c:388–415` uses typed client and bounded retry; real long-lived production caller not in bundle. Open/close ambiguity and partial teardown integration must be proven, including owner thread constraints, lost reply, reopen/reload/replay, HAP resource/power reconciliation, safe PD recovery. Actual state machine API assumes single owner/external serialization, not concurrent public API on same object.

Acceptance: explicit owner and close/recovery contract; exact CPU oracle tests and mutation; QNN numeric thresholds unchanged and real HTP 17-node dumps; formal short/long and mixed prefill-next for final variants; verified release identity/ABI; strict stack external budgets and high-water, normal and error paths; continuous 10–30 minute sustained load with per-window latency, temperature, actual clocks, power/energy per workload and thermal limits. No relaxations to stack or precision gates to get PASS. Host mock/reported tests do not close this release gate.

## 5. ACT_PARALLEL design review — retain the normal path

Scheduling: before projection, pack with synchronous `fixed_pool_prefill_rows`, then HMX caller becomes producer while other three threads consume published Blocks32. QKV scoped reuse (one pack per tile), O separate; gate/up scoped reuse (one pack per FFN group), down separate. No extra concurrent pool job; dispatch waits `qurt_sem_down` on every helper (fixed_project.c:428–448), stack `act_pack_work` lifetime covered. This avoids starving the existing three consumers or running producer/consumer at once with a separate pack job. `load_activation_rows` rounds its end to 4-row group, so parallel partition must be a multiple of four rows; guard `rows % (4*WORKERS)==0` ensures this with 4 participants; other rows return without prepacking and stream takes serial path. 64 rows split into four 16-row strips, 256 into four 64-row tiles in separate slots, 512 GROUP8 into two tiles per participant. 128B alignment checked on input; width is multiple 128 from validated projection shapes; row strip starts are 4-row aligned.

Address proof model: store base `plane + 4*block*ACT_TILE + row*TILE + t*ACT_TILE` for t=0..3, plane=LO/HI, each store 128 bytes, ACT_TILE=2048, HI_AT=311296. For each 4-row group, start offset row*32 multiple 128, four K-tiles per 128 channels; per-slot writes within 2*HI_AT=622592, distinct slots have grouped_stride=622592. Model compared serial/parallel interval multisets (not just total count), all 12 width/shape cases pass, each interval written once and covered exactly. `r11_act_pack_layout_model.py` logs. GROUP4/8 and two widths model are layout cases; not all combinations are publicly legal operator shapes. Does not prove byte lane order, actual grouped_at alignment/cache/coherency, or absence of races in SDK. Disassembly MAX/ACTPAR `fixed_prefill_hmx_act_pack_part` at 0x11a9c calls `load_activation_rows` 0x11b38; 0x11bec/11bf0 vlsr, 0x11bf4/11bf8 vpack, 0x11c40 etc vshuff, and vmem stores. Also stack vector temporaries/reloads remain, no claim full register residency. Actual normal scheduling evidence supports RETAIN.

Derived activation payload for full T512: QKV shared 512*896*2, O same, Gate/Up shared same, Down 512*4864*2 = 7,733,248 B = 7.375 MiB, 20 actual pack jobs (8+8+2+2), versus 38 projection calls (8*4+2*3). No reduction in logical activation payload from parallelism itself; ~3.60x pack wall speedup vs historical profile, ~90% of ideal 4x if equal work, not HVX utilization measurement. No physical bandwidth inferred. Weights 40,828,928 B = 38.9375 MiB, 1176 descriptors (512 QKVO + 664 FFN) retained. Static max VTCM layout unchanged by ACTPAR; actual granted capacity and external SDK attributes not in bundle. Next target should not attempt more pack parallelism without measurement; 0.93ms is now small.

## 6. P2 backlog

### R11-P2-01 — candidate matrix and Decode / energy comparison (high)
- `build-identity.txt` MAX/DMA_SYNC/ACTPAR vs MAX/DMA_SYNC verified; TURBO/DMA_SYNC vs TURBO/COPY4 verified. TURBO/ACTPAR absent; no power data. Test TURBO/DMA_SYNC vs TURBO/DMA_SYNC/ACTPAR, then matched MAX vs TURBO with identical kernels. Use same binary flags other than corner, identities per arm, real clocks/temperature and energy per prefill/sequence, separate steady-state and cold runs. Compare full sequence distributions and tails, not just T512. Test final ACTPAR short/long and prefill+append before production. T1 227/400 wins in ACTPAR and TURBO DMA 163/400, avoid causal T1 claims without isolated T1. No arithmetic combination of independent reductions. Document MAX vs TURBO decision by workload and power envelope.

### R11-P2-02 — close prepack lifecycle and observability (high)
- `fixed_prefill.c:1058–1061` bg_begin failure after successful pack currently returns without explicit projection_end. Within current caller QKV/gate/up and future run start reset scope, stream success clears one-shot flag, subsequent pack generally overwrites, so no demonstrated stale-output error in normal path. Make one-shot token explicit (`generation`, pointer/shape/scope, consume once); invalidate on *all* failed dispatch/begin/stream exits and attention overwrite. Check caller/worker ownership and payload counts. Add per-op pack count and bytes, serial fallback count, reuse hits, per-worker rows/ticks, separate diagnostic vs performance builds. Include fake/no-op detection; do not add per-element global counters on timing path. This complements P1-03; no need to redesign current fast path.

### R11-P2-03 — SwiGLU hotspot attribution before new LUT experiment (high)
- `fixed_prefill_kernels.c:1088–1284,1342–1365`; existing opt HVX and scalar LUT loads, profile path and experimental `SWIGLU_VTCM_LUT` source present but not enabled in identity. Use existing diagnostic counters for LUT, math, rejected blocks and fallback costs; verify target assembly; normal T512 2,490,368 gate/up/output elements (per tensor 4.75 MiB, min gate+up reads and product write 14.25 MiB logical), 11.645ms current stage. Inspect table locality and worker contention, measure warm/cold. Historical LUT8 rejected: do not repeat without new measurable hypothesis. VTCM LUT experiment (if not already rejected in project ledger) requires actual capacity/liveness, compare copy/setup overhead, worker scratch disjoint, exact 65,536 LUT codes and guard/fallback, retain/reject by end-to-end ABBA. No unconditional approximation or changed Q32 rounding. Aim for measured gain, not predicted 3ms. 

### R11-P2-04 — RMS/Softmax/AV remaining hot paths (medium)
- RMS PREP 10.062ms: keep RMS_HVX_SUM + SPLIT/MASK; EXACT_ROOT_ONCE rejected. Measure actual fallback and exact reduction/FP64 libcall and guard frequency with target diagnostics. Do not narrow guard without full V73 numerical proof. Softmax 6.430ms, AV 3.800ms: AV requant 2.473ms dominates AV profile; separate LUT hit/miss and saturation, panel sums based on stored U16, no return to unsafe pre-saturation aggregation. Reuse existing exact oracle and tests. GQA AV residency prior unstable, require new assumption. QK 7.167ms measure pipeline producer/consumer and actual memory before fusion. No large change before resource gates closed.

### R11-P2-05 — Profile contract and reproducible release evidence (medium)
- Rename/alias overloaded projection/QK profile fields in analysis layer, not silently change existing TSV schema; separate producer/tail, DMA kick/wait vs hardware busy. Bind every arm to build identity and raw run manifest. Include original 324/324 and 288/288 tensor compare logs; 77 Python gates and 4 lifecycle variants reports not reproduced here. Store run-specific test logs and disassembly identity. Baseline project state update as proposal only. Ensure 70ms P50 is not 70ms P95. Use phase2 historical execution report as evidence index, not sole proof.

## 7. Stack and tests actually run

`python3 r11_review_recompute.py /tmp/r11` executed 10 strict stack audits at `qcs_decoder_block_skel_handle_invoke` (8192) and `fixed_worker_main` (4096). All static subtotals below limits; all return exit 2 `budget_status=UNVERIFIED` because externals unbudgeted. MAX/ACTPAR main chain: skel40/run56/block416/prefill752/qk_pipelined144/hmx_qk_impl136/qk_backend2448/hexkl rm_to_wh1552/_HAP_debug_v2 288/vsnprintf external. Worker chain via RoPE/floor external. Main margin 2360B, worker 856B, profile main 1872B. Engineering budget remains 4096 worker even if configured stack allocation differs. Static known frames are lower-bound accounting along a modeled call graph, not full runtime bound. Need strict audit with external budgets and actual high-water for normal and errors, include new DMA teardown functions.

`python3 r11_host_review_probe.py /tmp/r11`: actual `tests/fixed/integration/test_fixed_read_kv_call.c` compiled with `cc -std=c11 -Wall -Wextra -Werror -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` and minimal `AEEStdErr.h` / RPC declarations; normal exit 0 FIXED_READ_KV_TRANSACTION PASS; mutation `-DFIXED_CALL_MUTATION_SKIP_STATUS_ALLOWLIST` exit 197 CHECK failed line 197. These are mocks with actual header, not SDK-generated stub/device. Same script actual destructor extracted into GNU11 mock; observed ownership loss. `python3 r11_act_pack_layout_model.py` 12/12 structural interval cases PASS, not target execution. Logs supplied alongside scripts.

| Gate | Status |
|---|---|
| Identity accessible | RAW 155/155; 30 missing |
| Steps and ABBA | RAW 4044/4044 records; 2 double-ABBA PASS |
| Decode | RAW timing, supplied 6 numeric + 2 repeat verdicts PASS; build/acceptance FAIL |
| Unknown business status | REPLAY-HOST PASS; mutation caught |
| DMA destructor | REPLAY-HOST FAIL contract (ownership lost); no actual device fault |
| ACTPAR address coverage | MODEL PASS 12/12; target lane/fence proof UNVERIFIED |
| 288/288 and 324/324 exact tensors | REPORTED; no raw tensors |
| 77 Python and 4 lifecycle tests | REPORTED; full suite absent/not rerun |
| Stack | RAW static accounting 10/10 within limits; strict 10/10 exit2 |
| Real SDK/HMX/DMA hardware fault injection, target compile | NOT RUN |
| HTP dump, runtime stack, sustained thermals, production integration | BLOCKED/UNVERIFIED |

## 8. R12 execution plan and acceptance

1. Freeze engineering baselines MAX/ACTPAR 68.974505 ms; MAX/DMA_SYNC 71.461224 ms; TURBO/DMA_SYNC 79.822187 ms; COPY4 R9 80.870521 ms. Preserve history; no default flag changes. Keep R10 unknown-status regression in CI.
2. P1-01/02 first: return-valued/preflight teardown, explicit resource fault health and commit outcome, durable ownership/quarantine/retry, no pool/resource free before safe, no prepack after fatal fault. Design SDK proof with supported error mock/target tests. P1-03 target ACTPAR layout and worker tests; P1-04 production integration and gates. No new speed claim until fixed candidate rebenchmarked.
3. Matched TURBO+ACTPAR ABBA, final MAX/TURBO continuous short/long and mixed sequences, power/thermal long run. Use same shape/input/weights and source; record p50/p95/p99 per-token and per-sequence, actual duration and temperature/power. Prioritize workload metrics, not another round number. 65ms can be exploration budget only after correctness; 3.975ms savings from 68.975 is hypothetical.
4. Profile SwiGLU first (11.645ms), then RMS/QK/Softmax/AV. Keep GROUP4/CHUNK256, existing pipeline, DMA_SYNC, independent oracle, proven numerical guards. Don't rerun rejected ASYNC/EXACT_ROOT_ONCE/LUT8/COPY8/GROUP8/CHUNK512/single-thread tile fusion without new measurable hypothesis. Do not spend main effort on weight DMA 1.671ms or ACTPAR 0.930ms absent new bottleneck evidence.
5. For every change: source identity, build flags, target disassembly, tests (normal/extreme/failure/mutation), ABBA with raw data, stack/ownership, explicit PASS/FAIL/BLOCKED and limitations. Update knowledge delta only as proposal; preserve R10 delta status. No automatic Skill Library changes or release authorization.

### Agent handoff template

```
Finding ID / severity / status:
Source snapshot / paths:lines / build flags / SHA-256:
Contract + failure trigger / current behavior / fixed behavior:
SDK semantics (exact installed version and source) / remaining assumptions:
Host replay / target tests / mutation / raw logs / outputs:
Resource ownership, quiescence, rollback, worker join and stack:
ABBA paths, p50/p95/max, per-sequence metrics, working point:
Missing artifacts / blockers / release gate:
Decision RETAIN/REJECT/DEFER, rationale and reopen condition:
Knowledge Delta proposal (not approval):
```

## 9. Companion artifacts

- `R11_KNOWLEDGE_DELTA.md` — proposed additions to V0.2.x.
- `r11_review_recompute.py` / `.txt` — actual ABBA/identity/profile/stack replay.
- `r11_host_review_probe.py` / `.txt` — actual host regression and destructor-body mock.
- `r11_act_pack_layout_model.py` / `.txt` — derived address model, not hardware simulator.

No production sources edited. No target build, no new hardware run, no physical bandwidth/power claims. Retain engineering candidate; production CHANGES REQUIRED / BLOCKED.
