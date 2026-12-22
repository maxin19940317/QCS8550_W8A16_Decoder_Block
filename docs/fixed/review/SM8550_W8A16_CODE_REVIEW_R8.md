# SM8550 W8A16 Decoder — R8 Code Review

- Review ID: R8 / 2026-12-20
- Route: `qnn_aligned_fixed_a16_v1`, QCS8550/kalama, SDK 6.6.0.0, Tools 19.0.07 (recorded)
- Input: `r8-review-bundle-20261220.tar.gz`, SHA-256 `f05531a8753ecd380b6bbc34651866334aa9b51932846115218e67fee1c93660`
- Base HEAD recorded: `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee` (dirty candidate; not a release commit)
- Verdict: **RETAIN ENGINEERING CANDIDATES / PRODUCTION ACCEPTANCE BLOCKED**.
- Review mode: read-only production source; independently inspect archives, run Host tests in temporary extraction, recompute raw timing, replay static stack audit. No device/SDK rebuild, no production source modifications, no Git promotion.

## 0. Agent execution contract

Read AGENTS.md and `sm8550-npu-development`, `npu-code-reviewer`, `npu-performance-engineer`, `quantization-engineer`, relevant specialist skills. Verify all locations against current hashes before modification. Do not confuse a reported pass with a review-time execution. Preserve original scalar Oracle, thresholds, numerical nodes, transaction semantics, dynamic route isolation and four-worker pipeline. Do not change acceptance flags/thresholds simply to obtain PASS. Do not claim hardware HMX busy cycles from API duration, full-frequency lock from HAP vote, or runtime stack safety from static subtotal. Keep exact production config and diagnostic config separate. Prefer one isolated hypothesis per experiment. Do not repeat previously rejected variants without a new measured hypothesis.

Evidence labels: **STATIC** = source inspected; **RAW** = archive raw records independently recomputed; **REPLAY** = tool actually rerun here; **REPORTED** = report/log in bundle, underlying raw execution not rerun; **DERIVED** = arithmetic/contract analysis; **BLOCKED/UNVERIFIED** = unavailable or incomplete. A finding can close a known defect while a production gate remains blocked. No new confirmed model numerical mismatch was found in this review; this is not an exhaustive correctness guarantee.

## 1. Evidence inventory and identity

Two snapshots deliberately coexist. Top-level `src/`, `scripts/`, `tools/` correspond to `clock-turbo-attr` and `clock-max-attr`; nested `build/r7-followup-20261219/kernel-stage-source.tar.gz` contains the earlier kernel-stage source, tests, tools and contracts for `base`, `split`, `mask`, `maximum`. Independently compared shared files: only `src/common/decoder_block.h`, `src/fixed/rpc/service_fixed.c`, `src/fixed/host/fixed.c` differ. Correctly selected each snapshot when validating `build-identity.txt`.

| Build | Match | Mismatch | Not supplied |
|---|---:|---:|---:|
| base | 31 | 0 | 6 |
| split | 31 | 0 | 6 |
| mask | 31 | 0 | 6 |
| maximum | 31 | 0 | 6 |
| clock-turbo-attr | 31 | 0 | 6 |
| clock-max-attr | 31 | 0 | 6 |

186/186 accessible hash records match (not 186 unique files). Each identity's missing items: `hexkl_micro.h`, `libhexkl_micro.a`, `decoder_block_host`, `libqcs_decoder_block_skel.so`, generated `qcs_decoder_block_skel.c`, `qcs_decoder_block_stub.c`. Disassembly/symbol files matched. Do not treat this as binary attestation. Per-arm identity/input manifests, actual reference tensors, raw sysMon/runtime/rms counter traces and execution/TSan logs are not present in the outer compact bundle. `artifacts/manifest.sha256` lists historical source archives, but those archive bytes were not supplied; cannot verify their recorded SHA. Current upload hash above is newly computed, not an external manifest attestation. `reference-check.log` reports six references matched; no independent byte comparison here.

## 2. Independent performance recomputation (RAW)

Path root below: `build/r7-followup-20261219/`. For each `split`, `mask`, `final`, `max` and matching `*2` run, use `*-a1`, `*-b1`, `*-b2`, `*-a2` raw steps; pool only rep1–5, separately T512/T1. Wall = `(end_ns-start_ns)/1e6`. P50 = median of pooled raw samples; p95 = nearest-rank `ceil(.95*n)` (not max). All 37 steps files, 444 records: transport=0, status=0, magic=1463239217, backend=2, workers=4, ok=1; T512 length=512, T1 length=513. This verifies envelopes, not tensor bytes. Each of four ABBA comparisons has 20 samples per arm per T.

| Experiment | T | Arm | Min | P50 | P95 | Max |
|---|---:|---|---:|---:|---:|---:|
| split | 512 | A | 89.399479 | 92.5941665 | 94.856354 | 95.704010 |
| split | 512 | B | 89.882760 | 91.7817190 | 92.969844 | 93.627395 |
| split | 1 | A | 6.331093 | 7.1388545 | 7.496198 | 7.859218 |
| split | 1 | B | 6.722761 | 6.9686975 | 7.450782 | 16.025261 |
| mask_vs_split | 512 | A | 88.095573 | 92.3285420 | 93.420833 | 93.531875 |
| mask_vs_split | 512 | B | 86.165834 | 90.5639845 | 91.612604 | 91.619791 |
| mask_vs_split | 1 | A | 6.382448 | 7.0879690 | 7.426980 | 7.480625 |
| mask_vs_split | 1 | B | 6.419219 | 7.0051560 | 7.453229 | 8.905417 |
| combined | 512 | A | 89.766094 | 92.4554690 | 94.275417 | 94.420677 |
| combined | 512 | B | 87.133542 | 91.2172920 | 92.688021 | 92.924375 |
| combined | 1 | A | 6.954271 | 7.2435675 | 8.120365 | 8.146146 |
| combined | 1 | B | 6.723854 | 7.2758595 | 8.159010 | 8.813229 |
| MAX | 512 | A | 88.795624 | 92.8553905 | 94.581094 | 95.081719 |
| MAX | 512 | B | 80.251198 | 81.6832290 | 82.966458 | 83.122084 |
| MAX | 1 | A | 6.767865 | 7.1945570 | 7.490990 | 7.638125 |
| MAX | 1 | B | 6.107135 | 6.3956510 | 6.774791 | 8.800312 |

T512 B<A pair counts of 400: 290,323,346,400 respectively. Descriptive comparison, not statistical confidence; ABBA samples serially correlated and thermal/workpoint uncontrolled. T512 reductions 0.877%,1.911%,1.339%,12.032%. R2 historical 1645.857 -> 81.683229 = 20.15x, 95.04% reduction including workpoint effects. Do not report sub-80ms as achieved; even min=80.251198. Retain R7 historical TURBO 91.8578385; R8 TURBO+mask combined 91.217292; R8 MAX/base 81.683229. Do not splice independent p50s. For T1, combined B median is +0.032292 ms, not an improvement; split B max 16.025261 ms and MAX B max 8.800312 ms deserve tail tracking. Handoff's follow-up markdown section II uses max as p95 for MAX experiment; correct to table above (summary method nearest-rank, clarify if reporting alternate quantile convention). No tail SLA claim from n=20.

### R8-P2-01 — MAX + MASK is not the benchmarked 81.683 ms stack (STATIC/RAW, OPEN)

Identity flags independently diffed: base→split adds `DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK`; split→mask adds `DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK`; base→maximum changes only DSP_CORNER TURBO→MAX; mask→maximum removes both RMS cold flags and changes corner. base→clock-turbo-attr and maximum→clock-max-attr add PROFILE, PRODUCER_PROFILE, RUNTIME_DIAGNOSTICS. Thus clock attribution and MAX are **base** RMS path, not mask path. This is not evidence that MAX ABBA is invalid: single-factor base vs maximum identities support the intended workpoint comparison, though per-arm identities absent. It is a version-composition risk for R9.

Required: freeze explicit variants A=TURBO/base, B=TURBO/mask, C=MAX/base, D=MAX/mask. First compare C↔D using two ABBA sets and same input, complete identities, power/thermal observations, all tensor bytes. If sufficient budget, compare all four in counterbalanced order. Re-run diagnostic profile on winning D (separate from timing). Measure T512, T1 p50/p95/max and sustained throughput. Do not add 1.238 ms to 11.172 ms as measured benefit, do not extrapolate diagnostic stack for D. 80ms remains exploratory. Candidate if exactness/stack gates satisfied and repeatable improvement; otherwise retain separate A/B/C baselines.

## 3. R7 closure matrix

| Old finding | R8 review status | Evidence / residual |
|---|---|---|
| R7-P1-01 RMS/INPUT domain | Known defect CLOSED-STATIC; target tests REPORTED PASS | Pre-operation domain and invalid-lane fallback verified; PRM-dependent numerical proof and original target logs not independently replayed |
| R7-P1-02 Session / Busy Destroy | CLOSED-STATIC for supported serialized owner-thread contract; target stress REPORTED | Registry IDs, busy guard, parent preflight, owner DSP thread binding, transactional host KV; external raw close concurrency excluded |
| R7-P1-03 Vote lifecycle | CLOSED-STATIC for reported failure states; hardware policy remains gate | NONE/ACTIVE/CLEANUP_FAILED and explicit release; do not infer all SDK/HAP behaviors |
| R7-P1-04 formal / stack | PARTIAL/BLOCKED | six short/long numeric gates PASS as archived verdict; build/acceptance FAIL; raw HTP and runtime high-water absent |
| R7 P2 RMS cold path | RETAIN candidate | independently verified ABBA + disassembly audit; mask tests reported |
| R7 P2 AV GQA / SwiGLU LUT8 | DEFER | R7 execution report: LUT8 +0.627ms REJECT; AV residency mixed groups, no promotion |
| R7 P2 weight copy / commit | OPEN | preserve COPY4, prioritize measured bottlenecks |

## 4. RMS cold path and numerical contract

Source `src/fixed/dsp/fixed_prefill.c:391–407, 409–430, 448–509, 528–542, 577–630, 730–776`; `fixed_kernels.c:70–180,363–394`. `rms_normal_params` constrains input scale `[2^-500,2^490]`, output scale `[2^-128,2^128]`, nonzero gamma and prepared gamma `[2^-32,2^32]`, bias/scale ranges; row_scale `[2^-32,2^32]` before vector operations. Invalid input domains in Input Encode are replaced with zero before first qf32 subtraction, predicate forcibly rejects lane, scalar computes original value. Prior R7 extreme overflow example out.scale=1e-40 and gamma≈1e-37 outside new domain. These checks are materially stronger than testing a saturated output for finiteness. Original scalar root is computed once on first rejection and used in exact lane fallback. Centered negative integer trunc-minus-one intermediate is rejected by fractional predicate at exact integer, saturation candidates clamp correctly under proven error bound. Reviewed proof in `r7-rms-domain-20261218.md`; retain explicit dependencies on V73 qfloat rounding and zero-conversion error; not an independent formal proof of all ISA behavior.

`rms_failed_half` maps word predicate via 32 one-hot bit values, OR rotates 64/32/16/8/4 bytes; `rms_fallback_32` loops `ctz(failed); failed &= failed-1` on nonzero mask. No signed shift of bit31. Same root and scalar formula. Whole-row fallback retains original Oracle. Compile checks at `fixed_prefill.c:9–15` enforce SPLIT dependencies and MASK→SPLIT. `tests/fixed/unit/test_rms_cold_path.c` explicitly checks lane mapping, zero mask, all ones, bit31, alternating and random masks, output sentinels, both base offsets. 4168 cases in reported target log, plus 134 row guard suite, 47 domain cases, R6 mutation with actual58631/expected58632 deliberately detected. The mutation mismatch is expected, not an unexplained production failure. Host cannot execute actual V73 intrinsics; no new mismatch reproduced in this review. Do not weaken the guard to gain speed.

Diagnostics from summary.json (REPORTED, not raw counter replay):
| Counter | RMS1 base → mask | RMS2 base → mask |
|---|---:|---:|
| rows | 512→512 | 512→512 |
| fallback lanes | 23777→23777 | 18635→18635 |
| exact roots | 512→512 | 512→512 |
| empty helpers | 2098→0 | 2788→0 |
| inspected lanes | 441344→23777 | 424192→18635 |
| fallback worker-sum ms | 7.578→5.075 | 6.544→4.123 |

Reduction in inspected lanes 94.61% / 95.61%; fallback lanes total 42412/917504 ≈4.6225%. Root totals 109203+109621 ticks at 19.2MHz ≈11.397ms summed worker time, not wall. Matching counters alone do not prove numerical equivalence; preserve byte-diff and boundary tests.

### R8-P2-02 — Every row still requires exact root; remove redundant work experimentally (OPEN)

In reported model diagnostics, all 1024 rows hit lazy exact root, even though only ~4.62% lanes fall back. HVX integer square sum plus original reduction therefore duplicates root work for this distribution. Prior R7 no-SUM experiment not conclusive and before MASK; do not simply disable macro: current SPLIT requires SUM. Design controlled variant computing exact binary64 root once per row up front, using same qf32 normalize, same dynamic guard and mask fallback, no integer reduction. Refactor dependency narrowly with separately reviewed variant, preserve oracle order and guard proof; also test all-safe row where lazy path wins, sparse dense and extreme distributions, R6 mutation. Report root_count, whole_rows, fallback_lanes, code equality, worker-sum and wall separately. Benchmark at frozen workpoint vs mask. Never approximate root or lower guard without new proof. Also consider moving invariant parameter-domain scan to immutable create/prepare with snapshot/version ownership proof; no assumed saving, isolate from root experiment.

## 5. Session lifecycle and power resource review

`service_fixed.c:49–117,125–164,188–271,277–389`: registry uses non-reused IDs until overflow, atomic acquire/release lock, busy guard and persistent owner thread. Registry lock not held across kernel/HAP calls. `fixed_block.c:430–447` checks both pools before teardown; `fixed_prefill_destroy` returns failure before freeing shared resources if projector busy. `session_teardown` keeps closing state, retains vote context on cleanup failure, clears owner only when block destroyed. `performance_vote_end` accepts destroy success or documented unsupported + successful neutralizing reset; otherwise CLEANUP_FAILED and retry. Host uses explicit release then raw close, KV uses independent stage. Prior UAF and lost-vote defects addressed for supported owner-thread serial contract. R7 execution evidence reports cross-thread HMX exception before fix and rejection after fix; original logs absent here. Do not reopen resolved defect merely because evidence compact; record reported status separately.

### R8-P1-03 — Finish supported client recovery and owner / vote acceptance (PARTIAL)

This is a release gate, not a newly observed data race or leak. `fixed_call.h:14–20` returns release error preserving handle, but `fixed.c:400–408` CLI prints close failed and exits; no retry/recovery policy at that call site. `fixed_call.h:41–63` guarantees host output commit only after successful envelope, not remote rollback when response lost after DSP commit. `fixed_block.c:906+` and service run mutate remote state before return. Define contract for unknown transport completion: poison/reopen/reload or query/reconcile state, never assume safe retry with old expected length. Current CLI abort behavior is compatible with fail-stop testing but not a recoverable long-lived API. Bind host thread to supported DSP owner behavior and specify what happens if owner thread exits/changes, including failed load before resources acquired (`service_fixed.c:258–271`). Close/release errors must retain recoverable state in production client, distinguish raw close ambiguity from release retry. Verify real device independent loaded sessions/power arbitration, negative HAP paths (mock or SDK-supported), owner rejection, process teardown, repeated release; no raw close overlap outside supported contract. No unconditional cross-thread HMX unlock or speculative SDK calls.

R8-P2-03 — Host staging alias contract (DEFENSIVE, OPEN): `fixed_call.h:23–38,41–63` assumes non-overlapping caller stage/output and distinct key/value destinations; current CLI allocates them separately. Document preconditions or reject overlapping ranges for a reusable API. A stage==output call would overwrite output at memset before transport result; not a current CLI failure. Add alias/failure injection tests if API advertised to arbitrary callers. Do not remove staging copy to improve COMMIT without preserving transaction guarantees.

## 6. Production acceptance and evidence reconciliation

### R8-P1-01 — Formal release configuration (BLOCKED)

`build/r7-followup-20261219/decode-mask-qnn-summary/verdict.tsv` independently inspected. Build FAIL `build flags differ from the route`, acceptance FAIL. Six numeric thresholds and repeat.short/long PASS **as recorded**; no raw tensors provided. Numeric observed vs limit:
| Scene/Tensor | relative L2 | median relative L2 | max abs | rows over limit |
|---|---:|---:|---:|---:|
| short hidden_out | .00497226 | .000470331 | .0138912 | 0 |
| short k_out | .000130202 | .000084009 | .00083907 | 0 |
| short v_out | .000217757 | .0000788399 | .000407807 | 0 |
| long hidden_out | .00153943 | .000429486 | .0044474 | 0 |
| long k_out | .0000908274 | .0000528446 | .000960928 | 0 |
| long v_out | .000195677 | .0000531943 | .000340762 | 0 |

Hidden thresholds L2≤.01, median≤.001, max abs≤.03; KV L2≤.0005, max abs≤.002. 6 repeat bytes identical per short/long reported. This is a major advance from R7; not QNN bit-exact and does not establish 17 internal HTP nodes. No independent 1332 output comparisons (37*12*3 count verified arithmetically, envelopes verified). Need 17 HTP tensor dumps with node mappings/encodings/shape/inputs/tool identity, approved manifest, original raw references and candidate tensors; formal acceptance on reviewed exact variant. Read nested `tools/common/summarize.py` and repository-gates report; dirty alone not precise cause: build gate rejects macros and recorded source not matching recorded commit. Preserve formal gate. Propose separate candidate review state; only actual authorized promotion with exact config/clean source commit, new binaries and recollected formal data. Do not alter old identity or pretend HEAD matches. Maintain dynamic route isolation, re-run normalized disassembly/sections. All stages/threads runtime stack gate below.

### R8-P2-04 — Stale TSan handoff + evidence normalization (OPEN)

R8_HANDOFF §4 says TSan NOT RUN due GCC libtsan_preinit.o. Included `r7-followup-tsan-20261219.md` reports actual Clang 9 TSan health positive race, mutex negative control, pipeline chunks 128/256/512 and four lifecycle variants pass, then long-term entry `tests/fixed/integration/test_fixed_tsan.sh` PASS, entry regression 5/5. Nested snapshot contains script and fixtures. Correct state: **Clang Host TSan REPORTED PASS, GCC direct link BLOCKED, original raw logs/binaries not bundled, current review TSan NOT RUN**. This is not QuRT/HMX proof. Reconcile both docs, append raw TSan output + source hash and toolchain manifests. Update p95 table using one explicit quantile method. Include per-arm identity and model/input/ref manifests, sysMon raw/qtimer synchronization, runtime/diagnostic TSV and original outputs rather than only summaries. `artifacts/manifest.sha256` two listed historic archives not bundled; publish complete evidence or mark unavailable, never regenerate a new hash as if it were old archive. `reference-check.log`, `cold-counts-unit.log`, `dynamic-isolation.log`, and layout log are supplied summary evidence; not full raw validation.

## 7. Stack audit (REPLAY)

Re-executed current `tools/common/stack_audit.py` against all six matched disassemblies with entries `qcs_decoder_block_skel_handle_invoke` (8192) and `fixed_worker_main` (4096). All 12 linked-image subtotals pass; every runtime/full stack status UNVERIFIED. Strict external-budget mode with MAX worker returns 2 (unknown externals), as expected.

| Build | Main bytes / 8192 | Worker bytes / 4096 | Worker remaining static |
|---|---:|---:|---:|
| base | 5960 | 3304 | 792 |
| split | 5960 | 3304 | 792 |
| mask | 5960 | 3240 | 856 |
| maximum | 5960 | 3304 | 792 |
| clock-turbo-attr | 6520 | 3304 | 792 |
| clock-max-attr | 6520 | 3304 | 792 |

Main deepest path includes AV backend → hexkl_micro_hmx_rm_to_wh_i8 → _HAP_debug_v2 → vsnprintf external. mask worker deepest chain moved from RMS/sqrt to RoPE `fixed_worker_main(32) -> run_part(96) -> fixed_prefill_rope_part(32) -> fixed_prefill_rope_rows_mapped_signs(72) -> rope_rows(1424) -> rope_rows_hvx(1168) -> rope_mul_hvx_32(400) -> node_code(16) -> floor(external:unknown)`. Reduction 64B is real linked-image subtotal change; MAX (base) retains 3304. `qurt_thread_attr_get` configured main stack 16384B REPORTED from clocks.json; context stack rc -1, no raw runtime TSV. This is configured capacity only, not actual high-water, not authorization to raise 8192/4096 project budget. Diagnostics increase main subtotal by 560B, not part of no-profile build.

### R8-P1-02 — Complete actual stack safety gate (BLOCKED)

Continue strict external budget awareness. Use SDK-supported observation or validated upper bounds for external subtrees, worker and main including error/close paths; stress cold path, tails, diagnostics, HMX error logging. If main unsigned PD high-water not available, report BLOCKED, do not write live stack or use undocumented addresses. Worker-owned stack can be instrumented safely only before launch/after quiescence with validated ABI and measurement policy. Retain main/worker existing budgets and agreed safety margin. A strict external budget argument is an assumption, not measured fact. New MAX+MASK stack audit required; no inheritance from separate builds.

## 8. Power / performance attribution and R9 opportunities

`clock-turbo-run` and `clock-max-run` raw profile rep1–5, 19.2MHz. Host wall P50 T512=92.396094 / 82.803541ms (diagnostic runs, distinct from no-profile ABBA). All fields independently median; no p50 summation. Clock summaries REPORTED: Q6 1401.6→1478.4MHz; BIMC mean 2679.92→3641.22MHz, min 547.35 both, MAX peak4237.29, HMX query -3, DCVS observed off in windows. Not full system lock. Request MAX not production policy by default. No sustained thermal/energy/power evidence; compare fixed duty cycles, cool-down, randomized/repeated ABBA, long sequence T1, temperature/throttle and energy per call if available.

| Profile field | TURBO base | MAX base |
|---|---:|---:|
| PROJECT | 25.336 | 22.153 |
| QKV_BIAS_WORK (producer wall) | 24.576 | 21.489 |
| ROPE_WORK (join tail) | .687 | .625 |
| PROJ_WEIGHT_COPY | 11.593 | 9.672 |
| PROJ_ACT_PACK | 4.049 | 3.342 |
| PROJ_HMX_MM | 4.993 | 4.780 |
| PROJ_READBACK | 1.645 | 1.555 |
| PROJ_MERGE | 1.743 | 1.650 |
| SWIGLU | 13.278 | 11.884 |
| PREP RMS | 12.000 | 11.199 |
| QK_WORK | 7.695 | 7.173 |
| SOFTMAX_WORK | 6.872 | 6.309 |
| MIDDLE | 7.924 | 6.269 |
| BIAS_ROPE | 6.654 | 6.086 |
| AV_WORK | 4.152 | 3.807 |
| COMMIT | 3.270 | 2.770 |
| KV_CONVERT | .918 | .867 |
| ATTENTION (bias) | .730 | .617 |

Weight copy ~45.0% of MAX producer independent p50; high-priority dataflow hypothesis. API elapsed not hardware busy. Q6 +5.48%, BIMC mean +35.87%; cannot infer isolated bandwidth/compute shares from this co-varying experiment.

### R8-P2-05 — Projection dataflow (OPEN)

Keep COPY4, CHUNK256, FFN_GROUP4 and four-worker pipeline. Weight copy 9.672ms MAX base vs HMX API4.780ms; consider producer-side weight double buffer, DMA overlap only after actual SDK support/ownership/completion proof, operator-specific residency with VTCM capacity and failure tests. Distinguish actual bytes vs logical copies and HMX completion vs enqueue. Do not blindly reintroduce GROUP8, CHUNK512, full l2fetch, single-thread tile fusion. Compare current control with one new dataflow variant on same workpoint, profile critical path, track producer starvation, worker join, workspace and stack.

### R8-P2-06 — SwiGLU / Attention / Commit (DEFER until stable baseline)

SwiGLU 11.884ms MAX base; prior LUT8 rejected (92.217→92.844 reported). No unchanged re-run without hypothesis; inspect LUT locality/actual target disassembly and profile indexed lookup + integer epilogue; preserve intermediate node codes. QK7.173, Softmax6.309, AV3.807: prior AV residency inconsistent, not automatic promotion; try only with evidence of actual copy bottleneck at fixed workpoint. Commit2.770: preserve public transaction, optimize internal buffer lifetimes rather than remove host staging. All reported timings independent p50.

## 9. Review-time tests and reproducibility

Actual tests executed from nested snapshot in temporary extraction, not in production repo:
- Host GCC pipeline 128/256/512: 3/3 PASS. `-std=c11 -O1 -g -Wall -Wextra -Werror -pthread -D_POSIX_C_SOURCE=200112L -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_SOFTMAX`, T512/PARALLEL_ROWS/PROJ_PRECOMPUTE/INTEGER/CACHED/BLOCKS32/HVX/NO_STAGE/BLOCKED_SOA/PIPELINE and CHUNK_COLS={128,256,512}; `-ffunction-sections -fdata-sections -Isrc/common -Isrc/fixed/dsp`; sources fixed_prefill, fixed_prefill_kernels, fixed_prefill_softmax, fixed_project, fixed_attention, fixed_kernels, fixed_prefill_hmx + `tests/fixed/unit/test_fixed_prefill_pipeline.c`; `-Wl,--gc-sections -lm`. Host branch, no actual HVX/QuRT. All `FIXED_PREFILL_PIPELINE_UNIT PASS`.
- `python -m unittest tests.common.test_build_contract tests.common.test_repository_layout`: 49/50 pass, 1 fails only `test_current_repository_is_valid` due no `.git` in snapshot. BLOCKED repository-specific test, do not fabricate git repo to claim validation. Archive log records original 50/50 PASS.
- `python -m unittest tests.common.unit.test_stack_audit tests.common.unit.test_verify_bundle`: initial one error missing temporary root build dir, created only local extraction `build/`, reran 20/20 PASS. Does not establish real artifact acceptance.
- 12 stack_audit replays and strict unknown external exit2 described above.
- `sha256sum` and Python hash comparison, raw timing recomputation. Python script provided alongside report.
- Target build, real hardware, TSan replay, SDK lifecycle, raw tensor comparisons, actual runtime stack: NOT RUN here. The bundle includes tests but not SDK/generated RPC files; no hardware claims from Host tests.

## 10. Execution backlog / Definition of Done

| Order | ID | Owner skill | Required output |
|---|---|---|---|
| 1 | R8-P2-01 | performance | freeze exact four variant identities; MAX+MASK isolated ABBA; retain if reproducible |
| 2 | R8-P2-04 | reviewer/performance | reconcile TSan and p95, full raw evidence and source manifests |
| 3 | R8-P1-01 | reviewer/quantization | approved candidate config + actual release commit + formal numeric/build/HTP artifacts; no threshold relaxation |
| 4 | R8-P1-02 | runtime/reviewer | per-thread external-inclusive stack evidence or explicit blocked status |
| 5 | R8-P1-03 | runtime | supported recovery, owner and power contracts, real RPC fault/stress evidence |
| 6 | R8-P2-02 | HVX/quantization | exact-root-once isolated variant with bit parity and workload distribution test |
| 7 | R8-P2-05 | HMX/VTCM/performance | measured weight-loading hypothesis, async contract if supported, ABBA |
| 8 | R8-P2-03/06 | reviewer/HVX | alias contract, only evidence-driven additional kernel experiments |

Gate all candidate builds: source and binaries identity, exact scalar parity incl mutation and boundary tests, target compilation, failure transaction, concurrency and lifecycle, stack, full prefill/next and short/long, dynamic isolation, same workpoint no-profile ABBA, thermal/frequency characterization. Formal production requires all P1 gates, 17-node HTP evidence and explicitly authorized configuration. Do not turn external observation gaps into PASS. 80ms exploration first, 70ms longer-range budget only; no promised latency.

## 11. Agent handoff format

For each finding: ID / status / exact source snapshot and build flags / source line(s) / root cause and scope / change / test command and exit status / raw paths and hashes / target code-diff counts / stack audit / same-workpoint ABBA raw samples / remaining blockers / rollback method. Distinguish RAW, STATIC, REPLAY, REPORTED, DERIVED and BLOCKED. State which variant wins (TURBO/base, TURBO/mask, MAX/base, MAX/mask); do not conflate. Candidate review can pass engineering evidence while production stays BLOCKED. Keep current R8 archived evidence immutable.
