# SM8550 W8A16 Decoder — Code Review R3

- Date: 2026-12-18
- Review mode: read-only; do not change production code during this review.
- Target: Hexagon V73, 128B HVX, T512 prefill, W8A16 (QInt8 weights / QUInt16 activations).
- Verdict: **PERFORMANCE CANDIDATE ACCEPTED; PRODUCTION MERGE BLOCKED pending evidence and numerical gates.**
- Predecessor: `SM8550_W8A16_CODE_REVIEW_R2.md`.
- Agent entry: `$sm8550-npu-development`, `$npu-code-reviewer`; delegate numerical analysis to `quantization-engineer`, attention work to `hmx-kernel-engineer` / `hvx-kernel-engineer`, measurement to `npu-performance-engineer`.

## 0. Execution contract

Read AGENTS.md and the corresponding NPU Skill references before editing. Revalidate findings against HEAD; uploaded file line numbers are snapshot coordinates, not stable identifiers. Preserve existing scalar oracle, signedness, offsets, per-node rounding, layout, public failure atomicity and all mutation tests. Do not weaken error guards to pass observed samples. Separate experiments by build variant; avoid bundling multiple optimizations in a benchmark. If hardware, binary, test input or QNN dump is missing, report BLOCKED/NOT RUN/UNVERIFIED. Do not fabricate results. No new performance claim without same-condition measured wall time. No QNN bit-exact claim without actual QNN dumps. Keep the 974.078 ms candidate available for regression/rollback.

Evidence labels: VERIFIED-STATIC = inspected actual source; VERIFIED-ARCHIVE = recomputed from provided raw records, not rerun on device; REPORTED = user's statement, supporting original artifact not supplied; MODEL = mathematical/host simulation, not target execution; UNVERIFIED = evidence insufficient. P1 blocks production acceptance; P2 is performance/engineering backlog, not necessarily a defect.

## 1. Scope and provenance (R3-P1-01)

Actual inputs inspected: seven uploaded source files (`fixed_prefill(2).c/.h`, `fixed_prefill_hmx(2).c`, `fixed_prefill_kernels(2).c/.h`, `fixed_prefill_soa(1).h`, `fixed_kernels(1).c`), standalone `profile.tsv` and `memory-stages.tsv`, and extracted `t512-add-hvx-abba-20261218.tar.gz`. The archive contains build identities and stack audits for control/candidate/profile, a1/b1/b2/a2/b_profile run records, `source/scripts/build.sh` and `source/src/fixed/dsp/fixed_kernels.c`. It does **not** contain the listed `disassembly.txt`, `symbols.txt`, `manifest.sha256`, `report.txt` (full-project probe), test source/scripts, three historical ABBA Markdown reports, MEMORY_TRACE build identity or its host steps.tsv. The ordinary b_profile build and steps are present; they are not the standalone memory trace run. Do not treat the materials inventory as proof of availability.

Build identity lists commit `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`, SDK 6.6.0.0, Hexagon v73, -O2, -mhvx-length=128B, -fno-fast-math, -ffp-contract=off, -fno-vectorize, -fno-slp-vectorize, four workers in steps, FFN_GROUP=4. Candidate enables BLOCKS32, PROJ_HVX, RMS_HVX, ADD_HVX, ROPE_ADD_INTEGER, SCORE_LUT, QK_BLOCK_LUT, AV_BLOCK_LUT, AV_PANEL, AV_ZP0, parallel rows/input/SwiGLU. **RMS_HVX_SUM and KV_PANELS are not enabled in the 974 ms candidate.** The archived b_profile adds DECODER_BLOCK_PROFILE; no MEMORY_TRACE in that identity. No disassembly body available, despite a hash entry, so instruction-level claims remain NOT RUN.

SHA-256 comparison (uploaded bytes versus candidate identity):

| Canonical name | Match | Actual uploaded hash if mismatch | Expected candidate hash if mismatch |
|---|---|---|---|
| fixed_prefill.c | yes | — | — |
| fixed_prefill.h | yes | — | — |
| fixed_prefill_hmx.c | yes | — | — |
| fixed_kernels.c | yes | — | — |
| fixed_prefill_kernels.c | NO | `2cd6c93d7bb0ece97b5c60ebd13f24495d4b6341dd5dc2d11048d5e13a001504` | `72d87352fb980e73ccac720d15a919ca880c740de0812dfefe73400b32074fd3` |
| fixed_prefill_kernels.h | NO | `a1e4d94c030d930fbbde2e207ce57d34ab07e5b568e29cc4b17bfe1c8df9e55e` | `5491a272b7d54d9e29444424c73d048f274f55bf049f16f1fa2118cc509b780c` |
| fixed_prefill_soa.h | NO | `fa1e8134dad4ba399a6a2fd66d903a1b73ca62f504f089031732f3884582f9ca` | `c8476ac360a7256191d10c0b6b1e4b082d37771d2a825a041d57d5694970da85` |
| archive source fixed_kernels.c and build.sh | yes | — | — |

All five run identities exactly match corresponding archived build identity files; host/device input hash lists match per run, and model/input data hashes and device identifier are consistent between runs. Host and DSP binaries differ across A/B as expected. These are internal record checks, not independent hashing of absent binaries/model bytes. Three mismatches may reflect later changes (e.g. diagnostic instrumentation) or different file serialization; do not assume the cause. **Do not transfer measured performance or bit-exact evidence to unmatched HEAD.**

Action: archive full source snapshot used by each build (or exact commit + dirty diff, generated ABI sources, toolchain and library identity), ELF or complete disassembly/symbols, manifest, command lines, original probe reports and results. Separate no-profile, ordinary-profile, MEMORY_TRACE and stats binaries and link each to hashes of raw output. Compute manifest with relative paths; verify `sha256sum -c`. Compare content and explain three mismatches, or rebuild/re-run exact uploaded snapshot. Device wall clock in env logs is Jan 2025; use run IDs/hashes and monotonic timestamps, not device wall time, to identify experiment. No need to disclose device serial or local paths in public reports.

Acceptance: source identity fully reconciled, manifest verified, per-run hash chain consistent, each claim refers to exactly one build identity. Status OPEN / P1 evidence gate.

## 2. R2 closure status

| R2 finding | R3 assessment | Required action |
|---|---|---|
| P1-01 old HMX decode ABI | VERIFIED-STATIC: `fixed_prefill_hmx.c:1-4` compile-time rejection of HMX_PROJ+BLOCKS32. This prohibits incompatible HMX decode, not a migration to Blocks32 decode. | Keep guard; separately validate supported single-token route. User reports `test_fixed_decode_hmx.sh` PASS, original log absent. |
| P1-02 Fake/real contract & mutation | Source contains rejection and SWAP_PLANES branches; `fixed_prefill_kernels.c:51-54` rejects incompatible raw-product mutation. Simulator and mutation test results REPORTED. | Supply/run tests on same source revision, do not conflate simulator with device. |
| P1-03 counters | VERIFIED-STATIC: `fixed_prefill_kernels.c:64-89,437-489`, `fixed_prefill_soa.h:115-132` add vector/invalid/scalar/exact counters. Stats and PARALLEL_ROWS incompatible at compile time, intentional diagnostic configuration. | Full projection probe reported 22/202752 = 0.010850695% vector fallback; report missing. Require invariants and exact probe flags/hash. |
| P2-01 whole-vector fallback | DEFER. 22 groups means 704 scalar-executed lanes out of 6,488,064 if every group reruns 32; invalid-lane count and double-fallback count are distinct. | Do not implement lane-level fallback now. Reopen only if other datasets or timing show material cost. Do not generalize reported rate to RMSNorm. |
| P2-02 intermediate projection buffers | OPEN / lower priority, Blocks32 and Stage still present. | Revisit after attention/rope; preserve transaction boundary. |
| P2-03 residency | Implemented; separate B/C/D ablation not done. | Document immutable lifetime, add test switch if needed; do not block current candidate on attribution alone. |
| P2-04 VTCM planner | Partial; fixed max-K grouped allocation remains. | Operator-specific workspace after hotspot evidence. |
| P2-05 AV ZP0 | VERIFIED-STATIC: `fixed_prefill_hmx.c:1373-1385` no duplicate miss calculation; column correction bypass remains at 1333-1352. | Further optimization in R3-P2-02. |

Full test scripts blocked by missing `hidden_short.f32` per user, not rerun here. The archive includes a 512→513 single-token smoke call in each rep with success status; not equivalent to formal short/long decode acceptance or HMX decode support. QNN dump comparison and locked frequency measurements remain UNVERIFIED/NOT RUN.

## 3. Independent performance recomputation

Host step latency `(end_ns-start_ns)/1e6`, select `phase=measured, L=0, T=512, rep>=1`; p50 is median of samples, not median of run medians. All archived 60 step rows across 5 runs (including rep0 and T=1) have transport/status=0 and ok=1. For each run five warm samples per T512.

| Run | min ms | p50 ms | max ms |
|---|---:|---:|---:|
| a1 | 1177.115 | 1179.276 | 1194.183 |
| b1 | 958.979 | 970.958 | 980.929 |
| b2 | 961.939 | 980.060 | 985.114 |
| a2 | 1171.826 | 1183.285 | 1188.823 |
| A pooled (10) | 1171.826 | 1183.178 | 1194.183 |
| B pooled (10) | 958.979 | 974.078 | 985.114 |
| b_profile (5) | 956.126 | 975.497 | 982.340 |

A/B candidate 1.214664x speedup, 17.6727% reduction. A/B DSP flags differ by ADD_HVX; this supports feature-level attribution given supplied records, not proof against all thermal/frequency variation. Historical 1645.857→974.078 ms = 1.689656x, 40.8164% reduction; historical timer scope vs new host wall time must be confirmed before claiming strictly comparable end-to-end speedup. b_profile is separate run, not paired overhead measurement. T=1 (L=512) p50: a1 20.552, a2 20.549, b1 19.987, b2 19.914, b_profile 19.838 ms. Functional status only, not output equivalence. A/B sample sizes small; no P95 claims. No QNN time-unit calibration; do not infer ratio to QNN.

### 3.1 DSP stages: separate independent profiles, 19.2 MHz

`profile.tsv` (standalone, memory trace correspondence verified below) vs `runs/b_profile/prefill/raw/profile.tsv` (ordinary profile), rep1–5 L=0. Do not add independent medians or parent and child counters. All values ms.

| Field | Standalone trace | Ordinary b_profile |
|---|---:|---:|
| PREP (two RMSNorm) | 70.640 | 70.824 |
| PROJECT (all projections) | 131.135 | 127.919 |
| QKV_BIAS_WORK (projection HMX-related) | 63.576 | 62.855 |
| ROPE_WORK (projection requant, NOT RoPE) | 66.999 | 64.646 |
| BIAS_ROPE (RoPE) | 226.529 | 229.009 |
| ATTENTION (QKV bias adds) | 1.418 | 1.426 |
| KV_CONVERT | 2.703 | 2.699 |
| MIDDLE | 81.199 | 80.238 |
| INPUT_CHECK | 3.105 | 3.110 |
| INPUT_ENCODE | 61.189 | 60.189 |
| RESIDUAL1_WORK | 8.165 | 8.226 |
| RESIDUAL2_WORK | 8.772 | 8.909 |
| SWIGLU | 92.798 | 93.338 |
| QK_WORK | 137.666 | 138.806 |
| ROPE_SWAP_WORK (QK HMX API) | 0.309 | 0.297 |
| ROPE_SIGN_MUL_WORK (QK readback) | 1.692 | 1.622 |
| ROPE_COS_MUL_WORK (QK code domain) | 56.528 | 56.513 |
| SCALE_MASK_WORK | 77.337 | 76.764 |
| SOFTMAX_WORK | 25.174 | 25.325 |
| AV_WORK | 107.060 | 107.343 |
| AV_PACK_WORK | 8.039 | 8.489 |
| AV_HMX_WORK | 0.248 | 0.249 |
| AV_READBACK_WORK | 0.440 | 0.426 |
| AV_REQUANT_WORK | 96.643 | 96.580 |
| COMMIT | 13.033 | 13.234 |

Do not equate HMX API submission with completed compute or hardware utilization. Rename overloaded profile fields at the schema version boundary, retaining backwards mapping. From ordinary profile, the dominant remaining stage is RoPE; AV is dominated by requant; QK+score together are a high-value fusion opportunity. RMSNorm and Projection have improved substantially; don't prioritize another full rewrite without a fresh isolated probe.

## 4. P1 numerical review: RMS_HVX guard is not a general error proof (R3-P1-02)

Location: `fixed_prefill.c:138-152,279-293,356-468`. The candidate uses float32 gamma/bias caches, row_scale calculated in double then cast to float, HVX qf32 arithmetic converted to sf after each op, estimate clipped, converted to integer, and a constant fractional guard `(0.125,0.875)`. Rejected lanes recompute the original double formula using current row root. This is real lane-level fallback, not the old scalar guarded reciprocal probe. Static source verifies integration. Previous reciprocal probe's zero mismatch does not validate this new float-vector path.

Problem: a constant margin assumes a maximum absolute difference between vector estimate and scalar oracle. The allowed config checks finite gamma/bias and positive scale, but imposes no magnitude or cancellation bound. Float conversion and multiply/add error depend on magnitude, and bias can nearly cancel product. Even ideal IEEE binary32 arithmetic can violate 0.125. Example (MODEL, NOT executed on HVX): n=896, all x=1, input/out scale=1, offsets=0, epsilon=1e-5, gamma=4194304.3, bias=-4194182.338635785. Scalar root ≈1.0000049999875; exact code-domain value ≈100.99000000022352 -> floor 100. Emulated successive binary32 operations yield 101.25 -> floor 101, fractional .25 is inside guard. This is a counterexample to generic proof, not evidence of an actual SM8550 mismatch or realistic trained model constants. QF32/SF conversion semantics and float-to-word truncation require target testing/documentation. Current supported model may admit a tight valid bound; demonstrate it explicitly.

Requirements:
- Keep exact scalar oracle and exact root operation ordering. Verify actual RMS1/2 gamma/bias, scales, eps, input code range, finite float casts and row_scale, qf32/sf rounding semantics, conversion and cancellation. Define parameter/row eligibility; use exact path for unsupported or nonfinite values. A fixed-model proof may be enough if the public optimized path enforces that model domain. Do not label all finite encodings supported unless proven.
- Prove `abs(estimate - oracle) <= E` using an analytical bound that includes float conversion, each arithmetic step and offset/bias cancellation. Accept only if the whole interval lies inside the same floor/saturation bin, otherwise fallback. One-sided saturation may accept safely if interval is wholly <=0 or >=65535, not merely because estimate saturated. Do not set margin from observed differences alone.
- Candidate RMS_HVX_SUM is OFF. If enabling SUM later (`369-409`), integer square sum fits uint64 (896*65535²), but reordered binary64 scaling/reduction changes root. Current fallback uses that modified root; it is not an exact fallback to original RMSNorm for SUM. Need either independent proof covering root error + exact-root recompute for rejected rows/lanes or explicitly approximate variant. Keep SUM separate from accepted build.
- Add diagnostic counts: accepted/rejected, actual mismatches without guard, false accepts, exact fallback ticks, nonfinite parameter/row rejects, saturation. Separate stats from production timings. Cover n=896 boundary sample from prior probe, synthetic cancellation above, zero/all-extreme rows, tiny/large scales, epsilon, negative gamma, bias cancellation, near integer boundaries and actual model dumps. Preserve exact IEEE semantics and -ffp-contract=off; test target float-to-int and lane order. For known model, require 0 mismatches over full RMS1/RMS2 outputs across multiple inputs and downstream graph regression. Report proof scope; QNN bit-exact remains separate.

Acceptance: guard bound or strict valid-model eligibility documented and enforced, target boundary tests + full tensor comparisons pass; SUM remains opt-in until proven. Current status OPEN / P1; no target failure demonstrated by this review.

## 5. R3-P2-01 — RoPE: remaining scalar mul / map path (highest measured operator)

Location `fixed_prefill_kernels.c:110-139,534-570` and `rope_output_code` / `rope_rows`; `fixed_prefill.c:680-706`. ROPE_ADD_INTEGER now avoids ldexp/floor in usual range; this is algebraically safe for ordinary prepared multipliers/valid U16 inputs (products small, power-of-two shifts). Source still processes each element through map, cos/sin integer guards, optional double fallback and add. Runtime 226.529/229.009 ms for 524288 codes, ~432 ns/code standalone. Need stage attribution for sign-map / cos / sin / add / copy; legacy ROPE_COS_MUL_WORK measures QK, not actual RoPE.

Implement only after microprobe: prepare immutable row cos/sin codes and per-channel constants; hoist model validation and scale prep. For head_dim=64 load exactly 128B; rotate half, use wide centered multiplication, preserve separate swap/signed/cos/sin/add encodings and node rounding. Consider replacing 256KiB per-Q/K sign map with proven integer affine map if efficient (test all 65536 input codes for each sign and encoding); map remains oracle if not. Measure map lookup vs arithmetic; never assume arbitrary LUT is a native efficient gather. Vectorize guard and count exact fallback separately. Test row-major/head-major, in-place vs separate output, actual alignment, sign order, all T512 positions, boundary/mutation and dump equivalence. First isolate ROPE_INPLACE flag (currently off) if useful, not bundle with new math. Target suggested engineering budget <100 ms then refine, not a measured expectation. Gate: zero oracle mismatch, same input/flags ABBA improvement, no regression in Q/K/V output layout or graph. Priority NEXT after P1 evidence.

## 6. R3-P2-02 — AV epilogue: remove per-lane checks via validated probability row

Location `fixed_prefill_hmx.c:1315-1388,1550-1727`. AV_REQUANT_WORK 96.643 ms / AV_WORK 107.060 ms ~90% ratio of independent p50s; AV_HMX API/readback tiny reported intervals are not physical utilization. ZP0 now bypasses column sums, but scalar 32-lane centered range check then vector merge then scalar LUT lookup remains. AV_PREFIX+AV_ZP0 and AV_PANEL are active.

For trusted Softmax producer with `pe.offset==0`, valid `ve.offset` [-255,0], nonnegative p and `S=sum(p)<=65536` (prove from actual softmax algorithm and padding; validate row sums when accepting external panel), centered AV accumulator abs <=255*S<=16,711,680. Raw I8 weighted accumulator abs <=128*S, correction abs <=128*S. This permits INT32 safely. General API currently permits arbitrary U16 rows and S up to 512*65535: do NOT remove per-lane checks globally. For packed panel, ensure sums match actual bytes and tail zeros (not just trust an unvalidated external sum). Can certify at producer, or check on external boundary. Use `blocks=(low+256*high+(128+ve.offset)*S)>>8`; do not separately shift correction. Preserve original double rounding through composed LUT or proven fixed-point guard. Benchmark direct vector arithmetic vs scalar LUT; AV has one multiplier, simpler than per-channel projection. Hoist AV LUT construction to Prepare where legal, separate cold vs warm. Keep generic nonzero pe.offset and malformed-panel handling. Test zero/all-max/negative centered values, S=65536 and S>65536, mask/tail, LUT hit/miss, nonzero offset and mutation. Goal: remove scalar range scans for trusted row path; evaluate epilogue speed separately, then full graph. No claim of current incorrectness.

## 7. R3-P2-03 — QK + Score fusion (high-value, exact code-domain composition)

Location `fixed_prefill_hmx.c:1238-1276,1471-1508,1747-1790,1890-1928`; `fixed_prefill.c:724-758`. Active QK_BLOCK_LUT + SCORE_LUT. QK epilogue has scalar LUT per valid lane; then materializes QK stage, copies visible prefix and performs another scalar LUT pass over 1,838,592 valid causal scores. Standalone QK code-domain median 56.528 ms, SCORE 77.337 ms. QK total 137.666 ms includes other packing/movement/unattributed work; don't subtract independent medians as exact residual.

Candidate: compose `composed[i]=score_table[qk_block_lut[i]]` using exact existing integer U16 intermediate, for same quant encodings/multiplier. On QK LUT miss compute old exact code then score_table[code]. This preserves logical quantization boundaries rather than algebraically combining multipliers. Cache invalidation key must cover all contracts affecting either LUT, including table identity/version. Maintain QK raw dump path (dump mode may differ), causal visible-only writes and padding policy; if API exposes raw QK preserve it and introduce separate internal fused entry. No double mask. For current fixed causal path, no assumption of arbitrary mask support. Softmax should consume correct score encoding. Benchmark fusion first independently; check all 65536 score inputs, all LUT entries, out-of-range blocks, raw QK dump and masked scores/softmax/AV/hidden outputs. Track score stage elimination and complete QK+Score measured same-rep p50. If fusion not faster, retain original. Do not call score lookup vectorized without checking actual implementation.

## 8. R3-P2-04 — Memory trace and attention workspace

### 8.1 Trace audit (VERIFIED-ARCHIVE)

Standalone `memory-stages.tsv` contains 192 data rows plus header, 6 reps * 8 tiles * 4 stages. Sum intervals within each rep/stage, then median of reps 1–5. Per-rep differences vs standalone profile stage ticks are only 162–189 QK, 570–681 SCORE, 325–396 SOFTMAX, 133–152 AV: consistent with profiling marker overhead; supports matching those two files. Do not join standalone trace to ordinary b_profile host steps (different record). Exact source/binary identity of memory run still missing.

| Stage | p50 sum of intervals (ms) | activation write B | weight write B | readback B |
|---|---:|---:|---:|---:|
| QK | 137.657 | 917504 | 2064384 | 16515072 |
| Score | 77.305 | 0 | 0 | 0 |
| Softmax | 25.156 | 0 | 0 | 0 |
| AV | 107.052 | 4128768 | 2064384 | 3670016 |

Counts identical each rep. QK=18.59375 MiB counted, AV=9.40625 MiB counted, total=28 MiB per prefill block, including 19.25 MiB readback, 4.8125 MiB activation write and 3.9375 MiB weight write. These count named logical hardware-interface events, NOT DDR bytes, memory bandwidth, cache misses, memory allocation peaks, full tensor traffic or total memory traffic. Zero score/softmax counters mean no named HMX transfer events, not no memory operations. QK tile readback grows from 458752 B to 3670016 B (8x), AV readback stays 458752 B/tile while activation/weight writes grow 8x. HMX tile compute output 2,064,384 QK codes vs 1,838,592 valid causal codes, ~10.94% of tile outputs outside causal visible region. Do not skip arbitrary individual lanes at HMX without preserving tile ABI. Per QK tile weights are copied for seven Q heads sharing K (same AV for V); potential reuse if schedule/activation workspace allow. Reordering tiles/heads may trade weight reuse for repeated activation packing, so benchmark. KV_PANELS off in candidate: repeated history packing is separate from VTCM weight copy; incrementally packing history alone won't guarantee fewer counted VTCM writes.

### 8.2 Workspace actions

Locations `fixed_prefill_hmx.c:1391-1405,1550-1595,1747-1790,1931-1986`, `fixed_prefill.c` create/destroy. QK per tile allocates 896 KiB stage (`14*64*512*2`), clears whole stage, allocates matrix/packed/qrows, then copies valid prefix. Eight tiles -> 7 MiB stage memset per call and 1,838,592 U16 visible copies (~3.507 MiB payload, 7.014 MiB logical copy read/write). AV allocates stage/matrix/packed per tile. Actual allocations can be proven from source, time share unknown. Preallocate maximum workspace in create, reuse, and preserve public transactional API (internal nontransactional output allowed only with outer commit and no exposure of failed partial tensor). Remove full QK stage zeroing only in private causal path after proving all consumers ignore tail; keep raw dump tail semantics and poison tests. Test allocation failure, repeated invocations, short/long, alias, causal tail poison and release order. Track allocations, bytes, pack/readback, actual wall time, peak workspace. Separate KV_PANELS experiment with full incremental correctness, then explore GQA shared resident weight scheduling. Avoid DMA rewrite until evidence identifies transfer bottleneck.

## 9. R3-P2-05 — ADD_HVX contract hardening, remaining input/SwiGLU hotspots

`fixed_kernels.c:172-242`. Current ADD_HVX replaces modulo/broadcast with chunk loops; widens U16, centered I32 products, split sum into >>2 and low residues, add rounding bias and shift, clamp/pack. Under input offsets [-65535,0], multipliers [0,32768], shift [3,30], each product fits signed I32 (65535*32768=2147450880). Quotient/remainder identity holds for signed arithmetic right shifts, and sum of shifted products + round bias fits I32. Good direction. Unlike input offsets, out.offset is not checked before unary negation at line 188 and vector add. Config validator only checks offset<=0; INT32_MIN negation is UB and out-of-range offsets can wrap vector code while scalar int64 clamps. For current valid U16 graph offsets no defect demonstrated. Require out.offset in [-65535,0] at public config/prepare boundary, or fallback to proven general path. Document `period>0`, nonzero size/period and supported alias rules; scalar generic shift/llround also needs valid scales. Test actual lane ordering of unpack/pack; target test negative ties, worst products, saturation, period/n tails, in-place QKV, residual n=period. Preserve mutation checks. A/B performance proven from archive; full output comparison missing.

Input Encode ~61 ms still scalar double division/floor in `fixed_kernels.c:69-83`; preserve peculiar float low/span and binary64 calculation order. Consider guarded reciprocal vector variant only after attention/rope; do not switch to generic scale/offset quantize formula (mutation difference). SwiGLU ~93 ms still scalar LUT/mul path under parallel workers; verify disassembly and LUT hit/working set before rewrite. Use exact U16 gate->SiLU LUT and guard multiplication. Avoid approximate replacements unless separate explicit error budget/variant.

## 10. Stack, power, scheduling and remaining gates (R3-P1-03)

Archived stack audit control/candidate/profile gives service worst known chain 5712/8192 B (2480 B nominal remaining), worker 1976/4096 B (2120 B nominal remaining). Audit explicitly terminates in external `vsnprintf@plt` and `_Dclass@plt`, so this is known frame chain, not complete worst-case proof. Need actual stack sizes from matching build and external call allowance/high-water test, especially debug/mutation builds and future fusion. Original disassembly absent, cannot verify intrinsic instructions/software floating helpers or audit script. Do not increase stack use blindly. Test resource acquire/release, worker ownership and failure paths. Current run logs provide successful smoke calls but no formal short/long acceptance, QNN dumps or locked frequency/power. Need production gate separate from functional development: exact source/build provenance, real target compilation, full independent scalar reference and QNN node outputs if QNN bit-exact required, short/long and repeated cache tests, device clocks/thermal/power policy recorded, same-condition ABBA. If QNN access is unavailable, label QNN alignment UNVERIFIED; never substitute host reference and call it QNN.

## 11. Execution backlog / recommended priority

| ID | Priority | Deliverable | Gate |
|---|---|---|---|
| R3-P1-01 | P1 | Reconcile 3 hashes, provide missing raw evidence + exact build/run manifest | all claims tied to build |
| R3-P1-02 | P1 | RMS float guard proof/domain + actual target boundary/full tensor tests; isolate SUM | zero false accept, oracle comparison, no unsupported params on fast path |
| R3-P1-03 | P1 | Full formal tests, stack evidence, QNN dump and clock/power acceptance | no silent missing tests |
| R3-P2-01 | P2 NEXT | RoPE isolated probe then vector main path | node-level exactness + ABBA |
| R3-P2-02 | P2 NEXT | AV trusted probability row specialization + epilogue | preserve generic contract; measure AV and full block |
| R3-P2-03 | P2 NEXT | exact QK/score LUT composition | full raw/fused dump correctness + paired measurement |
| R3-P2-04 | P2 | preallocated attention workspace, then incremental K/V and GQA reuse | no allocation/lifetime regression; measure bytes/time |
| R3-P2-05 | P2 | ADD domain guard + input/SwiGLU probes | exact vector/alias tests |
| R2-P2-01 | DEFER | projection lane fallback | reopen only on measured material cost |
| R2-P2-02/04 | DEFER | projection tile fusion / operator-aware VTCM | revisit after remaining hotspots |

P1 evidence collection and numerical guards can run in parallel with isolated P2 experiments, but don't replace accepted candidate until validation. No mandatory B/C/D residency ablation for merge unless claiming isolated residency contribution. First measure new RoPE subfields and actual AV/QK LUT hits/misses. Then single change at a time, run same input and same route. Recommended ABBA: keep no-profile candidate as control; profile separately; at least five warm samples each run, extend if noisy; archive all samples and exact hashes; compare full outputs and peak memory before claiming win. A/B order controlled, clocks/thermal documented; if fixed clocks unavailable, disclose. Calculate medians per stage independently, use real end-to-end time, sum per-rep only when explicitly disjoint and same invocation.

## 12. Reviewer validation performed in this turn

- Read actual uploaded files and archive; recomputed SHA-256 comparison, build flags, raw steps p50, profile p50 and stage memory counts, timing marker deltas. Verified run identity text and input hash list consistency. No target binaries executed.
- Independently simulated binary32 RMS cancellation example on host, not QF32 instruction semantics. This is a proof gap example, not target regression evidence.
- No full Host or Hexagon compilation, device benchmark, simulator, mutation test, QNN comparison, original disassembly inspection or script test rerun. User-reported tests and 22-vector fallback remain REPORTED until raw artifacts supplied.
- Review did not modify production files. Existing baseline preserved.

## 13. Agent handoff template

For each ID report: `status: OPEN | IN_PROGRESS | PASS | FAIL | BLOCKED | DEFERRED`; `source revision/hash`; `evidence`; `hypothesis`; `changed files`; `numeric contract and proof scope`; `test command and result`; `build identity`; `raw output paths`; `before/after timing with sample count and units`; `memory and fallback counters`; `limitations`; `rollback`. A PASS requires the specified gate, not simply code changes. End with merged list of unresolved P1 and prioritized next experiments. Do not silently mark reported evidence as independently reproduced.
