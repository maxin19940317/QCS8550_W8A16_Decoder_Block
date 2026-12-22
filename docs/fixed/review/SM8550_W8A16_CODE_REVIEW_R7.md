# SM8550 W8A16 Decoder — R7 Code Review

- Date: 2026-12-18
- Scope: `r7-review-bundle-20261218.tar.gz`, R6 review and R7 source/evidence.
- Bundle SHA-256: `f658558fcdb557349eacda44287b911ae11b65f055a265dd1e7b0bfe4c4f19c9`.
- Base commit recorded in archive: `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`; dirty candidate, not a release commit.
- Route: `qnn_aligned_fixed_a16_v1`; QCS8550/kalama; V73, 128B HVX; SDK 6.6.0.0 / tools 19.0.07 (reported build metadata).
- Decision: **RETAIN engineering candidate; CHANGES REQUIRED for production promotion.**
- Frozen measured candidate: **91.8578385 ms** T512, TURBO request, no profile, 20 valid samples, COPY4 + CHUNK=256 + FFN_GROUP=4. Actual clocks not independently verified.
- Review mode: read-only. No production source changes, no target SDK rebuild, no SM8550 execution in this review.

## 0. Agent execution contract

Read `AGENTS.md`, `sm8550-npu-development`, `npu-code-reviewer`, relevant quantization/performance/HMX/HVX skills before changes. Reconfirm findings against current source and build identity. Use actual artifact paths and record exact commands. Do not reinterpret an old report as new evidence. Preserve Scalar Oracle, node encoding, rounding, saturation, failure atomicity, pipeline overlap and ownership. No unapproved power/thermal/global device settings changes. Do not change default production flags to make an experiment pass. Do not shrink numerical guards based on observed mismatches alone. Prefer one-factor experiments; distinguish cold model loading from steady-state per-call. Retain rejected experiments and original samples. A candidate can be retained for experiments while production acceptance is BLOCKED.

Evidence labels:

- `VERIFIED-RAW`: independently recomputed from attached raw TSV.
- `VERIFIED-STATIC`: independently inspected exact source or matched disassembly.
- `VERIFIED-HASH`: file bytes match recorded hash (does not establish runtime provenance alone).
- `REPRO-HOST`: compiled actual scalar code and ran locally.
- `MODEL`: arithmetic/host model, not an actual V73 implementation test.
- `REPORTED`: handoff or evidence markdown describes test; raw evidence/test source absent.
- `UNVERIFIED`, `NOT RUN`, `BLOCKED`: distinguish missing proof, unexecuted test and missing prerequisite.

## 1. Artifact identity and evidence limitations

Independently extracted archive and checked every SHA-256 row in both build identities. Repository-relative paths resolved against archive root; output filenames against the identity's directory.

| Build identity | Matches | Mismatches | Missing |
|---|---:|---:|---:|
| `build/project-producer-20261218/copy4/build-identity.txt` | 31 | 0 | 6 |
| `build/t512-r7-memtrace-20261218/build-identity.txt` | 32 | 0 | 6 |

The 31/32 matches include `disassembly.txt` and `symbols.txt`, not just source. Missing from EACH: external `hexkl_micro.h`, `libhexkl_micro.a`, `decoder_block_host`, `libqcs_decoder_block_skel.so`, generated `qcs_decoder_block_skel.c` and `qcs_decoder_block_stub.c`. Thus all available files match; do not claim full ELF/dependency reproducibility or 100% of all identity rows. Candidate recorded host hash `27feba9d3b75ba2cc0d51b526a27dbae9d25e8ff84645205967687b2acc76ae8`, skel hash `fc055c502d425e7af7f42f1ede8c16df7b0fcff41675127662c74f30cf4e2317`; actual binaries absent. The nested full COPY4 archive `artifacts/source/t512-project-producer-copy4-abba-20261218-v2.tar.gz` is listed in manifest as `d6ad24966506ed70b331872b27fbff03aba64d9b33d9c14b8c1c536668535a71`; the nested archive itself is absent.

The R7 bundle has the complete candidate repository sources recorded in identity (plus tools), but not per-arm identities/ELFs/device logs, full 25-run archive, independent CPU output bytes, test/mutation scripts and raw logs. 900/900 EXACT, 43/43 build contract, 120064 RMS codes, 98304 input codes, 7204 softmax cases, simulator concurrency/fault-injection and mutation results are **REPORTED**, not rerun. R7 explicitly states TSan NOT RUN and QNN/short-long acceptance BLOCKED. Do not present checks as independently verified solely because a report is hashed.

## 2. Performance: reproducible statistics

Data: `build/project-producer-20261218/{e1,e2,f1,f2,g1,g2,h1,h2}/prefill/raw/steps.tsv`. Each contains 6 pairs of T512/T1 records. Exclude rep0 from timing only, check all raw records: 96/96 have `transport=0`, `status=0`, `ok=1`, `length=L+T`. Here transport field is return status, not runner `--transport 1` selector. Arm mapping follows handoff and timestamps: e1,f1,f2,e2; g1,h1,h2,g2. For each arm compute `(end_ns-start_ns)/1e6`; use pooled raw values for median; P95 nearest rank. No deletion of slow samples.

| Stage/arm | n | min ms | p50 ms | p95 ms | max ms |
|---|---:|---:|---:|---:|---:|
| T512 control e1/e2/g1/g2 | 20 | 93.016406 | 94.380026 | 95.844635 | 96.379011 |
| T512 candidate f1/f2/h1/h2 | 20 | 88.170365 | 91.8578385 | 93.166771 | 93.868229 |
| T1 control | 20 | 6.568281 | 7.1174475 | 7.740885 | 11.105521 |
| T1 candidate | 20 | 6.328542 | 7.093151 | 7.641146 | 7.874428 |

Per-run T512 median in ABBA order: e1=95.744271, f1=90.850885, f2=93.137708, e2=94.268385; g1=94.387760, h1=91.729583, h2=91.983489, g2=94.917708. Delta=2.5221875 ms, 2.672374%; 392/400 cross-arm pairs B faster (descriptive, not independent hypothesis tests). T1 no visible pooled P50/P95 regression in these samples; not all decode contexts. A/B sample ranges overlap. COPY4 retain; no reason to retune chunk=128 now; 512 and GROUP8 rejected as reported. Neither thermal state nor actual Q6/BIMC clock is captured. Candidate proof is measured workload, not a hard real-time limit or full model throughput.

### 2.1 Different operating points

| Milestone | ms | Evidence |
|---|---:|---|
| R2 historical | 1645.857 | prior review |
| R3 historical | 974.078 | prior review |
| R4 historical | 593.016 | prior review |
| R5 historical | 399.302 | prior review |
| R6 pre-fix | 262.957 | prior review; correctness issues |
| R6 post-P1 adaptive | 277.632 | R7 handoff, raw absent |
| Single-factor vote test adaptive -> TURBO | 277.011 -> 97.942 | REPORTED |
| TURBO RMS_CENTERED + RMS_HVX_SUM | 98.205 -> 94.435 | REPORTED |
| TURBO QK reuse/AV allocation/alias fixes | 95.373 -> 93.740 | REPORTED |
| TURBO COPY4 | 94.380026 -> 91.8578385 | VERIFIED-RAW |

R2 historical / R7 = 17.9174x, **combined software + power/clock policy**. Adaptive post-fix / R7 = 3.0224x, not pure code speedup. Vote comparison 2.828x. Preserve two baseline families, do not attribute vote delta to HMX utilization. No whole-model throughput from single block. Full call includes RPC/staging/commit, not model load, reset, push/pull or additional KV readback (per runner description).

### 2.2 Independent producer diagnostic

Data: `build/project-producer-20261218/dcopy4/prefill/raw/{profile,steps}.tsv`, rep1..5, L=0, 19.2MHz. Host wall P50 92.534271 ms. No-profile and diagnostic not interchangeable. `QKV_BIAS_WORK` = producer wall; `ROPE_WORK` = join tail, not full requant work.

| Stage | independent P50 ms |
|---|---:|
| PROJECT | 25.948177 |
| SWIGLU | 13.041302 |
| PREP (RMS) | 11.565156 |
| MIDDLE | 8.528906 |
| QK_WORK | 7.686719 |
| SOFTMAX_WORK | 6.861927 |
| BIAS_ROPE | 6.586667 |
| AV_WORK | 4.161615 |
| COMMIT | 3.238646 |
| KV_CONVERT | 0.927656 |
| ATTENTION (QKV bias path) | 0.716510 |

| Projection nested | p50 ms |
|---|---:|
| QKV_BIAS_WORK | 25.206458 |
| ROPE_WORK | 0.688021 |
| PROJ_ACT_PACK | 4.088698 |
| PROJ_WEIGHT_COPY | 11.684115 |
| PROJ_HMX_MM | 5.397604 |
| PROJ_READBACK | 1.671406 |
| PROJ_MERGE | 1.776823 |

 Weight copy about 46% of independent producer median (ratio of medians, not per-call occupancy). The HMX MM API + clear and readback may include submission and synchronization; no hardware PMU measured. Five stages nested, not additional wall. Do not sum independent P50s as complete P50. `ROPE_SWAP_WORK`/`ROPE_SIGN_MUL_WORK` may be reused for QK sub-phases; inspect source rather than interpret by labels.

### 2.3 Memory and stack

Memory trace: `build/t512-r7-memtrace-run-20261218/prefill/raw/memory-stages.tsv`: 192 data rows = 6 reps x 8 tiles x 4 stages. Rep1 logical movement (MiB):

| Stage | activation_write | weight_write | readback |
|---|---:|---:|---:|
| QK | 0.875 | 0.28125 | 15.75 |
| score | 0 | 0 | 0 |
| softmax | 0 | 0 | 0 |
| AV | 3.9375 | 1.96875 | 3.5 |

Total measured logical counters 26.3125 MiB. Zero means no instrumentation, not zero traffic. QK K group reuse reduces copied K from 1.96875 to 0.28125 MiB vs reported old path, 85.714% reduction; source verifies copy outside 7-head loop. VTCM/DDR bus transactions not measured. Memory trace Host P50 94.046406 ms; profile PREP 11.6781, PROJECT 25.5942, QK 7.5481, SWIGLU 13.2918, AV 4.1707 ms. Not a baseline replacement.

Executed bundled `tools/common/stack_audit.py` against matched disassembly; actual reproduced outputs:

| Build | main /8192 | remaining | worker /4096 | remaining |
|---|---:|---:|---:|---:|
| no-profile copy4 | 5936 | 2256 | 3304 | 792 |
| memory trace | 7200 | 992 | 3304 | 792 |

Main deepest path: skel invoke -> run -> fixed_block_run -> fixed_prefill_run -> fixed_prefill_hmx_av_panel -> hmx_av -> av_backend -> hexkl_micro_hmx_rm_to_wh_i8 -> _HAP_debug_v2 -> `vsnprintf@plt (external)`. Worker: fixed_worker_main -> run_part -> fixed_prefill_rms_part(3088) -> fixed_rmsnorm -> `sqrt@plt (external)`. Script explicitly assigns 0 to unknown external functions; this is a linked-image direct-call subtotal, NOT a proven full-runtime upper bound. Do not label actual stack safety PASS on this alone. See R7-P1-04.

## 3. R6 and R5 carry-over disposition

| Old ID | R7 state | Evidence |
|---|---|---|
| R6-P1-01 shared pointer race | CLOSED-STATIC; concurrency validation REPORTED | fixed_prefill.c:815-840 first publication writes blocks, subsequent publication validates unchanged; release/acquire worker 843-874; join 891-898. TSan absent. |
| R6-P1-02 wrong exact root | CLOSED-STATIC for reported bug; proof PARTIAL | fixed_prefill.c:384-402,616-637 now recomputes original sequential binary64 root once on rejection. Preserve mutation. New centered fast domain issue R7-P1-01. |
| R6-P1-03 pre-saturation probability sum | CLOSED-STATIC for generated table contract | fixed_prefill_softmax.c:49-63 clamps FIRST_WEIGHT case before pack and sum; 236-274 tail same. Tests REPORTED. |
| R6-P1-04 pipeline failure / formal gate | PARTIAL | fixed_project.c:383-450 guards pool API; publish/join observed; parent destruction busy return unchecked. See R7-P1-02 and -04. |
| R6-P2-01 stack | IMPROVED-REPRO | 8040 historical -> 7200 static trace. External frames not bounded. |
| R6-P2-02 producer | RETAIN COPY4 | independent ABBA. |
| R6-P2-03 RMS/SwiGLU | PARTIAL | RMS centered retained on reported ABBA; proof domain and counters still open. |
| R6-P2-04 QK group reuse | CLOSED-STATIC + RAW | hmx.c:2625-2731, one weight copy per group. |
| R6-P2-05 softmax panel validation / alias | IMPROVED-STATIC | softmax.c:177-184 validates bounds; paired scalar writes use memcpy. Generated table invariant still worth making explicit. |
| R6-P2-06 AV allocation / commit | PARTIAL | hmx.c:930-937 allocate persistent matrix/packed/stage; 2180-2197 optional non-panel activation allocation remains. commit unchanged. |
| R5-P2-01 old Stage buffer | CLOSED-STATIC | fixed_prefill.c:64-65,172-173,220-221 excludes NO_STAGE; fixed_prefill_kernels.c:61-64 requires parallel. |
| R5-P2-02 projection stats | PARTIAL | fixed_prefill_soa.h:183 disables blocked branch when stats on; parallel rows prohibits old global stats. Need per-worker stats that preserve actual path. Do not revisit rare whole-vector fallback without evidence. |

## 4. P1 findings — required before production promotion

### R7-P1-01 — RMS_CENTERED fast path proof domain does not exclude intermediate overflow

**OPEN / VERIFIED-STATIC + REPRO-HOST + MODEL; actual HVX mismatch UNVERIFIED.** New RMS centered contract is important. The specific R6 wrong-root issue is corrected; do not undo it. Current proof document assumes normal arithmetic in qf32 model but source only checks in.scale range and finite/normal gamma_f, bias_f (`fixed_prefill.c:372-380`), normal row_scale (`501-505`), finite root. First multiplication at `523-525` / `546-548` computes `centered_code * row_scale` in qf32 and converts to sf before multiplying by gamma. Normal operands do not guarantee representable intermediates. Proof of relative error in a non-overflow domain cannot be extended to saturated or nonfinite intermediate values. A subsequent small normal gamma may hide loss; `M_hat` computed from already-corrupted product cannot certify its own error.

Independent Host probe `r7_rms_domain_probe.c` uses actual `fixed_rmsnorm` from archive and an explicitly illustrative saturated-binary32 intermediate model (NOT V73 emulator):

```text
n=896, all x=65535, in.scale=1, in.offset=0,
out.scale=1e-40, out.offset=-30000, gamma=1.001e-37, bias=0, epsilon=1e-6
oracle=31001 row_scale=1.52590222e+35 gamma_f=1.00099996e-37 normal=1
wide_first=1.0000000222255842e+40 FLT_MAX=3.40282347e+38
SATURATED_FLOAT_MODEL est=34.0622597 err=0.000292867073 frac=0.0622596741 accept=1 code=30034 mismatch=1
```

All current RMS eligibility checks accept the input parameter domain (normal row_scale/gamma_f, zero bias_f). `wide_first` is ~29.4x FLT_MAX. Actual Qfloat conversion behavior may instead generate a nonfinite result/reject; the model does not establish actual V73 false accept. This is a concrete proof-domain counterexample, not a confirmed model/target mismatch. Host command from archive root:

```bash
cc -O2 -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections \
  -Isrc/fixed/dsp /path/to/r7_rms_domain_probe.c src/fixed/dsp/fixed_kernels.c \
  -Wl,--gc-sections -lm -o /tmp/r7_rms_domain_probe
/tmp/r7_rms_domain_probe
```

Required change: bound first multiply `max_abs_centered * abs(row_scale)` with headroom for qf32/IEEE conversion, then second multiply, add, magnitude and predicate arithmetic. Reject row or lane conservatively when overflow/non-normal intermediate cannot be proven safe. Check underflow-to-zero of prepared gamma/bias and intermediate operations (derive absolute bound or reject). Do not blindly add a post-compute `isfinite` check; saturation may hide overflow. Use per-row/prepare static bounds with actual scale/gamma ranges; if intentionally model-specific, validate declared domain at Create and document it. Centered transformation `floor(x+K)=floor(x)+K` is real arithmetic only; include original binary64 offset addition rounding, qf32 conversion and negative integer boundary (trunc then subtract 1). Keep lazy exact root and original rounding order. Explicitly review `INPUT_DYNAMIC_GUARD` intermediate-domain assumptions too, not claim this RMS example proves input encoder mismatch.

Acceptance: add above input, gamma/bias cancellation, extreme scale/row_scale and subnormal, exact negative integers, saturation near both thresholds, centered/non-centered across both signs, zero input, real model corpus. V73 SIM + real device compare with unchanged Oracle, count false accepts; out-of-domain rows must reject or prove equivalence. Preserve R6 root mutation. Revise proof with per-operation bounds and exact PRM/SDK semantics. If actual V73 rejects, record outcome and still enforce/prove domain. ABBA after correction, not before.

### R7-P1-02 — pool busy guard is not propagated to parent/session ownership

**OPEN / VERIFIED-STATIC; conditional lifecycle hazard, not a reproduced concurrent failure.** `fixed_project.c:288-293` returns -1 on `bg_active`; `fixed_prefill.c:158-163` ignores that result and continues to unlock/free HMX, then frees buffers/context. `fixed_block.c:430-441` destroys prefill/projector and other state; `service_fixed.c:117-127` destroys block then session. Public `run`, `truncate`, `read_kv`, `write_kv`, `close` (`service_fixed.c:148-219`) have no visible session mutex or owner gate. With one external serialized caller, internal run joins before return and this path is safe. If FastRPC/client permits same-handle close or state mutation overlapping a run, a busy return at pool level does not prevent upper layers freeing live buffers. `bg_active` itself is not an atomic cross-caller lock. Current code does not establish such an external guarantee.

Required: choose explicit single-owner RPC/session contract enforced by client/service, or a synchronized state machine (RUNNING/CLOSING, drain or busy rejection). A failed busy destroy MUST NOT free child-owned memory or session. Make parent destruction propagate status or require proven quiescence before destruction; ensure no new submissions during close. Multi-session isolation of global profiling buffers also requires explicit policy. Do not lock per element or serialize producer/consumer. Do not assert external FastRPC serialization without documented SDK or tests.

Acceptance: same-session overlapping run/close/truncate/write_kv/read_kv, multiple independent sessions, busy destroy, worker/producer failure, repeated retry and subsequent destroy, no UAF/leaks/partial commit. Test with Host pthread/ASan and TSan if supported, QuRT SIM and real RPC. If product contract intentionally forbids concurrent calls, enforce at service/client boundary and test negative calls. Retain existing release/acquire publication and monotonic validation.

### R7-P1-03 — TURBO power-vote lifetime, failure cleanup and operating-point evidence

**OPEN / VERIFIED-STATIC + REPORTED operating point.** New performance policy in `src/fixed/rpc/service_fixed.c:42-75,117-145`: DCVS disabled and core/bus target/min/max set to requested corner; `performance_vote=1` set before HAP call; cleanup resets and destroys power context. Load creates block first, then sets vote. Close currently calls `fixed_block_destroy` before `performance_vote_end`; handoff says reverse release order. Actual order is not LIFO for CORNER path. Do NOT change order without reviewing SDK requirements (HMX power and session DCVS use different context pointers). More importantly `performance_vote_end()` clears flag unconditionally, even if both reset and destroy fail, and caller frees session. On load failure cleanup, retry can use same session with cleared flag and uncertain vote state. Cannot prove whether resource persists after failures without HAP semantics; static state-loss risk is established, not measured leaked power.

Required: define explicit vote state (none/active/cleanup failed/closed), collect reset and destroy return codes separately, handle partial failure deterministically; do not silently mark released when cleanup cannot be established. Document SDK-supported teardown order for `HAP_power_set_HMX`, compute resource, DCVS vote, and session memory. Distinguish `AEE_EUNSUPPORTEDAPI` tolerated destroy with confirmed reset vs unsupported release. Avoid global state changes. Verify repeated load failure/retry and close with mocks before device. Gate TURBO opt-in; keep adaptive configuration. Document requested corners vs actual Q6/BIMC/HMX clocks, thermal and power policy. Add stable run and repeated open/close thermals/energy and clock trace. Do not imply turbo fixed clocks or use frequency ratios as hardware utilization.

Acceptance: injectable HAP_power_set/reset/destroy errors, begin/close order, load failure, repeated close/retry contract, multi-session votes, no resource leak or stale vote after supported cleanup, observed frequency/thermal logs. Confirm target SKU/firmware and approved performance policy. Keep 91.858 as advisory experimental baseline until qualified. Earlier adaptive 277.632 and current turbo 91.858 are separate regimes.

### R7-P1-04 — full production gates and real stack headroom

**BLOCKED / PARTIAL.** Exactness 900/900 and mutation tests reported, not raw-replayed here. Final QNN dumps absent, short/long fixture `hidden_short.f32` missing, TSan not run, actual frequency not sampled, binary/QAIC generated sources missing. Reproduced linked-image stack subtotal main 5936/7200 and worker3304; `stack_audit.py:42-46` external=0, `vsnprintf`, `sqrt` unbounded. Therefore static remainder 992/792 B is not guaranteed runtime headroom. New qf32 fallback or logging can eat it.

Required: include exact full artifact/identity/logs/reference output bytes and test scripts (or reproducible secure repo references), run complete short/long including reset/truncate/write KV/position boundaries, compare all 17 declared intermediate QNN dumps with shape/encoding/layout, and report final hidden/K/V independently. Do not conflate exact to independent CPU with QNN bit-exact. Capture actual device high-water with supported stack instrumentation including external frames, worst fault and diagnostics, aligned stack bases, no-profile/profile/memory trace. Keep project minimum margin (e.g. 512 B only if agreed; not universal SDK guarantee). If external stack cannot be bounded, qualify by explicit policy + high-water, or increase budget after resource review. Test concurrent correctness and formal production gates; do not mark PASS solely because static chain fits.

## 5. P2 optimization backlog — same TURBO operating point

### R7-P2-01 — Producer weight traffic / synchronous copy overlap (highest architectural priority)

Evidence: `fixed_prefill_hmx.c:1229-1278` COPY4 loads 4 vectors then writes 4; K-loop and readback unchanged. 11.684 ms copy vs 25.206 ms producer in diagnostic. Group=4 repeated static packed weight logical copy estimate ~38.9375 MiB/T512 (QKV/O 14 MiB, FFN 24.9375 MiB; derives fixed sizes and grouping, not measured DDR bytes). COPY4 gain independently established; chunk=256 retain. Prior L2 prefetch, group8, 512 chunk reported rejected. Do not repeat without new evidence. Instrument per-op/tile weights, source cache and actual completion, consumer backlog, producer spin/idle, Q6/HVX resource contention. Separate copy/readback API from hardware busy. Experiment small independent choices COPY2/4/8 or smaller prepacked panel resident strategy, only with valid alignment and tail. Larger DMA project is optional, first prove SDK async completion, VTCM bank/space and double buffering lifetime, no overwrite until HMX done, producer/consumer overlap retained. Use actual allocated VTCM capacity. Keep 4-worker configuration (main producer + 3 helpers during pipeline); do not revert to single-thread fused epilogue. Budget not promise: try save 2-5 ms copy path under same vote before large redesign.

### R7-P2-02 — SwiGLU exact LUT locality + guard instrumentation

Evidence: `fixed_prefill_kernels.c:1068-1184`, 13.041 ms. SiLU lookup loop still scalar (`table[g[lane]]`, 4 lookups/iteration), then full HVX arithmetic; not a pseudo-vector kernel. Exact full table 65536*2=128KiB; 512*4864=2,490,368 output elements. Use code histogram and cache counters; split timing lookup vs multiplication vs fallback, then test precomputed exact compact lookup/range specialization, supported gather strategy (not assume arbitrary 16-bit gather), cold fallback. No replacing SiLU with approximation in exact route. Preserve intermediate quantization and Q32 round. Verify per-lane boundary, target disasm and register pressure. A 2-4 ms isolated gain is a research budget, not prediction.

### R7-P2-03 — RMS guard and fallback diagnostics / stack

11.565 ms PREP, worker largest frame 3088 B. First close R7-P1-01. Measure per-row exact_root recompute, accepted/invalid lanes, actually necessary fallback, vector reject, out-of-domain rows, fallback cycles. Per-worker local counters aggregated after join; diagnostics not performance candidate. Keep normal exact fallback, do not tune margin without proof. Examine target spills and separate cold helper; maintain safe stack. Hoist invariant validation to prepare if ownership immutable. Rebenchmark centered vs old guard only after proof.

### R7-P2-04 — AV group weight residency (transfer opportunity)

QK group copy now 0.28125 MiB, AV weight still 1.96875 MiB. `fixed_prefill_hmx.c:2235-2301` group packed panel reused in ordinary memory, but `run_attention_tile:1544-1567` recopy for every Q head and output tile. Explore once-per-group copy to distinct VTCM offsets for both output tiles, pass weight offset into compute; preserve HMX clear/readback ordering, panel incremental layout, completion, activation region and locks. At max width 512, both packed V tiles together 512*64=32768 B. Ideal logical copy 1.96875/7=0.28125 MiB; upper potential savings 1.6875 MiB, not measured ms. AV total only 4.16 ms and pack ~0.99 ms, so prioritize correctness/low effort; no need for a large AV redesign. Verify group/head/tile ordering, partial failure, retry and capacity. Preallocation currently tied to QK_WORKSPACE_OPT and still mallocs activation when `!panel`; scope as general-path improvement, not candidate steady-state allocation. Rename/decouple workspace option later if warranted.

### R7-P2-05 — Softmax / QK lookup and metadata proof

QK 7.687 ms and Softmax 6.862 ms. QK consumer `fixed_prefill_hmx.c:2494-2547` performs scalar indexed LUT reads and checks all lanes including invalid causal tail before fallback; consider mask valid lanes and preserve no reads of undefined tail (producer writes complete vector for each visible tile). Optimize exact table footprint/packing, not approximate probabilities. Softmax generated table `fixed_prefill_softmax.c:11-26` ensures weights <=32768, nonincreasing; public helpers check table[0] and final sentinel but do not independently validate all entries. State generated, immutable table invariant, validate once at prepare or use safe generic implementation for external arbitrary tables; current proof is only generated-table domain. Do not do full table scan per row. Fused panel sum must equal stored U16 sum; tail padding zero, first/head/row bounds. Report max error and counter misses, maintain causal mask and exact saturation. QK full blocks buffer 14*64*512*4=1.75 MiB; do not shrink to ring without ownership/backpressure and failure proof. Consider bounded ring only after measuring critical path and occupancy.

### R7-P2-06 — Commit, diagnostics and resource budgets

COMMIT 3.239 ms; `fixed_prefill.c:1350-1353` copies internal hidden/K/V to caller-owned stage; `fixed_block.c:922-951` commits keys, values, re-encodes stateful cache and hidden output. First distinguish first internal commit vs final public commit and KV narrow/sum. Move directly into private block stage or reuse staging allocation only if no user-visible mutation on failure; preserve distinct prefill/stateful encodings. Record actual memory writes not theoretical bus bandwidth. Do not remove KV conversion just because logical layout same. Remove redundant copies only with failure injection; measure whole call. Keep stack and power diagnostics separate from performance. Add per-worker stats to actual blocked/pipeline path rather than compile with `FIXED_PREFILL_PROJECT_STATS` which disables blocked branch and is incompatible with parallel rows; counters per worker with no races; use exact flag identity to label data.

## 6. Suggested experiment sequencing and quality gates

1. Freeze immutable R7 candidate and preserve original artifacts. Close P1-01 numerical eligibility + proof; P1-02 session ownership; P1-03 vote lifetime; P1-04 formal gates. May run isolated P2 experiments while external QNN fixtures blocked, but no default promotion.
2. Re-establish corrected TURBO and adaptive baselines; record actual operating point, temperature, full distributions, flags, device and inputs. Retain original R7 91.8578385 as historical engineering candidate, not mandatory exact corrected P50.
3. COPY4 producer profiling + SwiGLU split diagnostics, then independent ABBA. Avoid known rejected chunk/group/prefetch repeats. Use one flag per experiment; measure both T512 and T1 short/long, not next-only extrapolation.
4. RMS diagnostics and proof-driven improvement; AV group residency as low-cost candidate; QK/Softmax and Commit after actual measurements.
5. Exploratory 80ms budget: 3ms projection + 3ms SwiGLU + 2ms RMS + 2ms attention + 2ms other = 12ms hypothetical; 91.858-12=79.858 ms. These are engineering targets, not additive independent P50 predictions. Do not change power modes to meet the target without clearly labeling a different baseline.

### Definition of done

- [ ] P1 findings closed with source, reproducible tests and limitations, no new P0/P1.
- [ ] R6 projection race, exact root and probability saturation regression + mutations retained.
- [ ] RMS extreme row_scale/gamma test on actual V73, false accepts zero over tested domain; analytical proof covers admissible domain.
- [ ] RPC serialization/lifecycle enforced, producer & consumer failures joined before free, KV length and all output transactional; test repeat after failure.
- [ ] Vote cleanup tested incl failure, actual clock/thermal captured, default power policy explicit.
- [ ] All repository and generated build sources / ELF / SDK dependencies and input reference hashes available to replay; per-arm identity, original timestamps and raw byte comparisons.
- [ ] Host/target compile; full fixed unit/mutation suite; TSan or clearly BLOCKED with reason (not substitute PASS).
- [ ] Complete short/long decode and T512->T1, reset/truncate/write KV, 17-node QNN dump gate; independently qualified exactness.
- [ ] Linked-image static audit + device high-water for all relevant variants and error paths; external stack accounted for or bounded/qualified.
- [ ] Same operating-point no-profile ABBA; p50/p95/min/max and all samples; no regression in required scenarios; decision RETAIN/REJECT/DEFER. Independent columns not summed.
- [ ] Production defaults unchanged until formal approval.

## 7. Agent handoff template

```text
Finding ID / status: OPEN | FIXED | VERIFIED | BLOCKED | DEFER
Evidence level: VERIFIED-STATIC | VERIFIED-RAW | REPRO-HOST | MODEL | REPORTED ...
Source commit / dirty diff / hashes:
Root cause / exact failing case:
Change and ownership / numerical domain:
Test command, raw log, expected/actual, mutation result:
Device, SDK, flags, power request + measured clocks, thermal:
Baseline / candidate ABBA samples (same operating point):
Full graph and short/long correctness:
Static stack + high-water, VTCM/DDR allocation:
Unverified items / decision / rollback:
```

## 8. Reproduction commands and review limitations

Actual commands executed: archive extraction; sha256sum and per-file SHA-256 Python loop; csv.DictReader with delimiter tab, filter rep>0, statistics.median and nearest-rank; memory counter sum for rep1; four stack-audit invocations; compile/run `r7_rms_domain_probe.c` against actual scalar code. No target executable or simulator run, no external SDK headers available, no production edits. This review identifies one new numerical proof-domain gap, one conditional lifecycle issue and vote-state/acceptance gaps, not a verified defect in actual R7 model output. Do not report synthetic saturation model as V73 mismatch. Re-run all acceptance checks on the corrected build.

Stack audit reproduction:

```bash
python3 tools/common/stack_audit.py build/project-producer-20261218/copy4/disassembly.txt
python3 tools/common/stack_audit.py build/project-producer-20261218/copy4/disassembly.txt fixed_worker_main 4096
python3 tools/common/stack_audit.py build/t512-r7-memtrace-20261218/disassembly.txt
python3 tools/common/stack_audit.py build/t512-r7-memtrace-20261218/disassembly.txt fixed_worker_main 4096
```

Primary evidence: `docs/fixed/review/R7_HANDOFF_20261218.md`, `docs/fixed/evidence/t512-r6-rms-guard-proof-20261218.md`, `t512-r6-backlog-closure-20261218.md`, `t512-project-producer-copy4-20261218.md`; archived identity, source and raw files specified above. Line numbers refer to R7 bundle, not earlier uploaded versions.
