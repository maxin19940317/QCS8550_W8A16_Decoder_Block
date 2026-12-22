# SM8550 W8A16 Decoder — Code Review R2

- Date: 2026-12-18
- Target: SM8550 / Hexagon V73 / HTP; T512 prefill and single-token decode compatibility
- Review status: **CHANGES REQUIRED**
- Scope: read-only review; no production source changes
- Applicable skills: `sm8550-npu-development`, `npu-code-reviewer`, `quantization-engineer`, `hvx-kernel-engineer`, `hmx-kernel-engineer`, `npu-performance-engineer`, `vtcm-memory-planner`

## 0. Agent execution contract

Read repository `AGENTS.md` and the applicable Skill files before changing code. Treat this report as a set of evidence-backed findings, not as authorization to rewrite the entire runtime. Reopen the current repository sources and verify line anchors, build flags and call sites; the repository may have changed since this snapshot. Resolve P1 findings first, then establish the new performance baseline before choosing P2 optimizations. Preserve the Scalar Oracle, quantization boundaries, failure atomicity, existing public interfaces and both prefill/decode behavior unless an explicit API migration is approved. Never weaken tests or rounding guards to obtain a performance result. Separate diagnostic builds from timing builds. Do not claim QNN bit-exactness or target speedup without the relevant device evidence.

Finding status: `OPEN`, `FIXED`, `NOT_APPLICABLE` (requires evidence), `BLOCKED`. Test status: `PASS`, `FAIL`, `NOT RUN`, `UNVERIFIED`. Severity: P1 = correctness/compatibility or acceptance blocker; P2 = optimization or maintainability opportunity, not necessarily a measured regression.

## 1. Scope and baseline

Reviewed latest uploads: `fixed_prefill.c/.h`, `fixed_prefill_hmx.c/.h`, `fixed_prefill_kernels.c/.h`, `fixed_prefill_soa.h`. Uploaded revisions carry `(1)` in their filenames; paths and line anchors below use canonical repository names. Cross-version dependency: previous `fixed_project.c`, `fixed_kernels.c`, and existing `fixed_profile.h`. These dependencies were not supplied as new revisions; verify whether they have changed in the current tree.

### 1.1 Main changes

| Area | Previous | Latest | Assessment |
|---|---|---|---|
| Projection | INT64 raw sum | INT32 partial blocks | Valid mathematical reduction |
| Requantization | AoS / scalar lane preparation | SoA / HVX arithmetic and guard | Strong direction; device verification required |
| QKV, Gate/Up | Independent packing | Scoped activation residency | Reuse design is sound for immutable input |
| AV | Generic correction | ZP0 specialization | Valid if probability offset is zero |
| VTCM | Inline offsets | Checked planner | Better observability, not inherently lower capacity |
| RMSNorm / RoPE | Existing scalar-heavy paths | RMS call unchanged; RoPE not substantially changed | Do not assume probe gains integrated |

### 1.2 Historical performance baseline (not current revision)

T512, L=0, 19.2 MHz timer. Full independent profile p50/min/max: **1645.857 / 1621.920 / 1667.636 ms**. Stage p50 from rep1–5:

| Field | p50 ms |
|---|---:|
| PREP (RMS) | 257.759 |
| PROJECT | 356.234 |
| QKV_BIAS_WORK (projection HMX path) | 63.988 |
| ROPE_WORK (projection requantization) | 293.505 |
| BIAS_ROPE | 288.852 |
| MIDDLE | 192.888 |
| QK_WORK | 140.384 |
| AV_WORK | 107.422 |
| SWIGLU | 93.475 |

Nested fields are not additive. Independent column p50 values cannot be summed into a full-call p50. Use complete measured invocation latency, and compute any legitimate joint stage statistic within each repetition before aggregating. HMX API timing is not hardware busy time. QNN trace time unit remains unverified; no absolute QNN speed ratio is asserted.

## 2. P1 — must resolve before production acceptance

### P1-01 — Blocks32 breaks the legacy HMX projection API (conditional functional regression)

- Status: OPEN; confirmed in uploaded backend, end-to-end impact conditional on caller/build.
- Evidence: `fixed_prefill_hmx.c:909–919`, `fixed_prefill_hmx_project()` returns `-1` under `DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32`. The earlier `fixed_project.c:378–402`, `fixed_project_run` HMX branch (locate by `fixed_prefill_hmx_project(p->hmx, ...)`) invokes that API for `rows=1` and maps failure to `DECODER_BLOCK_RESOURCE`.
- Trigger: Blocks32 enabled and single-token HMX projection enabled (previous `DECODER_BLOCK_FIXED_HMX_PROJ` / `FIXED_PROJECTOR_HMX` path). Check actual current flags and callers.
- Risk: prefill succeeds but the following decode fails. Restoring the legacy raw API without changing buffer allocation can write INT64 into INT32-sized storage.
- Required change: preserve both result contracts using safely sized storage, or migrate the decode caller to an explicit Blocks32 interface with equivalent numerical semantics. If unsupported intentionally, reject the configuration at compile time and document why. Do not reconstruct a supposedly exact raw product from `partial << 8`: low bits were discarded.
- Acceptance:
  - [ ] Inspect all `fixed_prefill_hmx_project` call sites and relevant feature flags.
  - [ ] Host Fake and real target expose identical supported/unsupported API behavior.
  - [ ] T512 prefill followed by T1 decode succeeds on every supported build variant, or unsupported combinations fail at build time.
  - [ ] Exact code comparison for projection and next-token output against prior Oracle; no out-of-bounds write or resource leak.

### P1-02 — Fake and real HMX contracts diverge

- Status: OPEN; confirmed by source.
- Evidence: `fixed_prefill_hmx.c:435–516` Fake Blocks32 computes raw INT64 sums and then shifts; its legacy API remains available. Real backend at `909–919`, `975–1046` rejects legacy API in Blocks32 mode and merges Lo/Hi directly. `FIXED_PREFILL_HMX_SWAP_PLANES` is handled by Fake but not new real `merge_row_blocks()`. `fixed_prefill_kernels.c:416–456` new scalar Blocks32 path does not reproduce `FIXED_PREFILL_MUTATION == 1` (raw product + correction mutant).
- Risk: host tests may pass even when device API or plane ordering regresses. Mutation coverage becomes misleading.
- Required change: align observable API semantics, keep Fake raw computation as a private reference helper if useful; document Fake limits. Add actual device tests for physical packing, lane order, readback, and residency. Implement meaningful mutation coverage for new representation or explicitly reject unsupported mutation/variant combinations. The raw-product mutation cannot generally be reconstructed after dropping low bits.
- Acceptance:
  - [ ] Fake vs real API capability matrix consistent.
  - [ ] Asymmetric low/high-byte patterns and signed weights reveal a plane swap; device output compared against independent raw sum then shift.
  - [ ] Test invalid inputs, failure injection, unlock/retry, and resource cleanup.
  - [ ] Each supported mutation fails the intended test; unsupported combinations are explicit, not silent.

### P1-03 — Blocks32 / SoA paths lack meaningful fallback counters

- Status: OPEN; confirmed by source.
- Evidence: `fixed_prefill_kernels.c:416–456`, `fixed_prefill_soa.h:74–127`: new paths do not update existing `FIXED_PREFILL_PROJECT_STATS` counters as old `project_calculate()` does.
- Risk: can't distinguish fast-path success, whole-vector rejection, integer fallback, and exact double fallback; misleading zero counts.
- Required change: diagnostic counters must be per worker or otherwise race-free; aggregate after work completion. Keep performance build free of instrumentation overhead. If unsupported, reject incompatible stats/parallel build combinations rather than emitting misleading zero values.

Suggested schema:

```c
struct project_requant_stats {
    uint64_t total_codes;
    uint64_t vector_blocks;
    uint64_t vector_all_good;
    uint64_t vector_with_fallback;
    uint64_t invalid_lanes;
    uint64_t scalar_executed_lanes;
    uint64_t exact_double_fallbacks;
};
```

- Acceptance:
  - [ ] `vector_all_good + vector_with_fallback == vector_blocks`.
  - [ ] `invalid_lanes <= scalar_executed_lanes <= total_codes` for aligned whole-vector path (account separately for unaligned/tail routes).
  - [ ] Exact fallback is counted separately from scalar integer recomputation.
  - [ ] Aggregate counts reconcile with expected T512 projection elements (6,488,064 for a complete block).
  - [ ] Inject all-good, one-bad-lane, all-bad and alignment fallback cases; verify counters and output.

## 3. P2 — performance and design improvements

### P2-01 — Whole-vector fallback amplification

Evidence: `fixed_prefill_soa.h:106–123`. OR reduction over the bad predicate followed by scalar recomputation of all 32 lanes. One invalid lane discards 31 valid results. For independent lane rejects with probability p, vector rejection = `1 - (1-p)^32`. At p=1%, this is 27.50%; real distributions may be correlated. No actual Projection reject rate is available.

Action: implement P1-03 first. Measure vector rejection and scalar cost; only then decide whether to retain whole-vector fallback or implement lane-level patching. If implementing lane-level, keep vector results for valid lanes and repair invalid lanes using the exact oracle/validated scalar integer path. Do not relax the guard without proof.

Acceptance: adversarial lane positions 0, 15, 16, 31; all-good/all-bad/mixed vectors; zero mismatch; compare full-operator latency and fallback counts under equivalent builds.

### P2-02 — Blocks32 still materializes an intermediate tensor and stage copy

Evidence: `fixed_prefill_hmx.c:1039–1045`, `fixed_prefill_soa.h:126`. Complete partial block buffer and U16 stage are still written/read. For T512, 6,488,064 projection output elements produce 49.5 MiB raw INT64 or 24.75 MiB INT32 partials cumulatively; read+write reduction is 49.5 MiB of logical traffic. U16 stage copy adds 24.75 MiB of logical read+write traffic. These are not physical DDR bandwidth or peak allocation measurements.

Action: after measuring current candidate, explore tile-local HMX readback → HVX merge → correction → requant → U16 output. Prefer a new internal kernel contract that allows partial internal outputs on failure while preserving public transactional commit. Do not merely remove memcpy from the existing transactional API. Do not resurrect the old scalar `PROJ_DIRECT` as a supposed vector epilogue.

Acceptance: exact output, failure injection at tile boundaries, externally visible output and KV state unchanged on failed full call, independently measured traffic/workspace/latency improvements.

### P2-03 — Activation residency needs explicit ownership and invalidation contract

Evidence: `fixed_prefill_hmx.c:961–1017`, `fixed_prefill.c:499–506,672–678`. Cache key uses pointer, width, rows within `projection_begin/end`. Current QKV/Gate-Up immutable inputs make reuse valid. Future in-place changes or another VTCM consumer could make cached data stale.

Static estimate: activation packing of 10 MiB → 7.375 MiB cumulative per T512 block (26.25% reduction, assuming current full-size tile shapes and reuse). This is not measured speedup.

Action: document scope, immutability, exclusive VTCM ownership and invalidation on failure/unlock; ensure intervening kernels cannot overwrite resident regions. If reuse expands to asynchronous graphs, use generation/ownership handles. For current synchronous design, avoid unnecessary framework complexity.

Acceptance: QKV and Gate/Up packing count reductions, repeated address with changed contents in a new scope repacks, failure/retry repacks, no alias or interleaving corruption. Test real device, not just Fake pack counters.

### P2-04 — VTCM planner is checked but not operator-aware

Evidence: `fixed_prefill_hmx.c:17–25,63–85`. Uses MAX_WIDTH=4864 and grouped stride `2*HI_AT`. Same effective extra workspace as old layout. With synthetic config_bytes=4096: Group1 798720 B, Group4 2666496 B, Group8 5156864 B (4.918 MiB). These are planner outputs, not actual hardware capacities or actual config size.

Gate/Up K=896 uses 112 KiB double-plane activation per 64 rows, Down K=4864 uses 608 KiB. Explore operator-specific group sizes or region reuse only when current profiling supports it. Query actual resource availability; earlier QNN trace VTCM counter peak is not total available capacity.

Acceptance: verify capacity/alignment, nonoverlap across async lifetimes, group 1/4/8 or supported alternatives, allocation-failure behavior, full-graph correctness and measured performance. No hard-coded assumed SM8550 VTCM capacity.

### P2-05 — AV ZP0 still has scalar checks and LUT lookup

Evidence: `fixed_prefill_hmx.c:1293–1365,1929–1945`. ZP0 specialization skips redundant column-sum correction and prefix allocation. `av_lut_row()` retains scalar INT64 per-lane range checks and scalar LUT lookup. `fixed_prefill_av_lut_code()` at 201–212 computes exact code on miss; caller recomputes it at 1352–1360.

Action: remove duplicate miss computation while preserving return/error semantics. If softmax/panel input proves `sum(P) <= 65536`, `pe.offset==0` and `ve.offset in [-255,0]`, then `abs(sum(P*(V+ve.offset))) <= 65536*255 = 16711680`; use row-level validation and vector merging for this specialization. Also prove intermediate raw plane merge/correction bounds. Keep generic checked route for arbitrary probabilities or nonzero offset; do not infer this bound merely from U16 storage. Consider preallocating AV/QK stage and packing workspace in Prepare.

Acceptance: zero mismatch for zero and nonzero probability offsets, all-masked handling, valid bounded rows, invalid oversized probability sums, LUT boundary hit/miss. Compare AV_REQUANT_WORK and full AV_WORK under same configuration.

## 4. Numerical contracts — immutable until explicitly revised

### 4.1 Blocks32

Use QNN-style `real = scale * (code + offset)`, `offset = -zero_point`. With U8×I8 plane dot products:

```text
P = P_lo + 256 * P_hi
partial = floor(P / 256) = P_hi + arithmetic_shift_right(P_lo, 8)
C = arithmetic_shift_right(sum(W) * input_offset + 127, 8)
B = partial + C
v = (B * 256) * multiplier
code = clamp_u16(floor(floor(v * 256 + 0.5) / 256 + 0.5) - output_offset)
```

The separate correction shift is intentional; do not replace with `(P + correction) >> 8`. For K<=4864 and signed I8 weights, `abs(plane) <= 4864*128*255 = 158760960`, `abs(partial) <= 159381120`, safe in signed INT32. Correction plus partial needs its own bound; do not conflate it with the partial bound. Target arithmetic right shift and exact binary64 Oracle behavior must be preserved.

### 4.2 SoA HVX Q40

Evidence: `fixed_prefill_soa.h:20–45,74–123`, `fixed_prefill_kernels.h:26–43`.

```text
M = floor(multiplier * 2^40)
M = m0 + (m1 << 16) + (m2 << 32)
product = B * M
shifted = product + 0x80800000
remainder = shifted modulo 2^32
error = abs(B) + 4096
fast path only if multiplier valid, -2^22 < B < 2^22,
  remainder > error and 2^32 - remainder > error
result = clamp_u16(arithmetic_shift_right(shifted,32) - output_offset)
```

Preserve actual scalar guards and exact fallback. Mathematical decomposition and carry reconstruction were reviewed and previously tested in a host model; actual V73 vector pair ordering, signedness, pack layout and predicate semantics require target tests. Include M=0, M=2^40, 16/32-bit multiplier boundaries, signed B bounds, rounding edges, saturation, nonuniform lane patterns. Check `__HVX__`, 128B vector width and address/stride alignment.

### 4.3 RMSNorm

`fixed_prefill.c:319–325` still calls `fixed_rmsnorm()`. New implementation of `fixed_kernels.c` was not supplied, so production integration of Guarded Reciprocal cannot be established.

Prior probe: exact=50528, unguarded reciprocal=50527, guarded=50528, fallback=1. Per run RMS1 fallback=22943/458752; RMS2=17347/458752; total=40290/917504 (~4.39%); observed mismatch=0. Preserve boundary regression. Probe precision is against tested control, not a universal proof or QNN parity. Verify probe timing scopes before inferring whole-operator speedup. Keep exact, guarded, and HVX variants independently benchmarkable.

## 5. Test evidence and limitations

The preceding R2 review reported these host-side tests; this Markdown export does not rerun them or contain original harness/log artifacts. Reproduce in the repository before treating them as merge evidence.

| Test | Previously reported result | Scope |
|---|---|---|
| Scalar Blocks32 differential | 0/1,048,576 mismatches | Host, sampled |
| SoA wide integer mathematical model | 0/1,000,000 mismatches | Host model, not actual HVX |
| AV ZP0 vs generic Fake | 0/114,688 mismatches | Host Fake, offsets 0/-1000 |
| VTCM planner groups 1/4/8 | PASS | Synthetic config size |
| Complete project build | NOT RUN | Missing current dependency/build tree |
| Hexagon V73 build | NOT RUN | Target toolchain not established here |
| Actual HVX SoA + HMX residency | NOT RUN | Needs device |
| New full decoder profile/regression | NOT RUN | No new end-to-end profile |
| QNN bit-exact | UNVERIFIED | Requires actual matching QNN dumps |

No production source changes were made by this review. No actual speedup for this revision is established.

## 6. Required A/B experiment plan

Run after P1 fixes, keep all unrelated build flags, weights, inputs, clocks, warmup, thread count, group size and output contract constant.

| Variant | Change relative to previous variant | Primary measurement |
|---|---|---|
| A | Previous INT64 baseline | Full latency |
| B | Blocks32 + scalar requant, no residency | Projection + requant |
| C | B + SoA HVX | Requant + whole-vector reject ratio (diagnostic run) |
| D | C + residency | Packing count, projection wall time |
| E | D + AV ZP0 | AV wall time / requant |
| F | E + Guarded RMSNorm integration | RMS and full latency |

Current residency is tied to Blocks32, so add a narrowly scoped test switch or equivalent controlled experiment to isolate B/C/D. Do not silently change production defaults. Preserve actual build manifest. Report per-rep complete wall time, p50/min/max/p95 where sample count permits, independent stage stats, exact mismatch counts, memory and fallback metrics. Warmup rep0 excluded when matching the historical experiment. Use 19.2 MHz only when timer confirmed. If new variant has no speedup, report it as measured; do not claim success based on algorithm alone.

## 7. Execution backlog and Definition of Done

- [ ] R2-P1-01: repair decode compatibility or explicit compile rejection; validate both supported paths.
- [ ] R2-P1-02: align Fake/device contracts; restore or explicitly scope mutation tests.
- [ ] R2-P1-03: add race-free diagnostic counters and test their totals.
- [ ] Build all supported affected variants; run Host Oracle and real Hexagon V73 tests.
- [ ] Run A–E benchmarks and report updated independent full-call p50 + projection requant p50 + whole-vector reject ratio.
- [ ] Confirm actual Guarded RMSNorm integration; run F and boundary regression if implementation available.
- [ ] Select P2 optimization based on updated profile (Lane fallback, tile epilogue, RoPE, memory planner, AV).
- [ ] Run final complete T512 and T1 numerical regression and full performance regression; keep previous baseline reproducible.

**Merge gate:** all applicable P1 findings resolved, supported configurations build, public behavior preserved, target correctness verified, and performance measured under matched conditions. If target SDK/device/dumps unavailable, deliver candidate with explicit `BLOCKED`/`UNVERIFIED`; do not mark production accepted.

## 8. Agent handoff / output format

For each finding, report ID, status, current source evidence (path:line + actual call chain), change, numeric contract, tests (command + result + log location), benchmark evidence, and remaining risks. Use a compact report like:

```markdown
## R2-P1-01
- Status: OPEN | FIXED | NOT_APPLICABLE | BLOCKED
- Evidence:
- Changes:
- Numerical/API contract:
- Build variants:
- Correctness tests:
- Performance (if measured):
- Artifacts / logs:
- Remaining risks:
```

Final response must separate verified results from hypotheses; provide the new full-call P50, Projection Requant P50, and Whole-vector Fallback Ratio when measured. Do not invent missing data. Do not start large P2 refactors before completing the P1 acceptance loop unless specifically instructed.
