# Knowledge index — progressive disclosure (V0.3.0 / R14)

Stable constitution: root AGENTS + router `references/{coding-standard,numerical-contracts,acceptance,profiling,kernel-playbook}.md`; extended standards below. This index is the lookup entry, not a request to read all reviews. From a skill directory, install root is `../..`; all paths below relative to install root. Read only relevant documents and check evidence freshness. Recipes are validated patterns/reproduction guides, not standalone SDK binaries.

| Task | Read |
|---|---|
| reproduce current R12–R14 QCS8550 results | `knowledge/kernel-recipes/reproducible-t512-stack.md`, `project-state/baseline.json` |
| evidence / gate / updates | `knowledge/standards/evidence-contract.md`, `release-gates.md`, `knowledge-update.md` |
| profiling / ABBA / thermal | `knowledge/standards/benchmark-contract.md` |
| hardware & VTCM page step | `knowledge/hardware/sm8550-scope.md` |
| numeric proof | `knowledge/numerical-proofs/guard-proof-obligations.md` |
| runtime / ownership / DMA | `knowledge/runtime-patterns/session-lifecycle.md`, `power-session.md`, `weight-dma-pipeline.md` |

## Recipes (17)
- [`reproducible-t512-stack`](kernel-recipes/reproducible-t512-stack.md) — End-to-end R12–R14 QCS8550 reproduction stack, flags, provenance, formal & 1 Hz sustained checklist
- [`w8a16-blocks32`](kernel-recipes/w8a16-blocks32.md) — HMX/quantization; R2 §4.1; R3–R9 candidate history
- [`hvx-soa-q40-requant`](kernel-recipes/hvx-soa-q40-requant.md) — HVX/quantization; R2 §4.2; R5 §6; R6 §2
- [`guarded-reciprocal`](kernel-recipes/guarded-reciprocal.md) — HVX/quantization; R3 §4; R5 §5; R6 §4; R8 §4
- [`hvx-dynamic-error-guard`](kernel-recipes/hvx-dynamic-error-guard.md) — HVX/quantization; R6 §4.2; R7 §4.1; R8 §4
- [`rope-sign-lut`](kernel-recipes/rope-sign-lut.md) — HVX; R4 §4.2; R5 §4/§8
- [`qk-score-fusion`](kernel-recipes/qk-score-fusion.md) — HMX/HVX; R3 §7; R4 §6; R6 §6
- [`av-epilogue-hvx`](kernel-recipes/av-epilogue-hvx.md) — HMX/HVX; R2 §3.5; R3 §6; R4 §6
- [`projection-no-stage`](kernel-recipes/projection-no-stage.md) — Runtime/HVX; R5 §5–6; R6 §3
- [`projection-producer-consumer`](kernel-recipes/projection-producer-consumer.md) — Runtime/HMX; R6-P1-01; R7 §3; R9 §6
- [`softmax-saturation-contract`](kernel-recipes/softmax-saturation-contract.md) — HVX/quantization; R6-P1-03; R7 §3
- [`hmx-weight-copy4`](kernel-recipes/hmx-weight-copy4.md) — HMX; R7 §2/§5; R9 §7–8 (R9 rollback baseline)
- [`gqa-weight-residency`](kernel-recipes/gqa-weight-residency.md) — HMX/VTCM; R7 §3/§5; R8 §8
- [`hvx-mask-fallback`](kernel-recipes/hvx-mask-fallback.md) — HVX/quantization; R8 §4; R9 §3
- [`proj-weight-dma-sync`](kernel-recipes/proj-weight-dma-sync.md) — HMX/DMA; R10 RETAIN (`80.87 -> 71.46 ms`)
- [`proj-act-parallel`](kernel-recipes/proj-act-parallel.md) — HMX/HVX/Runtime; R11 RETAIN (`71.46 -> 68.97 ms`)
- [`vtcm-gather-lut`](kernel-recipes/vtcm-gather-lut.md) — HVX/VTCM; R12 `SWIGLU_VTCM_LUT` (`68.97 -> 62.11 ms`) & R14 `QK_VTCM_LUT` (`62.25 -> 61.48 ms` MAX, `70.22 -> 69.04 ms` TURBO)

## Failure / rejected cases (23)
- [`single-thread-tile-fusion`](failure-cases/single-thread-tile-fusion.md) — PERF_REJECT; R5 §6.3
- [`fixed-rms-guard`](failure-cases/fixed-rms-guard.md) — CORRECTNESS; R3 §4
- [`rms-root-oracle-drift`](failure-cases/rms-root-oracle-drift.md) — CORRECTNESS; R6-P1-02
- [`softmax-pre-saturation-sum`](failure-cases/softmax-pre-saturation-sum.md) — CORRECTNESS; R6-P1-03
- [`projection-publish-race`](failure-cases/projection-publish-race.md) — CORRECTNESS; R6-P1-01; R7 §3
- [`rope-mixed-sign-lut`](failure-cases/rope-mixed-sign-lut.md) — CORRECTNESS; R4-P1-02; R5 §8
- [`group8`](failure-cases/group8.md) — PERF_REJECT; R7 §5; R9 §8
- [`chunk512`](failure-cases/chunk512.md) — PERF_REJECT; R7 §5; R9 §8
- [`copy8`](failure-cases/copy8.md) — PERF_REJECT; R9 §8–10
- [`full-l2fetch`](failure-cases/full-l2fetch.md) — PERF_REJECT; R7 §5; R9 §8
- [`exact-root-once`](failure-cases/exact-root-once.md) — PERF_REJECT; R9 §3.2
- [`mask-t1-tradeoff`](failure-cases/mask-t1-tradeoff.md) — TRADEOFF; R9 §3.1
- [`swiglu-lut8`](failure-cases/swiglu-lut8.md) — PERF_REJECT; R8 §8.2
- [`rms-intermediate-overflow`](failure-cases/rms-intermediate-overflow.md) — PROOF_GAP; R7-P1-01; R8 §4
- [`legacy-blocks32-api`](failure-cases/legacy-blocks32-api.md) — CORRECTNESS; R2-P1-01; R3 §2
- [`busy-destroy-vote`](failure-cases/busy-destroy-vote.md) — LIFECYCLE; R7-P1-02/03; R8 §5
- [`av-gqa-residency-mixed`](failure-cases/av-gqa-residency-mixed.md) — DEFER; R8 §3/§8
- [`proj-weight-dma-async`](failure-cases/proj-weight-dma-async.md) — PERF_REJECT; R10
- [`cleanup-owner-loss`](failure-cases/cleanup-owner-loss.md) — CORRECTNESS/LIFECYCLE; R11–R13 (4-layer `BUILDING/READY/CLEANUP_PENDING` closed in R14)
- [`softmax-vtcm-lut`](failure-cases/softmax-vtcm-lut.md) — PERF_REJECT; R13 (`+0.452 ms` MAX)
- [`proj-qkvo-vtcm-page-cliff`](failure-cases/proj-qkvo-vtcm-page-cliff.md) — PERF/RESOURCE_REJECT; R14 (`vtcm_avail_bytes: 4 MiB -> 0 B`)
- [`rms-fallback-vror-opt`](failure-cases/rms-fallback-vror-opt.md) — PERF_REJECT; R14 (`+0.338 ms` MAX)
- [`av-manual-hoist-opt`](failure-cases/av-manual-hoist-opt.md) — PERF_REJECT; R13 & R14 (`-0.199 ms` within noise)

## Evidence & mutable project snapshot

- `evidence/case-index.md`, `evidence/experiment-ledger.jsonl` (40 entries), `evidence/reviews/R2.md` … `R14.md` (13 exact historical review/handoff copies).
- `project-state/baseline.json`, `findings.json`, `backlog.md`: R14 project snapshot (`production: BLOCKED`), verify before use.
- `templates/` for experiment, handoff, review, knowledge proposal. `tools/` for portable validation only. `evals/` are proposed agent behavioral regressions, not measured agent performance.
