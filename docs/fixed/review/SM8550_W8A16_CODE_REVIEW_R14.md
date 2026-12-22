# SM8550 W8A16 Decoder Block — R14 Code Review

日期：2026-12-21；范围：QCS8550/SM8550 v73，单层 fixed decoder，不是完整模型吞吐。只读审查，不修改生产代码、默认宏、设备策略或 Skill Library。

## 0. Verdict

**RETAIN QK_VTCM_LUT（实验候选）；REJECT 当前 QKVO_VTCM / RMS_FALLBACK_OPT / AV_ROW64_OPT；Production BLOCKED。** 保留 R12 冻结纪录 MAX 62.107474 / TURBO 69.775677 ms；独立登记 R14 Base MAX 62.313750 / TURBO 69.822865 ms（同配置角点实验）和 QK 候选 MAX 61.481432 / TURBO 69.039088 ms（各自同档位隔离实验）。60ms 单次达到，P50 未达到。相对 R2 1645.857ms 为 26.77x，包含工作点及软件收益，不能全部归因 Kernel。

本轮审查按归档中 `.agents/skills/sm8550-npu-development/SKILL.md`、`npu-code-reviewer/SKILL.md`、AGENTS、evidence-contract 执行；实际 Skill metadata 为 0.3.0，CHANGELOG 声称维护者批准，本审查不能独立验证授权。区分 RAW / STATIC / DERIVED / MODEL / REPLAY / REPORTED，分开实验决策、Finding 生命周期与正式门禁。

## 1. 输入、身份及复现范围

- 输入 `r14-review-bundle-20261221.tar.gz` SHA256 `4cbb1aaf12fb1e62bee35b504823e7cd6dabe31550737ec6d1d78b2675ce091f`，解包至临时目录 `/tmp/r14`。仓库声明 HEAD `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`，以 dirty 源码冻结清单为真实比较对象，不仅依赖 HEAD。
- `build/r14-review-meta-20261221/BUNDLE_MANIFEST.sha256` 756/756 匹配，`build/r14-phase1-20261221/frozen-source.sha256` 346/346，TSan source-before 199/199 且 before/after 字节一致，TSan evidence 19/19，`.agents/manifest.sha256` 139/139。均为本轮实际 SHA 复算。Manifest 自身不是数字签名。
- 13 套 R14 build-identity：12 fixed 各 31 match + 6 missing；dynamic 28 match + 6 missing。合计 400 match / 0 mismatch / 78 missing；78 是跨构建重复记录，不代表 78 个不同文件。`DEVICE_TENSORS_AND_ELFS.sha256` 列出的 70 项实际字节均未随包提供。不可独立证明设备加载的 ELF 或逐字节输出；原始性能记录可复算。
- R13 恢复报告 `build/r14-phase1-20261221/p1_02_r13_snapshot_recovery/recovery_report.json` 记录 A/B/C 三组历史快照、6 套各 29 源文件匹配；仅有报告和步骤记录，没有恢复出的历史文件本身，故历史恢复为 REPORTED，不计入本轮 400 匹配。R14 当前冻结快照的身份则已独立核验。
- 本轮使用 `r14_review_recompute.py /tmp/r14`，读 86 份 steps，35376 行逐项验证 transport/status=0, ok=1, backend=2, workers=4, magic=1463239217, length=L+T, end>start。另 47324 行 sustained 逐项验证 ok、正耗时、wall_ms 与原始 ns 差一致至 1e-6 ms。持续记录没有常规完整 RPC envelope 列，不能宣称逐项相同验证。
- 原始数据及计算见附带 `r14_review_recompute.txt`。两次尝试完整 Stack 重跑因审查环境时限中止；第一次已得到 diag-max-base 和 diag-max-qk-vtcm 入口/worker 四次严格 rc2；第二次保留完整统计及 Dynamic 比较，但在 Stack 批处理完成前超时，输出无完整 Stack 结果。以下完整 26 项 Stack 结论引用归档，不声称本轮重跑全部通过。SDK/qaic/设备/Hexagon simulator 缺失，Host 四层 ASan harness 需 SDK 生成 header，未独立重跑其 clean/mutation；只读源码、原始日志与清单。未重新编译或执行任何归档二进制。
- 本轮独立运行 `.agents` Python unittest 19/19 PASS；仓库新增 `tests/common/unit/test_profile_tsv.py` 0/3 PASS（真实回归，见 P2-01）。输出分别见 `r14_skill_tests.txt` 与 `r14_profile_cli_tests.txt`。

## 2. 性能复算（RAW + REPLAY）

每组两次 ABBA，rep0 排除，每臂 20，P95 nearest rank。所有八组 DSP flags 差异为指定单宏/角点；Host 附带相应宏与生成目录 include path 差异。不能由 flags/hash 推断缺失二进制内容或实测锁频。`build/r14-phase2-20261221/<experiment>-s[12]-[ab][12]/prefill/raw/steps.tsv` 为原始输入。

| 实验 | A P50 ms | B P50 ms | B-A ms | B<A /400 | Decision |
|---|---:|---:|---:|---:|---|
| MAX QK LUT | 62.248620 | 61.481432 | -0.767187 | 295 | RETAIN |
| TURBO QK LUT | 70.222683 | 69.039088 | -1.183594 | 345 | RETAIN |
| MAX QKVO | 62.339062 | 61.739089 | -0.599973 | 329 | REJECT resource cost |
| TURBO QKVO | 70.526615 | 70.096719 | -0.429896 | 221 | REJECT |
| MAX RMS OPT | 62.296771 | 62.634817 | +0.338047 | 118 | REJECT |
| MAX AV ROW64 | 62.379531 | 62.180650 | -0.198881 | 256 | REJECT / insufficient benefit |
| Base TURBO -> MAX | 69.822865 | 62.313750 | -7.509115 | 400 | observed corner |
| QK LUT TURBO -> MAX | 69.040860 | 61.783333 | -7.257526 | 400 | observed corner |

MAX QK T512 candidate min 59.520104 p95 62.467604 max 62.498229; T1 6.474375 -> 6.378334, paired 68.9034 -> 67.9136. TURBO QK min 67.860208 p95 70.535208 max 70.729011; T1 7.2731 -> 6.972838, paired 77.4470 -> 76.097187. Independent medians not additive; B<A comparisons correlated and descriptive, not confidence level. R14 Base slower than R12 historical in MAX by ~0.206ms but no causal conclusion. AV ROW64 small positive difference not statistically shown equivalent; decline further investment without new hypothesis, not universal negative proof. RMS vrot/loop pressure and Softmax Cache/Bank conflict are not demonstrated causes without microarchitecture evidence.

### 2.1 Decode scope / P2-02

`decode-max-base-vs-{qk-vtcm,qkvo-vtcm}-{short,long}-[ab]*` raw. Each arm 10 sequences after warmup, short 5120 calls, long 1280; measured sequence=sum RPC calls, not necessarily full wall including gaps; synthetic recorded hidden inputs, not token sampling. No independent raw tensor bytes.

| variant | scenario | token P50 A/B ms | sequence sum P50 A/B ms | token P99 A/B ms |
|---|---|---|---|---|
| QK LUT | short | 6.119713 / 6.155990 | 3173.308523 / 3177.900567 | 8.395938 / 8.304688 |
| QK LUT | long | 17.250963 / 17.574036 | 2220.492759 / 2259.723592 | 19.169479 / 18.733281 |
| QKVO | short | 6.136875 / 6.153177 | 3180.121710 / 3176.896594 | 8.394948 / 8.558230 |
| QKVO | long | 17.320885 / 17.253594 | 2271.470311 / 2253.992739 | 20.315469 / 20.357031 |

QK LUT Long sequence +1.767%, short +0.145%; token P50 long +1.87%, P99 lower. T1 source path not changed by QK prefill macro, yet empirical no-regression not proven. Require same-config decode-only and Prefill+long continuation across randomized independent sessions, sequence-level paired CI/equivalence threshold predefined by maintainer, temperature/clock and raw output attestations. Do not call it noise as established fact. 288/288 tensors per ABBA, 72/72 per decode experiment are reported exact against CPU Oracle, not verified independently. Retain prefill candidate only pending deployment workload gate.

## 3. R13 closure matrix

| prior | R14 state | evidence and limitations |
|---|---|---|
| R13-P1-01 | CLOSED for known lock/create owner bugs | `fixed_prefill_hmx.c:1259-1287` records successful lock immediately, clears only on successful unlock, pending owner returned; `fixed_prefill.c:411-427`, `fixed_block.c:672-686`, `fixed_project.c:422-430`, `service_fixed.c:283-315` propagate owner; clean log + six mutation fail assertions. Not full hardware failure proof. |
| R13-P1-02 | CLOSED current snapshot; history reported | 346/346 and 400/400 current; R13 recovery A/B/C summary not restored bytes. Dynamic normalized disassembly independently 114/114 no diff, not runtime equivalence. |
| R13-P1-03 | CLOSED previous SwiGLU index coverage; PARTIAL expanded candidate | actual driver bitmaps and raw logs full 65536, 32768 QK helper; base/QKVO target summary 4/4. QK production branch-specific gap in P1-02 below. |
| R13-P1-04 | PARTIAL | formal collection/bundle PASS real verdict, build FAIL, full stack UNVERIFIED. |
| R13-P2 thermal | CLOSED timebase/sampling for observed window | same CLOCK_MONOTONIC, period near 1s, no reported thermal read errors; longer thermal/power acceptance open. |

## 4. Findings (prioritize safety/evidence, not invent new target errors)

### R14-P1-01 — 扩展 Worker/Projector 清理覆盖，不能将四层 harness 等同完整真实资源状态机

Severity P1 verification gap, PARTIAL / BLOCKED on SDK semantics. STATIC + RAW. The actual `build/r14-phase1-20261221/test_r13_p1_01_full_chain.py:660-688` common_flags include parallel rows, HMX projection blocks and pipeline, DMA_SYNC, but neither `-DFIXED_THREADS` nor `-DDECODER_BLOCK_FIXED_HMX_PROJ`. `fixed_project.c:17-18` only sets FIXED_PROJECTOR_HMX when latter defined; `:344-367` worker cleanup conditional FIXED_THREADS. Thus this harness does not execute real worker creation/join rollback nor the optional T1 projector HMX ownership branch despite docstring. This does not invalidate six observed mutations for the tested scope. `fixed_projector_create:395-398` ignores destroy return, safe with current constructor's no-HMX/no-background invariant only if joins cannot fail. `fixed_projector_destroy:354-362` decrements helpers before calling join, ignores join result and destroys semaphores/stack. If SDK qurt_thread_join can return failure without establishing termination, freeing live stack is unsafe. SDK declaration/contract not present; conditional risk, not confirmed silicon failure. Do not assert API failure behavior without SDK. If return status exists, preserve per-worker exit requested / joined / cleaned states, only decrement on proof, prevent dispatch on cleanup pending, propagate failure and owner. If join is guaranteed successful for valid handles, record proof and enforce valid-handle ownership. Include actual FIXED_THREADS allocation failure at each worker index, join failure + retry (if meaningful), already-joined worker idempotence, cross-thread reject. Optional T1 HMX branch `fixed_block.c:951-959` run_one commits before void unlock; `fixed_projector_hmx_unlock:450-452` hides result but HMX lifecycle marks fault. Define post-commit engine fault without falsely reporting noncommit; add separate supported flag test (BLOCKS32/T512 incompatible combinations must not be forced). Current R14 retained route does not enable T1 HMX. Test evidence must state flags. Reuse existing six mutation logs; not necessary to reopen known HMX rollback bug.

### R14-P1-02 — QK production Gather candidate branch coverage and formal candidate mismatch

Severity P1 acceptance gap, PARTIAL. `fixed_prefill_hmx.c:2160-2193` cache keyed multiplier, offset, score_table pointer; copies 32768 U16 to VTCM before workers begin (`:3413-3424`); per-worker scratch offsets `:3225-3230`, acquire head publication, 64-column full visible in-range gather `:3262-3294`, 32-column duplicate pair `:3311-3322`, partial tail/invalid index scalar `:3323-3342`. Positive: 64 path only writes full visible; 32 path only full tile; tail remains scalar; valid unsigned range proof prevents bad offsets. Static no new arithmetic mismatch proven. Test driver `p1_03_gather_artifacts/driver_gather_65536.c:57-65,229-248` exhaustively verifies standalone 64-lane primitive over 32768 indices, not actual pipeline function. It does not independently exercise QK 32 duplicate-pair branch, mixed in/out-of-range corrected blocks, causal partial tail, cache identity refresh or worker scratch. Production 8 mutation evidence covers raw helper and SwiGLU kernel, not QK pipeline. `target-concurrency-vtcm-summary.json` covers only r14-max-base and r14-max-qkvo-vtcm; not r14-max-qk-vtcm. Normal QK ABBA and reported output parity remain valuable, not enough to close branch-specific target gate. Formal directory is `formal-short-long-r14-max-base`; no formal candidate identity QK. Add true production QK consumer differential target/sim, inject corrected block -16385,-16384,16383,16384, extreme int32, one miss in each half, visible boundaries 1..512 (esp 31/32/33/63/64/65), sentinel masked output, worker 1/2/3 disjoint scratch, 32/64 paths, direct score before Softmax, LUT miss scalar oracle. Mutation specifically for QK dropped vdeal, wrong 32 pair, bad bounds, wrong scratch index, bypass causal tail, stale LUT. Verify table immutable per session or generation/invalidate if API expands (R5 noted same-address mutation; no current fixed-table defect proven). Add actual candidate multi-PD/same-PD repeated admission/owner test plus exact outputs & KV, capture raw logs and bytes. Never infer real QK target concurrency from Base/QKVO. Retain experimental flag only.

### R14-P1-03 — Formal release still BLOCKED; no default change without approval

`build/r14-phase2-20261221/formal-summary-r14-max-base/verdict.tsv` actual: build FAIL `build flags differ from the route`, collection/bundle/device/inputs/environment PASS, six numeric and two repeat PASS, acceptance FAIL. Bundle scene defect R13 now fixed, no need weaken gate. This formal Base evidence does not automatically apply to QK candidate. No actual output/ref bytes in package; numeric metrics raw verdict only. `numeric.short.hidden_out relative_l2=0.00497226, median=0.000470331, max_abs=0.0138912`, long `0.00153943,0.000429486,0.0044474`; below existing thresholds but not bit-exact QNN. Real 17-node QNN dumps remain UNVERIFIED. Submit separate proposed release route+authorized flags, hashes, inputs and final candidate formal short/long with original tensors, stable external client integration, final HTP node dumps, rollback package. No modifying default/thresholds or `completed.txt` to pass. SDK actual DMA quiescence and error recovery remain target-contract limits.

### R14-P1-04 — Runtime Stack external budget remains unverified

`r14_dynamic_and_stack_audit.json` 13 builds 26 strict rc2. Archived fixed no-profile main 5840 worker 3280 (2352/816 margin under 8192/4096), diag base/QK/QKVO 6536/3280, RMS-subprofile 7056/3280 (main margin 1136), dynamic 2888/1088. External `vsnprintf`, `floor`, SDK compute/power and qurt functions excluded. Full local rerun timed out; first 4 strict results observed for two diag builds matched. Dynamic normalization independently reproduced 114 functions unchanged. No actual highwater, no external complete budgets; require callchain external budget and on-target highwater, include faulted cleanup and worst debug path. Do not grant full stack acceptance from 16KiB thread attr or static subtotal. Keep engineering gate 8192/4096 unchanged.

### R14-P2-01 — Skill V0.3 tool interface regression (actual 3/3 failures)

`tests/common/unit/test_profile_tsv.py:24,30,35-37` expects `--kv-length` and explicitly rejects `--layer`; `.agents/skills/sm8550-npu-development/scripts/profile_tsv.py:22,37-38,48` only accepts `--layer` and filters `L`, which is KV history length, not decoder layer. Executed exact repo test file: 3 failed (unknown `--kv-length`, wrong diagnostic, legacy --layer accepted). Skill-local 19 tests PASS but not same coverage. Manifest 139 matches only integrity. Choose explicit canonical `--kv-length`; maintain legacy alias only if maintainer approves compatibility/deprecation and update tests accordingly, never silently reinterpret L. Test missing L, warmup, invalid row, both CLI variants, real raw TSV. Update README/docs/tool schema and release VALIDATION (currently V0.2 title/17 tests); CHANGELOG claims maintainer approval but external proof unavailable. Re-run both suites and publish new manifest after approved update. No production code or Skill updates in this review.

### R14-P2-02 — Decode workload performance tradeoff

See §2.1. Not P1 arithmetic failure; prefill retention permitted. Long sequence regression observed despite same T1 algorithm; do not explain solely by noise. Predefine acceptance and repeated whole-sequence comparisons.

### R14-P2-03 — VTCM page cliff is real observed constraint; generalize carefully

`run-r14-diag-max-{base,qk-vtcm,qkvo-vtcm}/prefill/raw/runtime.tsv`, all rows query_rc=0 total 8388608 bytes, plan 2810368 / 2876416 / 4645376, avail 4194304 / 4194304 / 0. Increment QK = 66048 (64KiB + 4x128B); QKVO=1835008 (1.75MiB). Observed free decrement 4MiB for QKVO, 0 for QK. `fixed_prefill_hmx.c:128-178,1234-1244` requests single-page attribute and resident tiles. Base 2.68018 MiB, QK 2.74316 MiB, QKVO 4.43018 MiB; QKVO crosses 4MiB boundary. This supports page-granularity hypothesis/observed available values for this SDK/device, not universal all allocation sizes or exclusive page ownership proof. Query reports available, concurrent environment not universally controlled; both base/QKVO admission only one HMX session, not evidence QKVO alone reduces admitted count. Benchmark memory before load, after acquire, after destroy in quiescent same PD, page descriptors and reuse; actual payload vs allocation vs availability. Reject QKVO small 0.6ms gain at cost 4MiB observed availability. Use page-aware planner with measured capacities, reserve headroom, avoid optimizing based on payload-only.

### R14-P2-04 — Thermal telemetry improvement accepted, energy / long-load scope still limited

Actual six sustained files 47324 records verified basic; same clock `ondevice_thermal_monotonic.c` and runner CLOCK_MONOTONIC, `TIMER_ABSTIME` period 1e9ns. Temperature samples over 60.54–120.06s, actual median gaps ~1.000000–1.000066s, max 1.004044s, all read_errors/missed fields 0; overlap 98.54–100%. This closes earlier clock-domain alignment/long gap. Does NOT prove zero clock offset at sample instant, zero throttling (no continuous HW freq in thermal TSV) or long thermal equilibrium. USB Charging/Not charging, battery net current not system power. Sampler source `ondevice_thermal_monotonic.c` battery current/voltage read return ignored, status NA not counted; optional sensor absent not error; initial sensor detection only at least one NSP zone. Separate required sensor validation, field-specific valid/error flags, explicit units (socd raw ~69 may not be mC; verify sysfs), terminal missed deadlines, exact overlap, capture actual freq/power in common time domain. Do not publish energy efficiency from battery numbers. Controlled 10–30min, repeat randomized starts/cooldown, report thermal slope, external power measurement when available, real actual frequencies; no unauthorized clock changes.

### R14-P2-05 — Concurrency probe and evidence robustification

`target_concurrency_vtcm_probe.c:183-230` parses iters with atoi no positivity validation, pipes read/write/waitpid unchecked (including partial record, child exit, barrier errors); same-PD and multi-PD admission only two attempts with stagger, not general leak-free claim. Raw summary valid observed cases and skel digest, not full raw per-run tensors or kernel logs. Validate args, full IPC record and exit, timeouts, ensure process cleanup, repeat cycles and track resource availability before/after, test both candidate corners. Probe code test only, not production fault. Avoid classifying rejected load as safe if transport unknown. R13 evidence snapshots restored report: package actual recovered files or independently verifiable per-file hashes/canonical snapshot, not only report. `r14_review_recompute.py` validates listed file hashes only, not loaded artifact identity; future bundle raw arm identity + device hash logs.

## 5. Profile and next performance decisions

No-profile 61.481/69.039 not equal diag. Source uses 19.2MHz timer, rep1..5 independent medians. Base diag wall 63.324688, QK diag 62.334271. QK stage 7.179167 -> 6.335104 (-0.844063 ms), supports end-to-end trend but independent profile not same ABBA. QKVO PROJECT 10.063177 vs base 10.899583, separate diag. Table below QK profile, avoid summing independent medians.

| stage | Base ms | QK candidate ms |
|---|---:|---:|
| PROJECT | 10.899583 | 10.894583 |
| PREP | 10.110208 | 10.051562 |
| QK_WORK | 7.179167 | 6.335104 |
| SOFTMAX_WORK | 6.490260 | 6.395260 |
| MIDDLE | 6.038698 | 5.930052 |
| BIAS_ROPE | 5.912760 | 5.919583 |
| SWIGLU | 5.226198 | 5.194167 |
| AV_WORK | 3.834583 | 3.838281 |
| COMMIT | 2.734375 | 2.709323 |
| KV_CONVERT | .869115 | .866927 |
| ATTENTION (other) | .401198 | .401615 |

RMS-subprofile wall 63.395886, PREP10.717552, instrumentation not clean Base. AV_PACK .852552 / HMX .074167 / readback .115521 / requant2.471927 in QK diag, not hardware busy. Next: characterize AV Requant guard/fallback and byte traffic, preserve saturation/prefix contracts, assess exact vectorized cold path rather than repeat row64 or multiplier hoist. RMS rejected vrot optimization, maintain exact root; measure per-worker critical path, fallback samples, not infer root elimination. QK gather still 6.335ms incl producer, inspect full/half/tail/miss and lane distribution with separate diag counters, do not optimize 64 path blind. Softmax baseline already good small LUT, preserve rejected gather unless measured new hypothesis. Commit 2.709ms: verify transaction boundary and stateful narrow before remove staging. 60ms target needs 1.481432ms from QK MAX, exploration not forecast. Prefer small isolated high-return changes, avoid QKVO residency and past REJECTs. No 60ms promise or production throughput claim.

## 6. Sustained raw summary

| variant workload | span s | duty % | n valid | P50/P95/P99 ms | NSP first/last/peak °C |
|---|---:|---:|---:|---|---|
| MAX Base prefill |120.012|97.617|1687|62.511/63.431/65.415|34.4/45.5/47.5|
| MAX Base decode |92.429|99.616|14336|6.159/7.030/8.322|41.6/43.2/44.0|
| TURBO Base prefill |120.058|97.827|1496|71.035/72.766/73.913|37.6/44.0/46.7|
| TURBO Base decode |92.781|99.646|13312|6.666/7.617/8.913|40.8/42.8/43.6|
| MAX QK prefill |90.021|97.530|1276|61.732/62.895/63.557|38.4/45.5/49.5|
| MAX QK decode |60.537|99.631|9216|6.146/7.049/8.514|42.8/44.8/45.5|

Thermal first/last include samples outside exact load; not necessarily start/end temperature exactly at RPC edges. QK duration and starting temperature differ from base, descriptive cross-run comparison only. Exclude warmup cycle0 for stats, include all calls for duty. No T1/Prefill end-to-end full LLM generation, no hardware utilization.

## 7. R15 backlog and acceptance

1. P1: close new expanded coverage gaps, preserve R14 fixed four-layer owner propagation. Document join and optional T1 postcommit health semantics. Candidate-specific production QK target diff/mutations/actual concurrency. Reuse R14 clean and 6/8 mutation assertions; no weakening. Formal candidate approval/change proposal, actual short+long verdict, QNN 17-node dumps, raw tensor bytes. Strict Stack external budgets and runtime highwater. DMA hardware failure quiescence remains unverified.
2. P2: decide `--kv-length` vs legacy CLI and re-run all skill+repo tests, update V0.3 validation/release records. Do not conflate separate 19 pass with 3 fail. Immutable per-build snapshot with artifact identities and input bytes; keep R12/R13/R14 histories.
3. P2: confirm QK candidate long Decode at sequence level; same-corner prefill + long continuation, independent sessions, actual frequency/thermal, approved equivalence thresholds. Power experiment in common monotonic domain, long thermal and energy. Probe robust IPC and resource accounting.
4. P2: explore AV requant, QK tail/miss, RMS and Commit based on clean profile and exact contracts. 60ms P50 target exploratory. Reject old QKVO/RMS OPT/AV ROW64, R13 Softmax Gather & AV hoist, R10 DMA_ASYNC etc absent new measurable hypothesis. No automatic defaults or Skill changes.

## 8. Evidence checklist and actual commands

- `sha256sum /mnt/data/r14-review-bundle-20261221.tar.gz`; `tar xzf ... -C /tmp/r14` ; `python -u /mnt/data/r14_review_recompute.py /tmp/r14` (data/identity/profile/normalized dynamic complete; full stack stage timed out in environment; partial first attempt diag 4 rc2). All reported numerical statistics use original TSV, not handoff JSON. Script's final stage can be rerun in full environment.
- `cd /tmp/r14/.agents; PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v` => 19 PASS. `cd /tmp/r14; PYTHONDONTWRITEBYTECODE=1 python tests/common/unit/test_profile_tsv.py` => 3 FAIL. Both outputs included.
- `p1_01_artifacts/clean.log` + mutation logs summary: raw historical pass, 6/6 caught; `p1_03_gather_artifacts/gather_clean.log` and mutations: 65536,65536,65536,32768 reported direct coverage, 8/8 captured. TSan manifest 19 evidence hashes, 199 source; logs not rerun. `target-concurrency-vtcm-summary.json` prior raw-summary observed base/QKVO, not new execution. No real SDK, ELF, input/output tensors or target runtime access; no new target defect confirmed. Formal 6 numeric+2 repeat PASS, build FAIL, acceptance FAIL, stack UNVERIFIED. Explicitly record limitations; not full Release Attestation.

**Final: RETAIN R14 QK experimental performance, CHANGES REQUIRED for verification/CLI and release gates BLOCKED. No production modifications, no claim of complete QNN bit-exact or real NPU utilization.**
