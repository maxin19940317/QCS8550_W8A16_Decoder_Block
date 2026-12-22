# SM8550 W8A16 Decoder — R9 Code Review
- 日期：2026-12-20
- Review disposition：**RETAIN MAX/MASK as T512 engineering candidate; REJECT EXACT_ROOT_ONCE; Production BLOCKED**
- Scope：`r9-review-bundle-20261220.tar.gz`，内含 R8 执行证据、当前源码、六套构建身份与反汇编、23 份 steps、两份 Profile、TSan 原始日志。历史 R8 Review 由本包 `docs/fixed/review/SM8550_W8A16_CODE_REVIEW_R8.md` 提供。
- 输入包 SHA-256：`2f025b47776fc851149b1825f4de00e368c004a210c538cae4d6285b3e11b662`。
- 基础 commit：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`，报告和 git-status 显示工作区非 clean；不是 release commit。
- Route：`qnn_aligned_fixed_a16_v1`；QCS8550/kalama；SDK 6.6.0.0 / Tools 19.0.07；v73 / 128B HVX；4 workers。身份记录中 `-O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize`。
- 本报告为只读审查，未修改生产源码。未重跑目标编译、V73/SM8550、TSan 或完整项目测试。已实际执行 SHA-256 验证、原始 TSV 重算和 12 次严格静态栈审计。
- 证据标签：RAW = 可访问原始记录；REPLAY = 本轮独立计算/执行；STATIC = 源码或反汇编；REPORTED = 交接报告未附可重验的全部原始数据；BLOCKED / UNVERIFIED = 验收证据未闭环。不要把 RAW 记录真实性与本轮亲自执行真机混为一谈。

## 0. Agent execution contract
1. 阅读 AGENTS.md 与 `sm8550-npu-development`、`npu-code-reviewer`、`npu-performance-engineer`；DMA 任务额外读 HMX、VTCM 技能。先核实当前 commit、完整工作区 diff、实际 flags、运行设备、输入/权重/常量 hash。
2. 冻结 MAX/MASK 工程基线 80.870521 ms；同时保留 MAX/Base 81.4489585 ms（同次对照）与 TURBO 历史基线，禁止跨工作点混合归因。EXACT_ROOT_ONCE 标记 REJECT，默认不启用。
3. 保留独立 Scalar Oracle、量化边界、KV Commit、四 worker 与现有 Pipeline 发布协议。不得通过放宽误差、栈或发布门禁获得 PASS。
4. 每项改动单独构建、验证、测量；性能实验至少双 ABBA，报告原始样本、p50、nearest-rank p95、max、T512/T1 联合延迟、运行条件。正式产品尾延迟需要更多样本。
5. 缺设备、SDK、真实 QNN dump 或完整原始输出时标 BLOCKED/UNVERIFIED。P1 未关闭不得晋级生产默认路径。禁止重复已经淘汰的 GROUP8、CHUNK512、COPY8、全量 l2fetch、单线程 Tile Fusion 或 EXACT_ROOT_ONCE，除非建立新的可测假设。
6. 本轮无新复现的模型数值错误；下面新增 Findings 多数是验收范围/测量归因与架构机会，而非已经确认的运行时故障。

## 1. Independent evidence inventory
### 1.1 Build identity
逐一读取六个 `build-identity.txt`；仓库绝对路径归一到包内相对路径，局部 `disassembly.txt`/`symbols.txt` 在对应构建目录读取。
| Build | matched | mismatch | absent |
|---|---:|---:|---:|
| max-base |31|0|6|
| max-mask |31|0|6|
| max-mask-profile |31|0|6|
| max-mask-sum |31|0|6|
| max-mask-root-once |31|0|6|
| max-mask-root-once-profile |31|0|6|
每套缺少 `hexkl_micro.h`, `libhexkl_micro.a`, `decoder_block_host`, `libqcs_decoder_block_skel.so`, generated `qcs_decoder_block_skel.c`, `qcs_decoder_block_stub.c`。共 186/186 可访问身份记录匹配，36 个缺项记录（并非36种不同文件）。不代表二进制完整可重建。
DSP flags 集合差异：
- MAX/Base -> MAX/MASK: 仅 `DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK`, `DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK`。
- MAX/MASK SUM -> EXACT_ROOT_ONCE: 移除 `DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM`，增加 `DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE`。
- 两种 Profile 在对应无插桩配置上增加 `DECODER_BLOCK_PROFILE` 和 `DECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE`。
- max-mask 和 max-mask-sum 的 DSP flags 一致，但各自 disassembly 文件 SHA 不同（7c74f6db... / 27fd154b...）。差异可能仅是路径或构建细节；未做函数级规范化对比，不能宣称两个 ELF 完全一致。
- `artifacts/manifest.sha256` 中登记的是 `artifacts/source/r8-execution-20261220.tar.gz`，SHA `4e7da91a...`；该内层历史归档不在本包，无法核验其字节，不应拿它当本次外层包 hash。
- 模型、权重、常量、测试输入原始文件/逐臂运行 manifest 和实际 ELF 未随包提供。已验证 flags 和可见源码，不等同于已验证每个 arm 实际加载的 ELF/输入身份。下一轮绑定 run manifest。

### 1.2 Original step records
23 files × 12 rows = 276 条 RPC 记录；每组 6 rep，每 rep T512(L=0) + T1(L=512)，rep0 排除在有效统计外。全部 phase=measured、transport/status=0、magic=1463239217、backend=2、workers=4、length=L+T、ok=1，时间正值且 rep/L/T 组合完整。
这些字段证明调用成功及 envelope 检查通过，不证明张量内容 bit-exact。
`src/fixed/host/fixed.c:193–205,234–237,286–293` 每个 rep 先 truncate(0)，计时 T512 RPC，随后计时 T1 RPC；最后导出六张张量。计时不含 load、reset、KV 导出和文件写入全流程。每组独立 rep，非持续自回归 decode。
统计：`(end_ns-start_ns)/1e6`；p50 为 median；p95 = sorted[ceil(.95*n)-1]；联合时间先按同一 rep 配对后求和再取 p50，非独立 p50 求和。
附 `r9_review_recompute.py`、`r9_review_recompute.txt` 可重算全部数字（脚本只读取文件）。

## 2. R8 Findings alignment
| R8 ID | R9 disposition | evidence |
|---|---|---|
| P1-01 formal release/QNN | BLOCKED | 未批准默认配置、release commit、真实 17 node HTP dump |
| P1-02 external/runtime stack | BLOCKED | 静态小计通过，严格 audit 12/12 exit 2 |
| P1-03 production client recovery | PARTIAL/BLOCKED | helper 契约仍需 production client 实现 |
| P2-01 MAX+MASK | CLOSED experiment / RETAIN T512 candidate | RAW+REPLAY，需补 T1 workload 选择 |
| P2-02 exact root once | CLOSED/REJECT | RAW+REPLAY |
| P2-03 host alias contract | STATIC addressed | fixed_call.h 已检查 input/stage/output overlap；见 §5 |
| P2-04 TSan/P95 | CLOSED at log-evidence scope | 17/17 TSan 日志 hash，原始 exit status/health test；未重跑 |
| P2-05 Weight Copy | DEFER → R9专项 | Profile仍为 9.663 ms |
| P2-06 other operators | DEFER | 本轮无新候选 |
| sustained/tail latency | short burst evidence PASS; long-duration OPEN | 5 组重置实验、累计定时仅2.70 s |

## 3. Performance review — retain conditional on workload
### 3.1 MAX/Base vs MAX/MASK
Raw: `build/r8-max-mask-20261220/{s1,s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`.
| Arm | T512 p50 ms |
|---|---:|
| s1-a1 |81.411042|
| s1-b1 |80.825677|
| s1-b2 |81.260729|
| s1-a2 |81.647604|
| s2-a1 |80.870989|
| s2-b1 |81.254427|
| s2-b2 |80.604688|
| s2-a2 |81.563489|

| route | arm | n | min | p50 | p95 | max |
|---|---|---:|---:|---:|---:|---:|
| T512 | A |20|78.762812|81.4489585|83.088020|83.584583|
| T512 | B |20|77.900000|80.870521|81.634375|82.419427|
| T1 | A |20|5.865364|6.320703|6.672917|8.096875|
| T1 | B |20|6.219739|6.778750|6.854479|6.909271|
| same-rep T512+T1 | A |20|84.628176|87.811224|89.889167|91.184895|
| same-rep T512+T1 | B |20|84.119739|87.680860|88.417552|88.985469|

T512 −0.5784375 ms (−0.710%); pairwise B<A 286/400. T1 +0.458047 ms (+7.247%); B<A only 51/400. Paired total −0.130364 ms (−0.1485%). T1 p95 also increased, despite max falling. With n=20 nearest-rank p95 is the second-highest sample; do not claim stable tail guarantee from one max. Pairwise comparisons describe observed distributions, not independent significance tests.
**R9-P2-01: decode tradeoff / workload coverage (OPEN).** `RMS_MASK_FALLBACK` is a T512 macro in fixed_prefill.c. T1 observed regression is not yet causally attributable to MASK; possible workpoint, temperature, binary layout, preceding T512/cache state. No per-T1 stage/actual clocks in bundle. Benchmark separate warmed T1, mixed prefill+next and continuous decode positions 1/512/long within supported capacity; alternate A/B in same actual workpoint; capture PMU/frequency/temperature and binary identity. Compare paired workload total, per-position T1 p50/p95/p99 when enough samples; use ≥1000 samples for exploratory tail estimation rather than contractual guarantees. Acceptance: workload-specific latency objectives approved, no material regression outside agreed bounds, or retain separate candidates. Never add independent P50s as an observed total. Do not use theoretical prefill savings to justify decode regression without data.

### 3.2 EXACT_ROOT_ONCE — REJECT
Raw: `build/r8-rms-root-once-20261220/{s1,s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`.
| metric | SUM A | ROOT_ONCE B |
|---|---:|---:|
| T512 min |78.412083|79.561145|
| T512 p50 |80.756562|80.775495|
| T512 p95 |81.642083|81.714584|
| T512 max |81.671354|82.405886|
| T1 p50 |6.523385|6.603802|
| T1 p95 |6.808437|6.941302|
| paired T512+T1 p50 |87.3024725|87.4002345|
| independent PREP profile p50 |10.3577|10.0459|
B<A for T512 208/400; +0.018933 ms (+0.0234%). No reliable e2e benefit. Independent PREP Profile reduction (~0.312 ms) does not establish overall gain; profiles are distinct runs. Retain SUM. Reported 324/324 EXACT for each ABBA suite (9 runs × 6 rep × 6 final tensors = 324; original output/CPU reference bytes not included).
Source review: `src/fixed/dsp/fixed_prefill.c:9–24` mutually excludes SUM and ROOT_ONCE; requires SPLIT/MASK and OPT/HVX/dynamic guard; `scripts/build.sh:269–276` checks compatible flags. `fixed_prefill.c:456–472` exact root uses original order double sum; `588–617` selects integer sum vs exact root, `756–780` SUM lazy exact root and ROOT_ONCE direct root, `489–505` CTZ(mask) exact fallback. No newly confirmed numerical defect in reviewed change; still require target edge test and oracle parity before any future variant promotion. Existing `FIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK` is preserved for negative testing.
**R9-P3-01 (CLOSED REJECT):** record experiment in rejected-variant registry; no auto selection; preserve or remove experiment flag only through separately reviewed cleanup and corresponding tests, not silent default change.

## 4. Thermal and tail-latency claim correction
**R9-P1-04: formal thermal/power/load acceptance BLOCKED; R9-P2-02: short-burst characterization scope OPEN.**
Raw `build/r8-sustained-20261220/blk{1..5}/prefill/raw/steps.tsv` plus `thermal-before.txt`/`thermal-after.txt`.
| metric | T512 | T1 |
|---|---:|---:|
| n (exclude rep0) |25|25|
| min |77.797187|5.909740|
| p50 |80.827344|6.499271|
| p95 |81.767188|7.057239|
| max |82.332812|9.084427|
| first 10 p50 |81.001901|6.5994795|
| last 10 p50 |80.7557815|6.4092705|

30 reps = 60 timed RPCs including warmup; not 30 RPCs. Five burst spans are 0.606, 0.610, 0.603, 0.613, 0.607 s. First start to last end = 51.973451 s; summed timed RPCs = 2.699616 s, ~5.2% of elapsed span; inter-burst gaps ≈12 s. Timed ratio is not device duty cycle (unmeasured load/export may consume power), but it cannot prove continuous full load. `collect_prefill()` truncates KV every rep, so this is neither long-context nor continuous autoregressive testing.
Thermal before/after (°C): nspss-0 33.7→34.8; -1 34.4→35.6; -2 33.7→33.7; -3 34.4→35.2; skin 32.579→32.998; CPU 36→36. Max NS PSS change in peak sensor +1.2 °C (34.4→35.6); reported +1.1 is sensor0 change, not overall peak change. No degradation apparent in short-burst windows; before/after snapshots alone cannot prove no thermal throttling or steady state. No raw clock time series/power in this package.
Requirements: label existing test short-burst PASS; execute sustained 10–30 min or product-defined representative duration with negligible inter-call idle, exclude or separately record load/exports, continuous decode within context capacity with well-defined reset schedule, telemetry aligned to each inference (actual Q6/BIMC/HMX where accessible, temperature, power, thermal limit events). Record duty, session restarts, warmup, steady-state and drift. Test MAX and TURBO, not merely MAX; compare energy/inference as well as latency. Report inaccessible counters explicitly; do not claim locked clocks or no throttle without measurement. Numerical outputs and reference hashes must be retained; reported 180/180 EXACT not replayed here.

## 5. Production P1 gates — carry over, no new fabricated defects
### R9-P1-01 formal release and QNN parity — BLOCKED
R8-P1-01 persists. Freeze approved flags, clean release commit, dirty diff eliminated or explicitly source snapshot bound. Preserve unchanged default path until approval. Archive all ELF, generated stub/skel, SDK/HEXKL identity, device session ID, input/weights/constants hashes, per-arm run manifests. Include 17 node actual HTP dump, encodings/layout, compare exact CPU and target tensors separately; report max abs code diff and mismatch per tensor. CPU exact ≠ QNN exact. Include short/long decode, rollback, dynamic default regression. Reports of 324+324+180=828 final tensors exact remain REPORTED (no bytes). 75/75 Python gate log is RAW, not independently rerun because test sources are missing. Preserve threshold policies.

### R9-P1-02 runtime stack — BLOCKED
Replayed bundled `tools/common/stack_audit.py` with strict `--require-external-budgets` for main and worker on six disassemblies.
| Build | Main /8192 | worker /4096 |
|---|---:|---:|
| max-base |5960|3304|
| max-mask |5960|3240|
| max-mask-profile |6320|3240|
| max-mask-sum |5960|3240|
| max-mask-root-once |5960|3240|
| max-mask-root-once-profile |6320|3240|
All subtotal checks PASS; all strict exit=2, budget/runtime UNVERIFIED. MASK main static margin 2232 B, worker 856 B; Profile main 1872 B. Externals unknown; no high-water or proven upper bound for all runtime/library calls. See replay transcript for symbols and chains. Do not widen budgets from historical entry stack capacity or make arbitrary external assumptions. Target high-water per worker/main including failure, recursion/indirect boundaries, debug logging, full fallback, concurrent sessions. If unsigned PD blocks instrumentation, record approved alternative proof and product owner signoff; no false PASS.

### R9-P1-03 recoverable client & resource arbitration — BLOCKED
`src/fixed/host/fixed_call.h` now documents disjoint input/stage/output and tests ranges; output only commits after checked transport/envelope. Helper `decoder_block_fixed_close_retry_call` separates release and close ambiguity. These are improvements. However, unknown completion applies also to successful transport with malformed reply, not just `transport != 0` (fixed_call.h comments and return-0 paths). DSP may already have advanced KV even if Host refuses output. `src/fixed/host/fixed.c:193–205,234–237,400–403` is a bounded CLI benchmark; failed run aborts, close failure reported. It does not implement long-lived recovery.
Required production contract: typed result distinguishing local validation failure (no RPC), known business rejection (only if validated envelope/status guarantees no commit), success, and UNKNOWN_COMPLETION (transport error or malformed/untrusted envelope after RPC). Poison session on unknown; reconcile with trusted state query or reopen/reload last checkpoint. Never blindly retry old expected. Document owner affinity, close retry safety, raw close ambiguity, multi-session HMX/VTCM and Power Vote arbitration, resource-leak telemetry. Inject response lost after commit, invalid magic/version/length/backend/workers, repeated close/release errors, run-vs-close, cross-owner calls. Validate no output/KV stale state leakage; no UAF, no double release, no power vote leak. Do not broaden current RPC concurrency guarantees without tests. No target failure reproduced in R9.

### R9-P1-04 formal sustained/device workpoint — BLOCKED
See §4. For formal deployment, establish approved power/latency envelope and measured workpoint/thermal stability under product workload. No claim that MAX is universally optimal or locked.

## 6. TSan evidence review — close historical status conflict, retain scope limits
`build/fixed-tsan.8KxRDH`: `evidence.sha256` 17/17 matching, source-before/after manifests byte-identical, 26/26 available source entries match (259 missing of 285 entries per manifest, primarily other source/test files), binaries-generated manifest 0/11 available. `exit-status.txt=0`. `commands.log`: Clang 9.0.1-12, `-fsanitize=thread -pthread`, halt_on_error=1 exitcode=66, intentional race exit=66 and genuine WARNING; health-mutex passes; pipeline 128/256/512 and lifecycle burst/corner/owner/profile logs PASS and no sanitizer warnings. `source-pretest-verify.log` and `source-posttest-verify.log` provided. Test sources and binaries not present, toolchain hashes not replayed.
**R9-P2-03 evidence scope:** status `RAW HOST TSAN PASS (archived logs, independently checked hashes)`, reviewer execution NOT RUN. GCC remains BLOCKED per earlier report. Pipeline flags include `FIXED_PREFILL_HMX_FAKE`, not `QK_PIPELINE`; lifecycle uses HMX/HAP doubles, owner fixture reports qurt=0, corner=Turbo; therefore not proof of real QK pipeline, full MAX stack, QuRT scheduling, HMX or DMA visibility. Add exact source/test snapshot, test harness commit, compiler binary identity, generated RPC sources, test executables to archive; exercise actual QK pipeline synchronization where modelable and add target stress/fault tests. No need to re-open R8 TSan conflict as unresolved merely because current reviewer did not rerun. `python-gates.log`: 75 tests OK, 24.549s, RAW log only.

## 7. Latest Profile and critical path
Raw `build/r8-max-mask-20261220/d-profile/prefill/raw/profile.tsv` and steps, rep1–5, L=0, 19.2MHz. Host wall p50 82.028385 ms (separate diagnostic build; no-profile 80.870521).
| exclusive named stage | independent p50 ms |
|---|---:|
| PROJECT |22.0411|
| SWIGLU |11.9617|
| PREP |10.3577|
| QK_WORK |7.1364|
| SOFTMAX_WORK |6.4302|
| MIDDLE |6.1701|
| BIAS_ROPE |6.0921|
| AV_WORK |3.8305|
| COMMIT |2.7846|
| KV_CONVERT |0.8790|
| ATTENTION |0.6159|
`QKV_BIAS_WORK` producer wall 21.3732 ms; `ROPE_WORK` join tail 0.6272 ms, not full requant. Producer nested: weight copy 9.6627, HMX MM/Clear 4.7183, activation packing 3.3537, merge 1.6076, readback 1.5531 ms. No sum of independent p50 as overall p50; HMX API timings are not physical hardware utilization. Weight copy ~43.84% of PROJECT / ~45.21% of Producer (ratios of independent medians, descriptive).
RMS 10.358 ms and SwiGLU 11.962 ms remain candidates; do not repeat exact-root-once or rejected LUT8 without new data.

## 8. R9-P2-04 — Projection weight dataflow feasibility (highest new architecture priority)
STATIC+RAW. `src/fixed/dsp/fixed_prefill_hmx.c:1367–1447` shows synchronous COPY4 to `WEIGHT_AT` before each output tile, then block/plane loops, HMX clear/MM, readback, merge, publish. Current macro set does not enable `PROJ_QKVO_VTCM`. Weight reuse across the four FFN activation tiles is already present; maintain it.
Goal: determine whether independent weight transfer can overlap HMX producer compute without reducing HVX consumer throughput. Do not assume SDK exports `HAP_dma`, availability on unsigned PD, completion semantics or concurrency solely from names. No SDK headers/lib or actual DMA API proof in bundle.
Plan:
- First inspect exact SDK header, library symbols, documented DMA direction, align/size, completion fence, cache coherence, context/ownership and abort/drain behavior. Run isolated microbench comparing COPY4 vs DMA submission/wait/completion, one/two buffer, actual VTCM allocation. If unavailable mark BLOCKED, retain baseline.
- Derive per-tile packed bytes: TILE32, K=896 -> 28,672 B; K=4864 -> 155,648 B. Second max weight slot requires at least +155,648 B payload (152 KiB), plus alignment/config metadata and any DMA workspace. Query actual capacity; do not equate QNN trace peak with capacity.
- Define slot state FREE → FILLING → READY → IN_USE → FREE, DMA completion happens-before HMX consumption; HMX completion/readback requirements before overwrite. Explicit synchronization, not merely C atomics for hardware DMA. Drain outstanding copy/compute and consumers before release on all errors. Separate diagnostics from benchmark.
- Add A COPY4, B DMA synchronous, C DMA double-buffer async; optional D scheduling variants only after isolation. Test K896/K4864, tail N, group4, chunk256, repeated sessions, mutation/stale-slot sentinel. Compare end-to-end and per-tile submit/wait/compute overlap, actual memory counters, stack, exact codes, failure atomicity, T1 workload. No claims of speedup until device measurement.
- Preserve existing publish descriptors/consumer thread ownership. A theoretical perfect removal of measured weight copy contributes at most roughly its current wall segment in a simple budget (not a hard bound nor a prediction); overlap limited by actual compute/completion and shared bandwidth. A 70 ms engineering goal needs ~10.87 ms total improvement from 80.87; even an idealized 9.66 ms weight-copy saving alone leaves ~71.21 ms. Do not add independently measured stage improvements as joint P50.

## 9. R9-P2-05 — Workload-oriented benchmarking & evidence
Freeze four variants and chosen route by workload:
A historical TURBO/base 91.858, B TURBO/mask 91.217, C MAX/base 81.683 historical (81.449 contemporaneous), D MAX/mask 80.871. Exact-root-once REJECT.
Build stable same-corner baseline with current D and C, record raw paired calls, continuous decode per-position and TTFT/decode proxy; T512 is one decoder block, not full-model TTFT; T1 is one block next token, not full-model tokens/s. Use formal quality target defined by product. Avoid overfitting to one fixed input sequence; real representative inputs and edge cases. Preserve baseline artifacts and tests. Raw step recording should bind binary/inputs/actual power policy per arm; include timestamps, thermal sensors and clocks. Keep P95 estimator declared, sample size and warmups; separate cold startup from hot inference. Capture enough repeats for tail, report empirical distribution and noise; no inference of confidence from pairwise counts alone.
P2-06 — Secondary kernel choices: collect actual SwiGLU LUT/cache behavior, RMS exact-fallback cost, QK/Softmax/Commit bottlenecks. Prioritize only once DMA feasibility and workload measurements are established. Prior failed experiments are evidence to avoid, not invitations to rerun without changed hypothesis.

## 10. Execution backlog & acceptance
| ID | severity | status | required deliverable |
|---|---|---|---|
| R9-P1-01 | P1 | BLOCKED | approved release + ELF + real QNN 17 node dumps + complete parity |
| R9-P1-02 | P1 | BLOCKED | runtime stack high-water or approved proven full bound |
| R9-P1-03 | P1 | BLOCKED | production recovery state machine + target lifecycle/fault tests |
| R9-P1-04 | P1 | BLOCKED | approved workload and thermal/power sustained acceptance |
| R9-P2-01 | P2 | OPEN | T1 tradeoff isolation and end-to-end workload decision |
| R9-P2-02 | P2 | OPEN | rename short burst, complete sustained diagnostic experiment |
| R9-P2-03 | P2 | PARTIAL | TSan proof scope & full reproducible evidence |
| R9-P2-04 | P2 | OPEN | DMA feasibility / async weight double-buffer decision |
| R9-P2-05 | P2 | OPEN | run identity + mixed workload/performance dataset |
| R9-P2-06 | P2 | DEFER | secondary bottleneck experiments |
| R9-P3-01 | P3 | CLOSED/REJECT | exact-root-once retained in rejected experiments log |
Execution order: 1) lock candidate, correct evidence classifications and T1 workload; 2) close P1 in parallel with DMA capability research; 3) isolated target DMA experiments, no production default change; 4) only then select additional kernels. 80 ms p50 near-term target, 70 ms exploration, neither a release promise.
Definition of Done per optimization: build manifest; source diff; independent numerical contract; exact CPU compare & target edge/mutation; static/actual stack; concurrency/ownership/failure tests where applicable; raw ABBA & profile with identical workpoint, paired workload and T1 tails; no unreviewed default change. A missing gate is not PASS.
Agent handoff template:
```
Finding:
Status: OPEN | PASS | FAIL | BLOCKED | UNVERIFIED | REJECT
Source/commit/diff:
Variant flags & artifact SHA:
Input/weights/constant SHA:
Numerical contract / oracle:
Unit + mutation + target test raw paths:
Concurrency / lifetime / failure injection:
Stack subtotal + external/runtime:
ABBA raw arms / p50 / p95 / max / paired / T1:
Workpoint / clocks / thermal / power:
Decision RETAIN/REJECT/DEFER and justification:
Unverified & next action:
```

## 11. Actual reviewer execution summary
| Item | result |
|---|---|
| Input archive read/extract and SHA | REPLAY |
| Six identities | 186/186 available match; 36 missing records |
| Steps | 276/276 valid envelope/time/shape records |
| Two dual ABBA + paired sums + two Profiles | REPLAY |
| Sustained time-span and timed active sum | REPLAY |
| TSan 17 evidence hashes and 26 source files | REPLAY verification of archived logs only |
| 12 strict stack audits | subtotal PASS, exit 2, runtime UNVERIFIED |
| 75 Python gates | RAW log PASS, not rerun |
| 828 final tensors exact | REPORTED, raw output and reference absent |
| Hexagon target build, device, TSan rerun | NOT RUN |
| Real HTP parity, full stack bound, sustained product deployment | BLOCKED |
No production code changed. Report is evidence-based review, not release authorization. Companion `r9_review_recompute.py` and `.txt` include exact independent computation results and stack replay. The reviewer does not have actual SDK/SM8550 execution environment.
