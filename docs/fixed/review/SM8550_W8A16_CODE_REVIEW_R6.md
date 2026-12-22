# SM8550 W8A16 Decoder — R6 Code Review

- 日期：2026-12-18
- 输入：`r6-review-bundle-20261218.tar.gz`
- SHA-256：`2b2aad68dbf6576d45ba72a97712169e9de685b6220e079cea009549e02afd9a`
- Route：`qnn_aligned_fixed_a16_v1`，QCS8550 / kalama，V73，T512 (L=0) + next (L=512,T=1)
- 冻结性能候选：**262.957266 ms**（无 profile，ABBA pooled B，ADVISORY）
- 结论：**PERFORMANCE CANDIDATE ACCEPTED; PRODUCTION PROMOTION BLOCKED / CHANGES REQUIRED.**
- 本次只读审查。未修改生产源码，未重新执行 Hexagon 编译/真机测试。发现两项数值边界缺陷和一项并发数据竞争；不等同于已发现当前实际权重和输入的真机输出错误。

## 0. Agent Execution Contract

执行前读取 AGENTS.md、`sm8550-npu-development`、`npu-code-reviewer`，按任务加载 quantization/HVX/HMX/performance/VTCM Skill。先冻结候选，再以当前 checkout 重核源码位置和宏；不得扩大变更范围。优先闭环 P1，不以追求更低毫秒数掩盖精度或并发错误。

证据标记：`VERIFIED-ARCHIVE` 为本包原始记录复算；`VERIFIED-STATIC` 为源码推导；`REPRO-HOST` 为本次执行的 Host C 测试；`DERIVED` 为数学/算术模型；`REPORTED` 为交接或证据报告的陈述，缺少原始证据时不得升格；`BLOCKED/NOT RUN/UNVERIFIED` 分别记录依赖缺失、未执行、未证明。所有性能比较仍为 ADVISORY；不得声称 QNN bit-exact 或 PMU 利用率。

保持 Scalar Oracle、量化节点、输入/输出编码、舍入、饱和、失败原子性、dynamic/default route 隔离。仅在原始测试与数值证明支持时修改快路径。保留 HMX producer + 3 HVX consumer 的架构，禁止重复已淘汰的单线程 Tile Fusion 或 SOFTMAX_DIRECT_LOOKUP，除非有新的可证伪假设。禁止未经授权调整设备权限/频率。

## 1. 证据链与构建身份

来源：`docs/fixed/review/R6_HANDOFF_20261218.md`、三份 `docs/fixed/evidence/*.md`、四份 `build/*/build-identity.txt`、`src/fixed/dsp/*`、`scripts/build.sh`、原始 TSV、`build/r6-review-stage-20261218/candidate_263ms_hot_kernels.dis`。

本次按 identity 逐项核对实际可访问文件，原绝对源码路径映射为归档仓库相对路径：

| Identity | 一致 | 不一致 | 未随包提供 |
|---|---:|---:|---:|
| t512-softmax-opt-control-20261218 | 20 | 0 | 17 |
| t512-softmax-opt-candidate-20261218 | 20 | 0 | 17 |
| t512-softmax-opt-profile-20261218 | 20 | 0 | 17 |
| t512-r6-memtrace-20261218 | 21 | 0 | 17 |

交接称完整工作区核验 31/31、31/31、32/32；本次仅能独立核验上表的文件子集。没有发现可核验文件不一致。缺失项包括 RPC service、Host 运行源文件、linear_hvx、HexKL 库、ELF、生成 RPC、完整 disassembly/symbols 和工具脚本。9 函数反汇编摘录不等于 identity 中的完整 disassembly.txt，不能直接用全文件 hash 验证摘录。`source_commit 7c218fbcf0faf7e0ebf7f3e962a404355407c3ee` 是工作区基础身份，交接已声明存在未提交改动，不能仅凭 commit 重建候选。

A/B DSP flag set 差仅 `-DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT`；候选包括 FFN_GROUP=4、FIXED_THREADS、PROJ_BLOCKS32/HVX/NO_STAGE/BLOCKED_SOA/PIPELINE、QK_SCORE_FUSE/WORKSPACE_OPT/EPILOGUE_OPT/PIPELINE、RMS_HVX/SUM/DYNAMIC_GUARD/OPT、INPUT_ENCODE_HVX/DYNAMIC_GUARD/PARALLEL、SWIGLU_HVX/OPT/PARALLEL、SOFTMAX_OPT、AV_PANEL/ZP0/EPILOGUE_HVX 等。编译记录 `-O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize -mcpu=hexagonv73 -mhvx-length=128B`。

Candidate ELF hash（identity 中记录、实际 ELF 缺失）：skel `8b4b8373787d80816acf596d79ac5992cb08f4932135565c1484b4ec7e37b7a7`；host `90e2874948a9c83b429b675bcd6fd204e93e9135d84ed358af71fca1cfaa2247`。

`artifacts/manifest.sha256` 记录其他实验归档/input 的 hash；实际嵌套归档和输入不在本包，不能独立验证其文件内容或输入一致性。180/180 EXACT、42/42 构建契约、历史 target-sim、完整 stack audit 仍是 REPORTED；steps.tsv 的 `status=0,transport=0,ok=1` 仅验证记录的运行状态，不能替代原始 Tensor 字节。

## 2. 性能复算

### 2.1 最新 ABBA（VERIFIED-ARCHIVE）

`build/t512-softmax-opt-abba-20261218/{a1,b1,b2,a2}/prefill/raw/steps.tsv`；过滤 T=512,L=0,rep=1..5，(end_ns-start_ns)/1e6。每臂 10 个有效样本，先合并再 median。

| Arm | min ms | p50 ms | max ms |
|---|---:|---:|---:|
| A1 | 260.372709 | 265.934270 | 267.837761 |
| B1 | 258.382031 | 263.069219 | 266.000886 |
| B2 | 256.333594 | 262.845313 | 264.111094 |
| A2 | 253.491563 | 264.041146 | 265.734323 |
| A pooled | 253.491563 | 265.2717445 | 267.837761 |
| B pooled | 256.333594 | 262.957266 | 266.000886 |

Net -2.3144785 ms (-0.8725%)；A/B 有重叠，B<A 的两两比较为 72/100，不是 100 个独立实验或统计显著性检验。与 R5 399.301771 ms 相比 -136.344505 ms (-34.1457%)，1.5185x；与 R2 1645.857 ms 相比 6.2590x / -84.0231%。跨轮为历史对比，不作单因子因果归因。

同轮 next (T=1,L=512,rep1..5) pooled A p50 18.905521 ms，B p50 19.3014845 ms，+0.3959635 ms。仅观察，不认定回归原因；新宏为 T512 候选，需独立短/长 decode 复测，控制热状态和 DVFS。不要把 prefill 加速推广到 decode 或完整 LLM。

### 2.2 历史实验归档证据等级

| 优化 | A → B p50 ms | 净节省 ms | 本次证据 |
|---|---:|---:|---|
| SOFTMAX_DIRECT_LOOKUP | 400.706 → 400.800 | -0.094 | REPORTED, rejected |
| PROJ_BLOCKED_SOA | 401.802 → 395.069 | 6.733 | REPORTED |
| RMS_DYNAMIC_GUARD | 395.745 → 363.766 | 31.979 | REPORTED |
| INPUT_DYNAMIC_GUARD | 359.828 → 347.458 | 12.370 | REPORTED |
| QK_EPILOGUE_OPT | 347.683 → 344.412 | 3.271 | REPORTED |
| PROJ_PIPELINE | 343.869 → 310.126 | 33.743 | evidence report, no raw TSV |
| QK_PIPELINE | 310.290 → 284.668 | 25.622 | report lists individual rounded samples, reproducible median to rounding precision |
| RMS_HVX_SUM | 283.678 → 275.506 | 8.172 | report |
| RMS_OPT | 274.920 → 271.701 | 3.218 reported | report |
| SWIGLU_OPT | 271.356 → 267.776 | 3.580 | report |
| SOFTMAX_OPT | 265.271745 → 262.957266 | 2.314479 | VERIFIED-ARCHIVE |

Do not sum benefits across different controls. `ROPE_WORK` in projection pipeline now means tail join wall interval, NOT all requant compute or hardware utilization. QK nested legacy profiling fields mostly zero under pipeline; not proof work disappeared.

### 2.3 最新独立 profile

`b_profile/prefill/raw/profile.tsv` L=0 rep1..5, 19.2 MHz per supplied contract. Host steps p50 257.890573 ms (256.438125–262.134323). Distinct build, thermal conditions not locked; profile being faster is not negative profiling overhead.

| Exclusive stage | independent p50 ms |
|---|---:|
| PROJECT | 69.211 |
| SWIGLU | 34.369 |
| PREP (RMS) | 30.587 |
| QK_WORK | 24.242 |
| MIDDLE | 22.540 |
| SOFTMAX_WORK | 20.951 |
| BIAS_ROPE | 19.246 |
| AV_WORK | 13.864 |
| COMMIT | 12.498 |
| KV_CONVERT | 2.865 |
| ATTENTION (bias) | 2.843 |
| SCALE_MASK_WORK | 0.000 |

Nested: QKV_BIAS_WORK 66.996, ROPE_WORK 2.069, INPUT_CHECK 2.845, INPUT_ENCODE 3.315, RESIDUAL1/2 7.589/8.625, AV_PACK/HMX/READBACK/REQUANT 4.051/0.236/0.387/7.956 ms. Independent p50 not additive. HMX wrapper contains packing, copies, API, merge and possible contention; not physical HMX busy.

## 3. R5 closure matrix

| Finding | R6 status | Review evidence |
|---|---|---|
| R5-P1-01 direct write atomicity | PARTIAL | top-level commit remains after success; new asynchronous lifecycle requires tests and pointer race fix |
| R5-P1-02 RMS/Input qf32 guard | OPEN | dynamic magnitude-based margin better than fixed guard; proof gap and new reduction fallback mismatch |
| R5-P1-03 formal acceptance | BLOCKED | same input reference reported, missing QNN dump and formal device/decode package |
| R5-P2-01 unused stage | CLOSED-STATIC | fixed_prefill.c:233–237 and build.sh:212–213; 2.375 MiB allocation removed under NO_STAGE |
| R5-P2-02 direct path stats | PARTIAL | direct_range instrumented alternate branch, parallel stats intentionally prohibited; actual blocked/pipeline stats not measured |
| R5-P2-03 blocked SoA / pipeline | RETAIN candidate | source + evidence, new P1 concurrency issue |
| R5-P2-04 RMS optimization | RETAIN candidate after fixes | guard/sum/opt implemented, new P1 |
| R5-P2-05 QK | RETAIN candidate | head pipeline, 1.75 MiB qk_blocks added, stack risk |
| R5-P2-06 SwiGLU/Softmax | PARTIAL | Softmax saturation accounting bug |
| R5-P2-07 AV / Commit | OPEN | hmx_av still malloc/copy; see §7 |

## 4. P1 Findings (mandatory before production)

### R6-P1-01 — Projection publish rewrites a shared pointer while consumers read it

Status: **FAIL / VERIFIED-STATIC**. `src/fixed/dsp/fixed_prefill.c:695–740,745–765`; producer in `fixed_prefill_hmx.c:1194–1226`.

```c
const int idx = pipe->ready_chunks;
if (idx >= PROJ_PIPE_MAX_CHUNKS) return;
pipe->blocks = blocks; // ordinary write on EVERY publication
pipe->col_begin[idx] = col_begin;
pipe->col_end[idx] = col_end;
__atomic_store_n(&pipe->ready_chunks, idx + 1, __ATOMIC_RELEASE);
```

Consumers read `pipe->blocks` at lines 720/731 after acquire of the readiness counter. First publication is ordered with consumer reads, but a subsequent publication writes the same non-atomic pointer while workers may read it for an earlier chunk. A same-value write is still a conflicting memory access; the acquire/release on ready_chunks does not order a later producer write against an earlier consumer read. This is a C data race/undefined behavior under a concurrent execution, regardless of pointer equality or target aligned-store atomicity. Not a demonstrated device crash.

**Required fix:** make buffer pointer immutable for the entire job. Prefer initialize the stable blocks base before `fixed_pool_bg_begin`, or assign only on the first publication and require same pointer thereafter (worker cannot read before ready>0). Alternatively publish pointer per immutable descriptor. Maintain release/acquire for each descriptor and data. Make capacity exhaustion and wrong range an explicit producer error instead of silently dropping a chunk; today max ceil(4864/256)=19 <32 so not a current shape overflow. Validate monotonic coverage, count, alignment, and final expected end; on error still signal producer_done and join. Use atomic relaxed load for producer-owned counter or separate producer-local count for clarity. No need to make every tensor byte atomic; partitions are disjoint and published before read.

**Acceptance:** concurrent stress 3 consumers + producer (TSan on a portable model where available; target-sim and real device), force overlaps at every publication; sizes 128/896/4864, rows 64/256; no races, no lost/duplicate chunks, exact outputs, no deadlock. Add mutation that reintroduces pointer rewrites, detects contract violation. Validate actual target semaphore ordering and `__atomic` lowering. A/B rerun preserving 3 workers. Do not infer failure simply from a missing race detector result.

### R6-P1-02 — RMS_HVX_SUM changes the root and FP64 fallback does not use the original Oracle root

Status: **FAIL / REPRO-HOST (formula and actual Scalar Oracle)**. `fixed_prefill.c:383–395,433–481,495–545`; `fixed_kernels.c:344–374`.

Original scalar sum is sequential Binary64 `v=(code+offset)*scale; sum+=v*v`; new path computes exact integer centered square sum and `sum=(double)sum_sq*(scale*scale)` then sqrt. Mathematically equivalent, not necessarily Binary64 equivalent. For 896 terms and legal offsets the integer bound is safe: `896*65535^2 < 2^42`, every vector partial 16-bit limb accumulates at most `28*65535 <2^21`; reconstructing in uint64 is valid. But the floating reduction order and multiplication rounding differ. `rms_fallback_32` receives the NEW `root` and uses original output arithmetic only, not original reduction. Thus even a rejected lane may produce a different code. Dynamic guard only guarantees accepted estimates if proven relative to the original scalar expression; fallback also must use original root.

**Host reproduction** (synthetic legal finite parameters; not actual model dump): input all 896 codes=10000, in scale=.0334948 offset=-3852, output scale=.001073 offset=-28632, epsilon=1e-6, gamma=32.190000000379463, bias=0.

```text
gamma=32.190000000379463 exact=58632 new=58631.999999999927
rms rc=0 oracle_root=205.92603040242753 new_root=205.92603040242801 oracle=58632 fallback_floor=58631
```

Compiled actual `fixed_kernels.c` with host `cc -O2 -fno-fast-math -ffp-contract=off`. New-root fallback arithmetic reproduced independently; actual HVX qf32 predicate NOT executed. Near integer boundary the guard is expected to reject; irrespective of predicate, the claimed exact fallback is not exact under these inputs. Gamma is deliberately synthetic to expose the contract; no claim actual production gamma contains this value.

**Required fix:** lazy compute original sequential double root once per row when any lane needs exact fallback (or recompute entire row with fixed_rmsnorm). Pass exact root into every fallback in that row. If row-scale invalid or root under/overflow under new sum, fall back to full original row before returning error, according to documented input domain. Retain integer reduction for accepted lanes ONLY after proving margin includes error against original sequential root, including scale_sq rounding, sqrt, eps, gamma/bias conversion, qf32 operations and conversion. Exact root fallback alone does not prove accepted lanes. Test extreme scales/subnormals or explicitly constrain admissible range. Do not relax scalar oracle to integer root or widen tolerance.

**Proof checklist:** derive bound on original sum vs exact integer reduction (normal range, positive sums, n=896; account multiplication and summation error), propagate through sqrt and reciprocal, then through gamma and bias. `err = 24*2^-24*(|prod|+|bias_f|)+2^-12`, cap .25 is a heuristic until target qf32 rounding/conversion and computed bound rounding proved conservative. Demonstrate non-finite/underflow/saturation handling and valid parameter checks; use outward conservative margin or fallback. `INPUT_DYNAMIC_GUARD` (`fixed_kernels.c:75–160`) likewise needs independent proof for diff, inv_span, cancellation and conversion; no confirmed new input mismatch in this review. Guard `false_accept=0` on randomized, integer boundaries and actual dump; proof beyond sample tests. Report fallback ratio, exact-root recompute rows, worker stack and ABBA. Preserve current performance candidate until corrected version verified.

### R6-P1-03 — SOFTMAX_OPT accumulates pre-saturation probability words, inconsistent with packed panel

Status: **FAIL / VERIFIED-STATIC + REPRO-HOST scalar reference + DERIVED vector arithmetic**. `fixed_prefill_softmax.c:29–35,49–57,225–242,243–265`; AV consumer `fixed_prefill_hmx.c:1718–1725,2197`.

`probability_words(w,sum,reciprocal)` special case `sum == FIRST_WEIGHT (32768)` returns `w << 1`. When only one visible exponent is nonzero, top weight=32768 -> word=65536. `Q6_Vuh_vpack_VwVw_sat` stores 65535. In original vector_softmax this is safe because only packed code is consumed. New fused path computes `v_psum += lo+hi` BEFORE saturation, so panel->sums is 65536 instead of 65535 when winning lane is in full vector group. Tail path uses scalar saturated probability_code and has no such error. AV uses metadata in `(128+ve.offset)*probability_sum`, so an off-by-one sum can change requantized output.

Concrete test: visible=64, scores[0]=65535, remaining scores=0, exp scale=.00231513. Actual Host scalar table entries=4492; scalar probability[0]=65535, others=0, sum=65535. Source vector word sum=65536; packed sum=65535. With value encoding offset=-134, winning value code=134 (real zero), raw signed weight=6. Correct row correction cancels raw; incorrect metadata adds -6. Using the actual `fixed_product_code` with multiplier `(1/65536)*.0436175/.000116358`, out offset -34090: centered product=0 -> 34090, product=-6 -> 34089. This is an arithmetic counterexample, not a measured device mismatch.

**Fix:** derive row sum from exactly the codes stored to low/high planes. Cheapest candidate: in `probability_words` special case return `min(w<<1,65535)` (check other callers and prove normal case max<=65535), or clamp lo/hi before both pack and sum. Keep old scalar/vector Softmax semantics, no expansion of exp LUT. Add explicit valid panel shape/row/visible contract (see P2-05).

**Acceptance:** target-sim/device compare old dense Softmax + pack vs fused bytes AND sums, then AV output. Include top in full-vector lane 0/31/32/63 and tail, visible=1/63/64/65/127/128/511/512, ties, large delta causing exp zero, max code, nonzero v offset, all possible panel rows and tile starts, poisoned padding. Assert `panel->sums[head*64+row] == sum(unpack_u16(panel))`, correct zero tail. Add mutation to revert pre-saturation sum, test must fail. Re-run ABBA; SOFTMAX_OPT's 2.314 ms benefit is small relative to sample overlap, so if corrected version offers no reproducible gain disable this flag until justified.

### R6-P1-04 — Failure atomicity / ownership and formal production gate

Status: **PARTIAL static; BLOCKED actual fault injection**. `fixed_project.c:251–260,288–308,383–438`, `fixed_prefill.c:745–765,1198–1224`, `fixed_prefill_hmx.c:2451–2589`, `fixed_block.c:891–948`.

Positive: both pipelines signal producer_done and join on the paths after successful begin, even when HMX returns error. QK workers consume only ready heads and disjoint rows; producer writes correction-combined blocks before release; LUT/context stable until join. QK next advances only on both producer/consumer success. fixed_prefill_run calls attention_end before propagating status; all external stage copies after success; block length updates after output commit. These are good design properties, not proof of all error paths. QK writes internal scores directly, so do not advertise output transactional semantics for this private API. Worker pool destroy assumes no active job; synchronous dispatch doesn't reject overlap with background work; unknown bg_op silently routes projection. RPC/session serialization and QuRT semaphore acquire/release contract are not fully verifiable from supplied service-less bundle. Hardware completion semantics after HexKL errors also need SDK/simulator evidence before VTCM reuse/unlock.

Required: document/enforce single in-flight job per pool and block session (or synchronize); validate bg_op and helper count, no dispatch/destroy/reset with active job. Ensure worker completion even on error, exactly-once join, producer_done release before wait, reject reuse before join. Failure-injection matrix: begin failure, HMX pack/mm/readback error before first/after intermediate/last publish, worker compute failure, QK per-head failures, unavailable LUT or invalid key_sum fallback, AV failure, same-instance retry then next. Compare sentinel output and KV/length unchanged on failure, no stale projection/KV cache, no leaked resources and no hanging workers. Inject scheduling delay, not just a serial fake path. Check successful retry bit exact. Verify QuRT/HexKL semantics; caller must quiesce tasks before destroy/unlock. No public buffer commit until success; keep original failure status contract.

Formal gates: full `short`/`long` decode, `test_fixed_prefill_hmx.sh` and `test_fixed_prefill_kernels.sh` (restore hidden_short.f32 fixture), raw independent CPU final tensors and representative intermediate tensors, QNN dumps where required, actual stack audit, locked frequency if authorized, full identity/ELF/output hashes. P1 fixes must be remeasured; do not assume 262.957 remains exact after fixes.

## 5. Stack review — R6-P2-01 (high, escalate if audit fails)

Reported main/worker: no-profile 6920/8192 B and 3240/4096 B; profile 7096/8192 and 3240/4096; memory trace 8040/8192 and 3240/4096, main margin **152 B**. Not independent stack audit: full audit, ELF, call graph and stack tool not included. The supplied disassembly excerpt shows `fixed_prefill_rms_part` `allocframe(#0xb00)` at 96d4 (2816 B frame before additional chain/alignment), spills/reloads at 9cd8/9ce4, 9cf4/9d4c etc; RMS_OPT may reduce total frame relative to prior version, not eliminate all HVX spills. `fixed_prefill_hmx_qk_score_pipelined` calls `hmx_qk_impl` at 12490/124f4, consistent with reported overlapping fallback stack chain.

Action: separate preflight/eligibility and pipeline producer function, choose old QK path in caller or return explicit NOT_APPLICABLE before bg_begin. Avoid calling heavy fallback from within heavy producer frame. Preserve dump/mutation fallback and no partial work before selecting. Check disassembly/tail call rather than assuming source refactor saves 1040 B. Require full stack audit with indirect/external paths (including vsnprintf) and high-water/canary on real device; user-configured budget, aim >=512 B diagnostic margin as engineering target not hardware rule. Do not add logging to deep worker/prod path until addressed.

## 6. Memory trace and architectural analysis

`build/t512-r6-memtrace-run-20261218/prefill/raw/memory-stages.tsv`, rep1: 32 records (8 tiles ×4 stages). Independent memtrace host p50 264.664323 ms (261.608750–265.211823), not same build as ABBA. Counts are logical bytes at instrumented interfaces, not total DDR traffic or VTCM occupancy.

| Stage | activation_write MiB | weight_write MiB | readback MiB |
|---|---:|---:|---:|
| QK | 0.875 | 1.96875 | 15.75 |
| Score / Softmax | 0 | 0 | 0 |
| AV | 3.9375 | 1.96875 | 3.50 |
| Total | 4.8125 | 3.9375 | 19.25 |

Totals 28 MiB, unchanged aggregate from earlier trace convention; score/softmax zeros mean counters not instrumented for their logical accesses, not zero memory traffic. QK pipeline adds `14*64*512*4=1.75 MiB` persistent qk_blocks (`fixed_prefill_hmx.c:910–911`) besides producer/consumer context. Projection keeps shared int32 full partial; publishes 256-col chunks to existing h->sum without extra full intermediate allocation. This is an explicit throughput/memory tradeoff. Do not remove workspace blindly. Potential ring buffers require consumers' release acknowledgements, backpressure, lifetime proofs and concurrency benchmarks.

## 7. P2 improvement backlog (after correctness)

### R6-P2-02 — Projection producer critical path (69.211 ms)

`fixed_prefill_hmx.c:1156–1229`: 3 consumers, HMX producer copies weights through HVX, loops K and two byte planes, reads back and merges. `QKV_BIAS_WORK`=66.996 ms measures producer wall interval (including concurrency/packing/merge), join tail=2.069 ms; cannot claim 95% physical HVX occupancy or exact overlap of work from this ratio. First isolate producer phases via batch markers: activation_pack, weight_copy, K-loop/completion, readback, merge, publish and tail. Worker-side active/spin/wait and chunk timestamps separate diagnostic build. Keep producer/consumer rows and column alignment; compare chunk 128/256/512 with identical correctness. Test prefetch/async DMA and weight ping-pong only if documented hardware support and capacity. Reuse QKV/Gate-Up packing already implemented. No HMX precision changes. Record VTCM requests and actual grants; use no-profile ABBA for performance. Avoid optimizing consumer tail by reducing 3 workers without evidence.

### R6-P2-03 — RMS/SwiGLU (30.587 / 34.369 ms)

After P1-02, measure exact-root fallback rows, lane histogram, per-row work and guard cap rejects separately. Focus on reducing duplicate work and register pressure, not arbitrarily shrinking guard. In disassembly excerpt RMS and SwiGLU still have vmem(r29+...) accesses; not all are spills (some explicitly allocated scratch). SwiGLU `SWIGLU_OPT` still has scalar table lookups and cold fallback. Experiment LUT locality and small code-domain tables only if exact equivalence exhaustive for full table (or separately approved approximation); compare register lifetimes, unrolls and tail code. Do not redo R5 projection whole-vector fallback work; current production fallback distribution must be measured separately if needed.

### R6-P2-04 — QK producer / GQA and memory

QK_WORK 24.242 ms post-pipeline. `fixed_prefill_hmx.c:2505–2581`: each group prepares packed K, each of 7 query heads reuses packed storage but HMX weight loading occurs per tile/head. `qk_blocks` stores full head stride 512; worker only reads visible prefix. Investigate head/tile grouping, weight residency, avoiding unnecessary padded blocks and compact workspace; preserve per-head row ownership, causal mask semantics, exact score-table composition, publish only complete data. Max raw signed plane reconstruction bound safe for K=64 with verified U8/U16 ranges; key_sum must correspond to actual key, not just lie in range. No data race found in the head-ready protocol under single-session ownership. Avoid pushing bigger buffers to VTCM without actual available capacity. Add separate read/write logical counters for qk_blocks and consumer scores.

### R6-P2-05 — Softmax panel contracts / stats

`fixed_prefill_softmax_av_pack` at 171–176 validates pointers to panel and scratch, but not panel->bytes/sums, head/row bounds, first multiple of 64 or `visible==first+row+1`. In current call path fixed_project.c:164–184 supplies valid values, so not a demonstrated internal OOB. Make it private with documented preconditions or validate once before parallel dispatch; invalid combinations should not lead to OOB writes. Note the uint32_t stores through uint16_t pointers in QK/SwiGLU/Softmax must have alignment and compiler aliasing contract; prefer memcpy/validated codegen where needed. Instrumentation for `project_soa_blocks_direct_range` under PROJECT_STATS bypasses BLOCKED_SOA and parallel rows compile guard disallows stats; report separately from production rather than pretending diagnostic stats measure identical blocked pipeline. Add per-worker diagnostic counters if genuinely needed, no globals shared by workers.

### R6-P2-06 — AV workspace and Commit

`fixed_prefill_hmx.c:2753–2789`: per tile stage=64*896*2=114688 B=112 KiB malloc, success copy and free; 8 allocations/call and 0.875 MiB copy (1.75 MiB logical read+write). AV_ZP0 avoids prefix allocation for offset=0. Preallocate stage once at create (respect reverse cleanup and failure injection), or define private direct path like QK while keeping public transactional contract. `fixed_block.c:924–946` still re-narrows K/V to stateful encoding and recomputes sums; don't alias prefill narrowed buffers without comparing stateful scales/offsets/layout/capacity. Profile commit subdivisions and avoid speculative changes. AV_WORK 13.864 ms and COMMIT 12.498 ms, therefore lower priority than producer/RMS/SwiGLU. Keep error atomicity.

## 8. Host reproduction and exact commands

Attached `r6_review_probe.c` reproduces RMS scalar boundary and Softmax/AV arithmetic. From extracted bundle root:

```sh
cc -O2 -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections \
  -Wl,--gc-sections -I src/fixed/dsp /path/to/r6_review_probe.c \
  src/fixed/dsp/fixed_kernels.c src/fixed/dsp/fixed_prefill_softmax.c -lm -o /tmp/r6_probe
/tmp/r6_probe
```

Observed output (host compiler; different FP implementation may need adjacent gamma values, probe searches nextafter):

```text
gamma=32.190000000379463 exact=58632 new=58631.999999999927
rms rc=0 oracle_root=205.92603040242753 new_root=205.92603040242801 oracle=58632 fallback_floor=58631
softmax rc=0 entries=4492 p0=65535 scalar_sum=65535 model_vector_words_sum=65536 packed_sum=65535
av zero centered: correct=34090 bad=34089 multiplier=0.0057198493608827386
```

This is a diagnostic counterexample generator, not a pass/fail target harness. It calls real host Scalar Oracle; the changed RMS root and vector words/sum are mathematical models, not execution of actual HVX functions. Port cases into target-sim and actual device tests; require failure of old candidate and pass after fix. No TSan or hardware tests executed in this review.

## 9. Execution Backlog / Definition of Done

| Order | ID | Owner Skill | Required deliverable |
|---|---|---|---|
| 1 | R6-P1-01 | HMX + runtime + reviewer | immutable publication, coverage/atomicity tests |
| 2 | R6-P1-03 | HVX + quantization | saturated panel sum, fused bytes/sums/AV differential + mutation |
| 3 | R6-P1-02 | quantization + HVX | exact-root fallback, target guard proof and boundary test |
| 4 | R6-P1-04 + P2-01 | runtime + reviewer | async fault matrix, ownership, diagnostic stack margin, formal gates |
| 5 | re-freeze baseline | performance | corrected same-snapshot no-profile ABBA + profile + identity |
| 6 | R6-P2-02 | HMX + performance | producer subphase evidence/chunk tuning |
| 7 | R6-P2-03/04 | HVX + HMX | RMS/SwiGLU/QK independently benchmarked |
| 8 | R6-P2-05/06 | runtime | explicit panel/diagnostic contracts, AV/commit improvements |

Tests to add: multi-chunk publish race stress; exact-root fallback regression with actual scalar accumulation; one-hot Softmax saturation and panel sum; AV zero-point correction; all pipeline early/late failures and retry; default/dynamic route isolation; full build matrix (invalid macro combinations, diagnostic vs production); target stack high water; same-input raw byte compares. Use immutable input/output hashes and a verified candidate build manifest; store raw steps and diagnostics, not just summary docs.

Quality gates: G0 source/flags/dependencies consistent; G1 host + Hexagon compilation; G2 independent Oracle and mutation tests, no false accept, exact panel sum; G3 target-sim and real device concurrency/atomicity; G4 full prefill/next plus short/long and QNN dump (unverified until provided); G5 stack/ABBA/performance without regression beyond explicitly approved tolerance; G6 independent reviewer signoff. No production default promotion while P1 open. Candidate may be retained for research with explicit flags and limitations.

## 10. R7 performance roadmap (after P1)

Do not impose an arbitrary promise to reach 200 ms. R6 profile indicates producer 69.211 ms is the largest exclusive stage; next SwiGLU 34.369, RMS 30.587, QK 24.242, Softmax 20.951. The path to 200 ms requires ~63 ms further reduction from frozen no-profile baseline; use as exploratory budget only, not sum of independent p50 or forecast. Prioritize producer measurement, RMS proof/fallback costs, SwiGLU actual table locality, then QK/Softmax and memory. A failed experiment is evidence; no code merge solely on a smaller median of overlapping samples. Avoid doubling workspace/stack without proof of benefit.

## 11. Agent Handoff format

For each finding:

```text
Finding ID / Status:
Source revision + modified file/line:
Current evidence & preconditions:
Root cause / hypothesis:
Numerical contract and proof (if applicable):
Change & fallback/ownership behavior:
Host/Target-Sim/Device test commands + raw logs:
Mutation + fault injection result:
Build identity/ELF/flags + input/reference hashes:
Stack audit / high water:
No-profile ABBA raw paths and pooled stats:
Profile field definitions and diagnostics:
Unverified items / blockers:
Decision RETAIN / REJECT / BLOCKED:
```

Review execution scope: archive hash, source/flag verification, raw TSV statistics, memory trace, partial disassembly and static source audit, host counterexample probe. Not performed: full target rebuild, raw tensor comparisons, target-sim or device fault tests, full static stack audit, locked-frequency test. No verified production weights were supplied; the synthetic counterexamples demonstrate contract risks, not current actual model errors.
