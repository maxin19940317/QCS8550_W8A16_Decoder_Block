# SM8550 W8A16 Decoder Block — R15 执行交接报告（2026-12-21）

> **证据契约**：严格遵循 V0.2.0 / V0.3.0 证据分级规范，分离**证据类型**（`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`）、**验收状态**（`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`）与**实验决定**（`RETAIN / REJECT / DEFER`）。
> **生产发布门禁声明**：因 `R14-P1-04`（QNN 17-node 完整 dump 与严格 `--require-external-budgets` 运行时栈预算）及生产默认标志评审尚未闭环，**本轮严禁晋级生产默认路径**。`60 ms P50` 仅作为研发探索预算，绝不作为性能承诺。

---

## 1. 冻结基线台账与 R15 候选定级（历史基线全部保留，不得覆盖）

| 阶段 / 候选 | 工作点 / 标志 | T512 P50 (ms) | T1 Next P50 (ms) | 决定 / 状态 | 证据类型 |
|---|---|---:|---:|---|---|
| R9 回退基线 | `MAX/MASK + COPY4` | `80.870521` | — | 保留回退基线 | `REPORTED` |
| R10 回退基线 | `MAX/MASK + DMA_SYNC` | `71.461224` | — | 保留回退基线 | `REPORTED` |
| R11 回退基线 | `MAX/MASK + DMA_SYNC + ACTPAR` | `68.974505` | — | 保留回退基线 | `REPORTED` |
| R12 冻结基线 | `MAX/MASK + DMA_SYNC + ACTPAR + SWIGLU_VTCM_LUT` | `62.107474` | — | 不可变工程基线 | `REPORTED` |
| R12 冻结基线 | `TURBO/MASK + DMA_SYNC + ACTPAR + SWIGLU_VTCM_LUT` | `69.775677` | — | 不可变工程基线 | `REPORTED` |
| R14 硬化 Base | `MAX/Base` / `TURBO/Base` | `62.313750` / `69.822865` | — | 保留对照基线 | `REPORTED` |
| R14 冻结候选 | `MAX + QK_VTCM_LUT` | `61.481432` | — | 冻结历史候选 | `REPORTED` |
| R14 冻结候选 | `TURBO + QK_VTCM_LUT` | `69.039088` | — | 冻结历史候选 | `REPORTED` |
| **R15 主保留候选** | **`MAX + QK_VTCM_LUT + COMMIT_OPT`** (`r15-max-qk-commit`) | **`60.340364`** | **`6.469140`** | **`RETAIN`（全栈并发/Formal/180s热稳态闭环）** | `RAW` (`2×ABBA`, `288/288 EXACT`) |
| **R15 主保留候选** | **`TURBO + QK_VTCM_LUT + COMMIT_OPT`** (`r15-turbo-qk-commit`) | **`67.309662`** | **`7.142708`** | **`RETAIN`** | `RAW` (`2×ABBA`, `288/288 EXACT`) |
| **R15 独立正向项** | `MAX + QK_VTCM_LUT + AV_REQUANT_MERGE` (`r15-max-qk-av-merge`) | `60.997395` | `6.424010` | **`RETAIN`（单因子 `-0.468 ms`）** | `RAW` (`2×ABBA`, `288/288 EXACT`) |
| **R15 探索叠加候选** | `MAX + QK_VTCM_LUT + COMMIT_OPT + AV_REQUANT_MERGE` | **`60.269818`** | `6.417995` | **`DEFER`（待补独立并发/Formal）** | `RAW` (`2×ABBA`, `288/288 EXACT`) |
| **R15 探索叠加候选** | `TURBO + QK_VTCM_LUT + COMMIT_OPT + AV_REQUANT_MERGE` | **`67.246901`** | `7.262734` | **`DEFER`（待补独立并发/Formal）** | `RAW` (`2×ABBA`, `288/288 EXACT`) |

**保持 `REJECT`（本轮未重复实施）**：`PROJ_QKVO_VTCM`、`RMS_FALLBACK_OPT`、`AV_ROW64_OPT`、`SOFTMAX_VTCM_LUT`、R13 `AV_EPILOGUE_OPT`、`DMA_ASYNC`、`EXACT_ROOT_ONCE`、`LUT8`、`GROUP8`、`CHUNK512`、`COPY8`、单线程 `PROJ_TILE_FUSE`。

---

## 2. 单一源码快照与构建身份（`PASS` / `0 mismatch`）

- **冻结快照清单**：`build/r15-phase1-20261221/frozen-source.sha256`（`346` 个受控源码/脚本/测试文件，基线 commit `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee` + R15 受控修改）。
- **验证脚本**：`.agents/skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py verify`。
- **结果**：`status=PASS`，worktree `0` mismatch；全部 **11 个** R15 目标构建（每项 26–29 个源码文件）+ TSan（`199` 文件）均 **`0` mismatch**，归档于 `build/r15-phase2-20261221/r15-final-all11-verify.json`。
- **Dynamic 路线零回归**：`r15-dynamic-default` 对照 `build/r6-dynamic-default-20261218-203429` 共 **`114/114` 函数反汇编 0 diff**（`build/r15-phase2-20261221/r15_dynamic_and_stack_audit.json`）。
- **关键 `skel.so` SHA-256**：
  - `r15-max-qk-vtcm`: `07f408ef2cba75f265fb90b4e8b4d1de3eb291a2a92ea7927cf0d44f6b8a0fb3`
  - `r15-max-qk-commit`: `a3215f5795dffbe83b997daaa721faef226e9fa33d3143eecd82652f7a8c3b6c`
  - `r15-turbo-qk-vtcm`: `f622e8a75f4a86b4c0605807d5813cad23dae7d8499505dac93351a764cd587c`
  - `r15-turbo-qk-commit`: `40b0dbb9b678f4c941797adfddfd5f0af6f091c2a7150adc6aaa2580030725e9`
  - `r15-max-qk-av-merge`: `8cdfc89eb1ea14c9b3f7a2d6a858f025c5a8dd4ef41d7bb449180052b0cb6e33`

---

## 3. Phase 1：正确性与验证闭环

### 3.1 `R14-P1-01`：`FIXED_THREADS` QuRT Join 与 `DECODER_BLOCK_FIXED_HMX_PROJ` 生命周期（`PASS`）
- **SDK 契约核实 (`STATIC`)**：核实 `Hexagon_SDK/6.6.0.0/rtos/qurt/computev73/include/qurt/qurt_thread.h:864-891`，确认 `qurt_thread_join` 返回 `QURT_EOK (0)` 或 `QURT_ENOTHREAD` 均表示线程已退出；其余返回码不得释放 `w->stack` 或销毁信号量。
- **源码修改**：
  - `src/fixed/dsp/fixed_project.{h,c}`：新增 per-worker `state`（`0=STOPPED / 1=RUNNING / 2=EXIT_REQUESTED`）与 `cleanup_pending`；`fixed_projector_destroy` 仅在 `jrc == QURT_EOK || jrc == QURT_ENOTHREAD` 时释放栈与信号量，失败则置 `cleanup_pending=1` 返回 `-1` 且重试不重复 `qurt_sem_up`；`fixed_projector_create` 回滚失败保留 `*out` Owner；`dispatch` / `fixed_pool_bg_begin` 拒绝 `cleanup_pending` 实例。
  - `src/fixed/dsp/fixed_block.c`：`fixed_block_create` 无条件检查 `fixed_projector_cleanup_pending`；`DECODER_BLOCK_FIXED_HMX_PROJ` 路径在 `run_one` 已提交后遇 `unlock` 故障时诚实返回 `DECODER_BLOCK_OK`（`length = expected + 1`）同时置 `FIXED_BLOCK_CLEANUP_PENDING` 毒化后续所有调用立即返回 `DECODER_BLOCK_ENGINE_FAULT`；未提交失败遇 `unlock` 故障返回 `DECODER_BLOCK_ENGINE_FAULT` 且 `length` 不变。
- **验证证据 (`RAW`)**：
  - `build/r15-phase1-20261221/test_r15_p1_01_threads_and_hmx_proj.py` → `R15_P1_01_PASS`：
    - Suite A (`-DFIXED_THREADS`)：`SUITE_A_FIXED_THREADS_PASS`；2 项 mutation（`FIXED_PROJECTOR_MUTATION_IGNORE_JOIN_FAIL`、`FIXED_PROJECTOR_MUTATION_DROP_FAILED_CREATE_OWNER`）`2/2 CAUGHT`。
    - Suite B (`-DDECODER_BLOCK_FIXED_HMX_PROJ`)：`SUITE_B_HMX_PROJ_LIFECYCLE_PASS`（覆盖构造回滚 `CLEANUP_PENDING` 重试、post-commit unlock 故障诚实回报+后续拦截、pre-commit 错误+unlock 故障）。
  - 4 层构造与清理链复跑：`R13_P1_01_FULL_4LAYER_MATRIX PASS`，`6/6` mutation `CAUGHT`。
  - 冻结快照 TSan (`build/r15-phase1-20261221/tsan-r15`)：`FIXED_HOST_TSAN PASS (Host only; HMX/HAP test doubles)`，`0` data race。

### 3.2 `R14-P1-02`：生产 QK 流水线 Hexagon v73 差分/Mutation 与真机并发（`PASS`）
- **Hexagon v73 生产 QK 流水线验证 (`RAW`)**：
  - 脚本：`build/r15-phase1-20261221/test_r15_p1_02_qk_prod_pipeline_v73.py`（真实 `hexagon-clang -mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx` + `hexagon-sim --mv73` + 真实 256 KiB VTCM 页映射 `add_translation_extended`）。
  - 覆盖真实 `fixed_prefill_qk_pipeline_worker` + `qk_cache_codes`：Gather64、Gather32 duplicate-pair、Causal partial tail (`visible = 1..64, 65..128, 449..512`)、LUT miss 边界（`-16385, -16384, 16383, 16384, INT32_MIN, INT32_MAX` 及高低 32-lane 半边独立 miss）、masked sentinel `0xA5A5`、4-worker 独立 128B scratch `0xA5` guard band、Softmax 前直接 score 对比 Scalar Oracle（0 mismatch）、以及缓存身份刷新。
  - **6/6 生产 QK Mutation 全捕获**：`QK_DROP_VDEAL`、`QK_BAD_32_PAIR`、`QK_BAD_BOUNDS`、`QK_WRONG_SCRATCH_IDX`、`QK_BYPASS_CAUSAL_TAIL`、`QK_STALE_LUT`。
- **真机 QCS8550 Multi-PD / Multi-Session 并发验收 (`RAW`)**：
  - 使用硬化版 `.agents/skills/npu-runtime-engineer/scripts/target_concurrency_vtcm_probe.c`（校验 `iters > 0` 与全部 IPC `read_exact/write_exact/waitpid`），在 QCS8550 实测三套构建（`build/r15-phase2-20261221/target-concurrency-vtcm-summary.json`）：
    - `r15-max-base`: `multi_pd_admitted=1, same_pd_admitted=1, load0_ms=847.408, overall=PASS`
    - `r15-max-qk-vtcm`: `multi_pd_admitted=1, same_pd_admitted=1, load0_ms=851.961, overall=PASS`
    - `r15-max-qk-commit`: `multi_pd_admitted=1, same_pd_admitted=1, load0_ms=839.522, overall=PASS`

### 3.3 `R14-P1-03` & `R14-P1-04`：Formal `short+long`、QNN 17-node Dump 与 Runtime Stack
- **Formal `--scenes short long` + `summarize.py` (`RAW`)**：
  - 在 `r15-max-qk-vtcm` 与 `r15-max-qk-commit` 均独立执行，对照 `artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz`：
    - `bundle=PASS`、`collection=PASS`、`device=PASS`、`inputs=PASS`、`6/6` numeric `PASS`（`short.hidden_out rel_l2=0.00497226`, `long.hidden_out rel_l2=0.00153943`）、`2/2` repeat `PASS`（`reps=6`）。
    - **`build=FAIL` (`build flags differ from the route`)、`acceptance=FAIL`（`rc=1`）均诚实保留，未放宽门禁**。
- **Runtime Stack 审计 (`STATIC`)**：
  - 全部 9+2 个 R15 构建的 linked-image 直接调用链均在预算内（`r15-max-qk-commit`: 主入口 `5832 B <= 8192 B`、worker `3280 B <= 4096 B`）。
  - 严格模式 `--require-external-budgets` 全部诚实返回 `rc=2`（`runtime_stack_status=UNVERIFIED`，因 SDK/libc 外部符号缺乏经验证栈预算）。
- **QNN 17-node 完整 Dump (`BLOCKED / NOT RUN`)**：本轮未新增外部 QNN 17-node 完整 dump 采集，保持未闭环阻塞项，**不得宣称 QNN bit-exact 或晋级生产默认路径**。

---

## 4. Phase 2：Skill 修复、热点单因子实验、Decode 对照与持续热稳态

### 4.1 `R14-P2-01`：Skill `profile_tsv.py` CLI 契约修复与双套件验收（`PASS`）
- 修复 `.agents/skills/sm8550-npu-development/scripts/profile_tsv.py`：统一使用规范 `--kv-length`（对应列 `L`），拒绝 `--layer`；同步更新 `.agents/tests/test_tools.py` 与 `.agents/VALIDATION.md`，刷新 `.agents/manifest.sha256`（`139/139 match, 0 mismatch`）。
- 双套件实测：`PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -s .agents/tests -v`（**`19/19 OK`**）+ `tests/common/unit/test_profile_tsv.py`（**`3/3 OK`**）+ 完整仓库 `tests/run_all.sh`（**`304/304 Python + 全部 C 测试 OK`**）。

### 4.2 热点单因子 `2×ABBA` 实验（同一冻结快照，全部 `288/288 EXACT`）

| 实验项 | A 组 (`p50 ms`) | B 组 (`p50 ms`) | T512 Delta (ms / %) | T1 Next A vs B (ms) | Paired A vs B (ms) | 决定 |
|---|---:|---:|---:|---:|---:|---|
| **H1a (`COMMIT_OPT` MAX)** | `r15-max-qk-vtcm`: `61.169688` | **`r15-max-qk-commit`: `60.340364`** | **`-0.829324` (`-1.356%`)** | `6.490286` vs `6.469140` | `67.599584` vs `66.837864` | **`RETAIN`** |
| **H1b (`COMMIT_OPT` TURBO)** | `r15-turbo-qk-vtcm`: `68.386562` | **`r15-turbo-qk-commit`: `67.309662`** | **`-1.076900` (`-1.575%`)** | `7.049114` vs `7.142708` | `75.657161` vs `74.588047` | **`RETAIN`** |
| **H2 (`AV_REQUANT_MERGE` MAX)** | `r15-max-qk-vtcm`: `61.465807` | **`r15-max-qk-av-merge`: `60.997395`** | **`-0.468412` (`-0.762%`)** | `6.437474` vs `6.424010` | `68.097214` vs `67.602214` | **`RETAIN`** |
| **H3a (组合 MAX)** | `r15-max-qk-commit`: `60.515572` | `r15-max-qk-commit-avmerge`: `60.269818` | `-0.245754` (`-0.406%`) | `6.398672` vs `6.417995` | — | **`DEFER`** |
| **H3b (组合 TURBO)** | `r15-turbo-qk-commit`: `67.387605` | `r15-turbo-qk-commit-avmerge`: `67.246901` | `-0.140704` (`-0.209%`) | `7.050911` vs `7.262734` | — | **`DEFER`** |

- **诊断 Profile 归因 (`RAW`)**：`r15-diag-max-qk-vtcm` → `r15-diag-max-qk-commit` 中，`COMMIT` 阶段独立 p50 由 `2.714479 ms` 降至 **`1.413594 ms`**（`-1.300885 ms`, `-47.92%`）。
- **页边界感知 VTCM 观测 (`RAW`, `runtime.tsv`, `vtcm_query_rc=0`)**：`vtcm_plan_bytes = 2,876,416 B` (`2.743 MiB`)，`vtcm_total_bytes = 8,388,608 B` (`8.000 MiB`)，`vtcm_avail_bytes = 4,194,304 B` (`4.000 MiB`)，确认硬件按 `4 MiB` 页边界实际占用 `4 MiB`（页内余量 `1.257 MiB`），绝不等同于 `2.743 MiB` 负载字节。

### 4.3 `R14-P2-02`：序列级 `short/long` Decode 对照（`RAW`，严禁轻率归因噪声）
- **`r15-max-base` vs `r15-max-qk-vtcm`**：
  - `short` (`10 seqs, 5120 steps`, `nsp 36.0-37.6 °C`)：序列总耗时 `3178.1818 ms` vs `3168.8106 ms`（`-0.295%`），单步 p50 `6.1435` vs `6.1270 ms`（`-0.268%`）。
  - `long` (`10 seqs, 1280 steps`, `nsp 36.8-38.0 °C`)：序列总耗时 `2215.9891 ms` vs `2276.7016 ms`（**`+2.740%`**），单步 p50 `17.2411` vs `17.4055 ms`（**`+0.954%`**）；其中 `a1=2195.57`, `b1=2268.67`, `b2=2280.84`, `a2=2253.51 ms`（同变体 `a1→a2` 漂移 `+57.94 ms`）。因存在可复现正向偏移，**本轮诚实标为未解漂移（`UNRESOLVED_LONG_DECODE_DRIFT`），绝不宣称为已证实的噪声**。
- **`r15-max-qk-vtcm` vs `r15-max-qk-commit`**：
  - `short`：序列 `3185.9515` vs `3170.5189 ms`（`-0.484%`），单步 `6.1773` vs `6.1416 ms`（`-0.579%`）。
  - `long`：序列 `2415.9095` vs `2263.5118 ms`（`-6.308%`），注：`a2` 臂（`2498.61 ms`）出现会话级漂移，不宣称 `COMMIT_OPT` 带来 Long Decode 真实加速。

### 4.4 `R14-P2-04`：硬化版 `180 s + 120 s` 统一 `CLOCK_MONOTONIC` `1.000 Hz` 持续热稳态（`PASS`）
使用硬化版 `.agents/skills/npu-power-engineer/scripts/ondevice_thermal_monotonic.c` 与 `analyze_sustained_monotonic.py` 在 `r15-max-qk-commit` 实测（`build/r15-phase2-20261221/r15-sustained-monotonic-1hz-r15-max-qk-commit.json`）：
- **180 s 持续 Prefill+Next**：`span=180.0299 s`, `duty=97.566%`, `n=2597` 次测量 T512，**`p50=60.5919 ms`, `p95=61.8809 ms`, `p99=62.6293 ms`**；6 个 30s 窗口 p50 稳定在 `60.506–60.642 ms`（无热降频）；`same_clock_overlap=100.0%`, `effective_hz=1.0000 Hz`, `median_dt=1.000049 s`, `max_dt=1.000969 s`, `nsp=34.4 -> 49.1 °C`, `read_errors=0`, `missed_deadlines=0`, `batt_valid=184/184`。
- **120 s 持续 Decode**：`span=120.8662 s`, `duty=99.623%`, `n=18944` tokens，**`p50=6.1507 ms`, `p95=6.9872 ms`, `p99=8.1519 ms`**；`same_clock_overlap=100.0%`, `effective_hz=1.0000 Hz`, `nsp=41.2 -> 44.8 °C`, `read_errors=0`, `missed_deadlines=0`, `batt_valid=124/124`。
- **供电边界声明**：USB 连接 ADB 会话期间电池净电流仅反映充放电净流，**严禁解释为整机或 NPU 功耗**；真实整机/电池功耗分析仍需离线脱线电池会话（`UNVERIFIED`）。

---

## 5. 验收状态总表与未闭环限制

| 项目 | 验收状态 | 说明 |
|---|---|---|
| `R14-P1-01` (`FIXED_THREADS` & `HMX_PROJ` 生命周期 + Mutations) | **`PASS`** | Suite A/B + 4-Layer + 8 Mutations + TSan 全通过 |
| `R14-P1-02` (QK 生产流水线 v73 差分/6 Mutations + 真机并发) | **`PASS`** | Hexagon v73 6/6 Mutations + QCS8550 3 变体 Multi-PD 并发 PASS |
| `R14-P1-03` (QK / Commit 候选 Formal `short+long` 归档) | **`FAIL` (诚实保留)** | `bundle=PASS`, `6/6` numeric, `2/2` repeat; `build=FAIL` / `acceptance=FAIL` |
| `R14-P1-04` (QNN 17-node Dump + Strict External Stack Budgets) | **`BLOCKED / UNVERIFIED`** | 外部 SDK/libc 栈预算缺失 (`rc=2`)；未采集 QNN 17-node 完整 dump |
| `R14-P2-01` (`profile_tsv.py --kv-length` + 双套件 + `VALIDATION.md`) | **`PASS`** | `.agents/tests` 19/19 + `test_profile_tsv.py` 3/3 + `tests/run_all.sh` 全 PASS |
| `R14-P2-02` (Long Decode 序列级对照) | **`PASS` (发现未解漂移)** | 完整序列级对照完成，诚实保留 `+2.74%` 未解漂移 |
| `R14-P2-03` (页边界感知 VTCM 观测) | **`PASS`** | 实测 `2.743 MiB` 负载对应 `4.000 MiB` 硬件页占用 |
| `R14-P2-04` (硬化版 `180s+120s` `CLOCK_MONOTONIC` 热稳态) | **`PASS`** | 0 missed / 0 read errors / 100% 重叠；脱线电池功耗 `UNVERIFIED` |
| **生产默认路径晋级** | **`BLOCKED`** | `R14-P1-03` (`build=FAIL`) 与 `R14-P1-04` 未闭环前严禁晋级 |
