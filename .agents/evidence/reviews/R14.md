# SM8550 W8A16 Decoder Block — R14 执行交付报告（Handoff）

- **日期**：2026-12-21
- **仓库基线**：`HEAD = 7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`（`qnn_aligned_fixed_a16_v1` 单层量化 decoder block；不声称完整模型 token 吞吐）
- **目标硬件与工具链**：QCS8550 / SM8550（`kalama`，`soc_id=603`，Hexagon v73，Android 13 `TKQ1.231222.001/328`），Hexagon SDK `6.6.0.0`，Hexagon Tools `19.0.07`，Android NDK `r25c`
- **冻结源码快照**：`build/r14-phase1-20261221/frozen-source.sha256`（`346` 个 `src/`、`scripts/`、`tests/`、`tools/` 文件；所有 13 套 R14 目标构建与 `tsan-r14` 均在冻结后构建并校验 `0` mismatch）
- **生产默认路径晋级状态**：**BLOCKED**（`formal` 的 `build` 门禁与 `stack_audit.py --require-external-budgets` 外部符号栈预算门禁尚未满足正式发布条件；未修改生产默认宏，未自动修改 `.agents/` Skill Library）

---

## 1. 基线冻结与独立登记总览

严格遵循不可变基线约束，本轮保留全部历史基线不被覆盖，并将 R14 结果独立登记：

| 类别 | 变体 / 标识 | MAX T512 P50 (ms) | TURBO T512 P50 (ms) | 证据类型 | 实验决定 / 状态 |
|---|---|---:|---:|---|---|
| **R12 冻结工程基线（不可变）** | `MAX/TURBO + MASK + DMA_SYNC + ACTPAR + SWIGLU_VTCM_LUT` | `62.107474` | `69.775677` | `RAW`（历史冻结） | **FROZEN BASELINE** |
| **历史回退基线（不可变）** | R11 / R10 / R9 | `68.974505` / `71.461224` / `80.870521` | `79.822187` / — / — | `RAW`（历史冻结） | **ROLLBACK BASELINES** |
| **R13 硬化候选观测（独立登记）** | `r13-max-base` / `r13-turbo-base` | `62.299401` | `70.473906` | `RAW`（历史观测） | 历史观测（已恢复快照） |
| **R14 硬化基线（单一冻结快照）** | `r14-max-base` / `r14-turbo-base`（`corner-turbo-vs-max-base` 2×ABBA） | `62.313750` | `69.822865` | `RAW`（本轮实测） | **RETAIN（R14 硬化 Base）** |
| **R14 探索候选（单一冻结快照）** | `r14-max-qk-vtcm` / `r14-turbo-qk-vtcm`（`+QK_VTCM_LUT`，独立 opt-in 宏） | `61.481432`（vs Base `62.248620`） | `69.039088`（vs Base `70.222683`） | `RAW`（本轮实测） | **RETAIN（实验候选；不晋级默认路径）** |
| **本轮探索证伪 / 淘汰项** | `PROJ_QKVO_VTCM` / `RMS_FALLBACK_OPT` / `AV_ROW64_OPT` | `61.739089` / `62.634817` / `62.180650` | `70.096719` / — / — | `RAW`（本轮实测） | **REJECT**（见第 4 节归因） |
| **历史淘汰项（维持 REJECT）** | `SOFTMAX_VTCM_LUT`, R13 `AV_EPILOGUE_OPT`, `DMA_ASYNC`, `EXACT_ROOT_ONCE`, `LUT8`, `GROUP8`, `CHUNK512`, `COPY8`, 单线程 `PROJ_TILE_FUSE` | — | — | `RAW`（历史实测） | **REJECT（未重复实施）** |

> 注：`60 ms` P50 仅作为后续研发探索预算，不构成性能承诺；本轮 `r14-max-qk-vtcm` 单次最快观测为 `59.520104 ms`，P50 为 `61.481432 ms`（同配置工作点 `2×ABBA` 为 `61.783333 ms`）。

---

## 2. 第一阶段：R13 P1 正确性与证据闭环

| 编号 | 问题描述 | 本轮变更与验证 | 证据类型 | 验收状态 | 证据路径 |
|---|---|---|---|---|---|
| **R13-P1-01** | `fixed_prefill_hmx_lock` setup 失败且 rollback unlock 失败漏记锁状态；`HMX / Prefill / Projector / Block` 构造失败忽略 `destroy()` 非零返回 | 在 `fixed_prefill_hmx.{h,c}`、`fixed_prefill.{h,c}`、`fixed_project.{h,c}`、`fixed_block.{h,c}`、`service_fixed.c` 建立四层 `BUILDING / READY / CLEANUP_PENDING` 生命周期与非冗余回滚传播契约；`h->locked = 1` 在 `HAP_compute_res_hmx_lock` 成功后立即置位，仅当 `HAP_compute_res_hmx_unlock == 0` 才清零，否则转入 `CLEANUP_PENDING` 并保留 Owner 供 `release()` 重试。四层构造失败 × 清理失败矩阵（ASan+LSan）`PASS`，**6/6** Mutation 全部捕获。 | `REPLAY` + `STATIC` | **PASS**（软件状态机与 Host 注入闭环；真实硬件驱动 lock 故障仍属 `MODEL` 边界） | [summary.json](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase1-20261221/p1_01_artifacts/summary.json), [test_fixed_prefill_destroy.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/tests/fixed/unit/test_fixed_prefill_destroy.c), [test_fixed_lifecycle.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/tests/fixed/integration/test_fixed_lifecycle.c) |
| **R13-P1-02** | R13 五套主构建与当前快照存在 2 文件哈希不匹配；`av_hoisted_mult` 泄漏到 `#ifdef` 外 | 1) 逐套重建并加密验证 R13 历史三组源码快照（`Snap A` = `r13-max-base`，`Snap B` = `r13-turbo-base` 等 4 套，`Snap C` = `r13-max-av-epilogue-opt`），全部 **29/29** 仓库源码文件 `0` mismatch；2) 将 `av_hoisted_mult` 严格收回 `#ifdef DECODER_BLOCK_FIXED_T512_AV_EPILOGUE_OPT`；3) 冻结单一 R14 快照（`346` 文件），全部 **13 套** R14 构建与 `tsan-r14`（`199` 文件）`0` mismatch；4) `dynamic_a16_v1` `114/114` 函数反汇编 `0` 差异。 | `STATIC` + `RAW` | **PASS** | [r14_single_snapshot_audit.json](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase2-20261221/r14_single_snapshot_audit.json), [r14_dynamic_and_stack_audit.json](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase2-20261221/r14_dynamic_and_stack_audit.json), [recover_r13_5build_snapshot.py](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase1-20261221/recover_r13_5build_snapshot.py) |
| **R13-P1-03** | Gather 边界覆盖丢弃 6 个索引且未直接校验乘法前原始码值；缺乏真机多 Worker / 多 Session 并发验证 | 1) Hexagon v73 仿真器（`--mv73`）完成 `hit_bitmap == 65,536/65,536` 全索引双射校验（Bijection 1 & 2 直接比较乘法前 `vgather+vdeal` 原始码值，显式覆盖 `13, 270, 527, 784, 1041, 1298`）+ 独立边界向量 + `fixed_prefill_swiglu_part` 全 65,536 码端到端 + `32,768/32,768` QK Gather 校验 + **8/8** Mutation（4 项原始 + 4 项生产内核）全捕获；2) QCS8550 真机运行 ARM64 `target_concurrency_vtcm_probe`：验证跨进程多 PD 与同进程多 Session 准入仲裁（单 HMX 上下文下第 2 会话稳定返回 `DECODER_BLOCK_RESOURCE=3` 且无泄漏）、跨线程入侵者被 DSP `owner_thread` 保护拒绝（`rpc_rc=-2147482611`）、四 Worker ACTPAR+Gather 并发输出 `4/4` bit-exact、释放后重载 `PASS`。 | `REPLAY`（v73 sim）+ `RAW`（QCS8550 真机） | **PASS** | [summary.json](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase1-20261221/p1_03_gather_artifacts/summary.json), [target-concurrency-vtcm-summary.json](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase2-20261221/target-concurrency-vtcm-summary.json) |
| **R13-P1-04** | 正式验收目录混入 `prefill` 导致 `bundle=FAIL`；`build` 与严格外部符号栈预算门禁未闭环 | 1) 将正式验收严格隔离为 `--scenes short long`（`prefill` 仅位于独立实验目录），执行 `tools/common/summarize.py` 对照 `artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz`：**`bundle=PASS`**、`collection=PASS`、`device=PASS`、`inputs=PASS`、`environment=PASS`、`6/6` 数值门禁 `PASS`、`2/2` 重复性 `PASS`；2) 真实保留 `build=FAIL`（`build flags differ from the route`）、`acceptance=FAIL`（`exit=1`），未篡改 `completed.txt` 或放宽任何门禁；3) 全部 13 套构建 `linked_image_status=PASS`（非 profile 入口 `5840/8192 B`、worker `3280/4096 B`），但 `--require-external-budgets` 因 SDK/libc 外部符号（`vsnprintf`, `floor` 等）仍为 `UNVERIFIED`（`rc=2`）。 | `RAW` + `STATIC` | 场景隔离与真实 Verdict 闭环 **PASS**；正式生产发布 **BLOCKED**（`build=FAIL` 且外部符号栈预算 `UNVERIFIED`） | [formal-short-long-verdict.json](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase2-20261221/formal-short-long-verdict.json), [verdict.tsv](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase2-20261221/formal-summary-r14-max-base/verdict.tsv) |

### 2.1 R13-P1-01 详细源码变更清单

- [fixed_prefill_hmx.h](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_prefill_hmx.h) / [fixed_prefill_hmx.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_prefill_hmx.c)：引入 `FIXED_HMX_BUILDING / READY / CLEANUP_PENDING` 与 `fixed_prefill_hmx_cleanup_pending()`、`fixed_prefill_hmx_vtcm_bytes()`；修复 `fixed_prefill_hmx_lock` setup 失败回滚 unlock 失败状态丢失；`fixed_prefill_hmx_create` 失败时若 `destroy() != 0` 保留 `*out = h`；收回 `av_hoisted_mult` 泄漏；新增 opt-in 宏 `DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT` 与 `DECODER_BLOCK_FIXED_T512_AV_ROW64_OPT`。
- [fixed_prefill.h](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_prefill.h) / [fixed_prefill.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_prefill.c)：引入 `FIXED_PREFILL_BUILDING / READY / CLEANUP_PENDING`、非冗余子层 `CLEANUP_PENDING` 传播、以及 opt-in 宏 `DECODER_BLOCK_FIXED_T512_RMS_FALLBACK_OPT`。
- [fixed_project.h](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_project.h) / [fixed_project.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_project.c)：修复 `fixed_projector_enable_hmx` 在 `hmx_create` 失败并遗留 `CLEANUP_PENDING` 时丢失 owner 的缺陷；新增 `fixed_projector_faulted()` / `fixed_projector_cleanup_pending()`。
- [fixed_block.h](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_block.h) / [fixed_block.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/dsp/fixed_block.c)：引入 `FIXED_BLOCK_BUILDING / READY / CLEANUP_PENDING`、非冗余传播及 `CLEANUP_PENDING` 下计算拒绝（`DECODER_BLOCK_ENGINE_FAULT`）。
- [decoder_block.h](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/common/decoder_block.h)、[service_fixed.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/rpc/service_fixed.c)、[fixed.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/src/fixed/host/fixed.c)：在诊断宏 `DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS` 下新增 `HAP_compute_res_query_VTCM` 实测字段（`vtcm_plan_bytes`, `vtcm_total_bytes`, `vtcm_avail_bytes`, `vtcm_query_rc`）输出至 `runtime.tsv`；`session_teardown` 清理 `owner_thread`。
- [build.sh](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/scripts/build.sh) 与测试文件：注册 3 个新 opt-in 实验宏及依赖检查，修复过时的 `test_fixed_prefill_destroy.{c,sh}` 并扩展 `test_fixed_lifecycle.c`（`4/4 PASS` under ASan+LSan）与 `test_build_contract.py`（`47/47 PASS`）。

### 2.2 全量 Host / TSan / Simulator 回归门禁结果

| 门禁 | 实际命令 | 结果 | 说明 |
|---|---|---|---|
| 仓库结构检查 | `/usr/bin/python3 tools/common/check_repository.py` | **PASS** | `repository layout: PASS` |
| 构建契约测试 | `unittest tests/common/test_build_contract.py` | **PASS** | `47/47 ok` |
| 四层构造/清理矩阵 + 6 Mutation | `python3 build/r14-phase1-20261221/test_r13_p1_01_full_chain.py` | **PASS** | ASan+LSan clean `rc=0`；6/6 Mutation 全部捕获 |
| R13 历史快照恢复校验 | `python build/r14-phase1-20261221/recover_r13_5build_snapshot.py` | **PASS** | `Snap A / B / C` 覆盖全部 6 套历史 R13 构建，`0` mismatch |
| Hexagon v73 全索引 Gather + 8 Mutation | `python3 build/r14-phase1-20261221/test_r13_p1_03_gather_65536_v73.py` | **PASS** | `unique_1a=65536`, `unique_1b=65536`, `unique_kernel=65536`, `unique_qk=32768`；8/8 Mutation 全捕获 |
| ThreadSanitizer 并发验收 | `TSAN_OUT=build/r14-phase1-20261221/tsan-r14 bash tests/fixed/integration/test_fixed_tsan.sh` | **PASS** | `health-race` exit=66、`health-mutex` clean、fixed pipeline & service TSan clean；`199/199` 文件匹配冻结快照 |
| 全量 C/Shell 与跟踪 Python 回归 | `tests/run_all.sh` + `/usr/bin/python3 -m unittest fixed.unit.test_full_project_fixture` + `test_fixed_qk_pipeline.sh` | **PASS**（跟踪套件） | **透明声明**：工作区存在未跟踪用户文件 `tests/common/unit/test_profile_tsv.py`，其针对 `.agents/skills/sm8550-npu-development/scripts/profile_tsv.py` 的 `--kv-length` 参数有 3 项既有失败；遵循不得自动修改 `.agents/` 与保留用户未提交修改规则，未触碰二者。 |

---

## 3. 第二阶段：保留 Base 独立 Profile 与真实 VTCM 容量实测

全部 Profile 均在 QCS8550 上使用单一冻结快照构建采集（`36/36` 输出张量与 CPU Oracle bit-exact；Stage 时间由 `profile.tsv` QTimer 19.2 MHz ticks 换算，独立中位数不直接相加等于整次调用 wall time）：

### 3.1 独立 Stage Profile 对照（单位：ms，QTimer 19.2 MHz，`rep >= 1`，`T=512`）

| 指标 / Stage | `r14-diag-max-base`（干净 Base） | `r14-diag-max-qk-vtcm`（`+QK_VTCM_LUT`） | `r14-diag-max-qkvo-vtcm`（`+PROJ_QKVO_VTCM`） | `r14-diag-rms-subprofile`（独立 RMS 子采样） |
|---|---:|---:|---:|---:|
| **T512 Wall P50 (ms)** | `63.3247` | `62.3343` (`-0.9904`) | `62.2924` (`-1.0323`) | `63.3959`（含打点开销） |
| `PREP` (RMS1+Input) | `10.1102` | `10.0516` | `10.1521` | `10.7176` (`+0.6074` 采样开销) |
| `PROJECT` | `10.8996` | `10.8946` | **`10.0632`** (`-0.8364`) | `10.9586` |
| `QKV_BIAS_WORK` | `10.2056` | `10.2043` | **`9.2297`** (`-0.9759`) | `10.2728` |
| `BIAS_ROPE` | `5.9128` | `5.9196` | `5.9266` | `5.9071` |
| **`QK_WORK`** | `7.1792` | **`6.3351`** (**`-0.8441 / -11.76%`**) | `7.1434` | `7.1421` |
| `SOFTMAX_WORK` | `6.4903` | `6.3953` | `6.4387` | `6.3841` |
| `AV_WORK` (`AV_REQUANT_WORK`) | `3.8346` (`2.4756`) | `3.8383` (`2.4719`) | `3.8188` (`2.4759`) | `3.8131` (`2.4733`) |
| `MIDDLE` | `6.0387` | `5.9301` | `5.9773` | `6.0290` |
| `SWIGLU` | `5.2262` | `5.1942` | `5.2217` | `5.1753` |
| `COMMIT` | `2.7344` | `2.7093` | `2.6746` | `2.6557` |

- **独立 RMS 子采样（`r14-diag-rms-subprofile`）**：每调用 `1024` 行（`2,097,152` lanes），`whole_rows = 0`，`exact_roots = 1024`，`fallback_lanes = 42,412`（精确 fallback 比例 `2.0224%`），4-worker 关键路径中位数：`worker = 10.5079 ms`，`root = 2.6932 ms`，`fallback = 2.1903 ms`。

### 3.2 真机 `HAP_compute_res_query_VTCM` 与多 Session 准入实测（R13-P2-02）

| 变体 | `vtcm_plan_bytes` | `vtcm_total_bytes` | **加载后 `vtcm_avail_bytes`** | `q6_hz` / `attr_stack_size` | 跨进程多 PD 准入 | 同进程多 Session 准入 | 首次 `load_ms` |
|---|---:|---:|---:|---|---:|---:|---:|
| `r14-max-base` | `2,810,368` (`2.680 MiB`) | `8,388,608` (`8.000 MiB`) | **`4,194,304` (`4.000 MiB`)** | `1.4784 GHz` / `16384 B` | `1`（PD1 返回 `RESOURCE=3`） | `1`（S1 返回 `RESOURCE=3`） | `856.518` |
| `r14-max-qk-vtcm` | `2,876,416` (`2.743 MiB`) | `8,388,608` (`8.000 MiB`) | **`4,194,304` (`4.000 MiB`)** | `1.4784 GHz` / `16384 B` | —（同 `4 MiB` 页） | —（同 `4 MiB` 页） | — |
| `r14-max-qkvo-vtcm` | `4,645,376` (`4.430 MiB`) | `8,388,608` (`8.000 MiB`) | **`0` (`0.000 MiB`!)** | `1.4784 GHz` / `16384 B` | `1`（PD1 返回 `RESOURCE=3`） | `1`（S1 返回 `RESOURCE=3`） | `834.626` |

**核心硬件实证结论（`OBSERVED` RAW）**：
1. QCS8550 的 `HAP_compute_res_query_VTCM` 证明：当单会话规划 VTCM 位于 `(2 MiB, 4 MiB]` 区间（`Base = 2.680 MiB`，`QK_VTCM_LUT = 2.743 MiB`）时，QuRT 按 `4 MiB` 页粒度分配，全芯片仍保留 **`4,194,304 B`（`4.000 MiB`）可用 VTCM** 供系统其他 NPU/视觉/音频任务共享。
2. `PROJ_QKVO_VTCM` 将规划 VTCM 推高至 `4.430 MiB > 4.000 MiB`，跨过 `4 MiB` 页边界，导致全芯片剩余 `vtcm_avail_bytes` 骤降至 **`0 B`**，在整个会话生命周期（含空闲间隔）独占全部 `8 MiB` VTCM。
3. 同时，`target_concurrency_vtcm_probe` 实测证明，无论 `Base` 还是 `PROJ_QKVO_VTCM`，因 `fixed_prefill_hmx_create` 在 `load()` 阶段持有单 HMX 上下文（`hmx_param=1`），当前单进程与双进程并发准入上限均为 `1` 会话，第 2 会话稳定返回 `DECODER_BLOCK_RESOURCE (3)` 且无泄漏。

---

## 4. 第二阶段：同配置工作点与单因子 `2×ABBA` 实验结果

所有实验均构建自完全相同的冻结源码快照（`0` 源码哈希差异），每个 `2×ABBA` 包含 8 臂 × 5 次测量（每组 `n=20`，`288/288` 输出张量与 CPU Oracle **EXACT**）：

| 实验名称 | Arm A -> Arm B | T512 P50 (ms) | Delta P50 (ms / %) | B < A 优势比 | T1_next P50 (ms) | Paired P50 (ms) | 决定 |
|---|---|---:|---:|---:|---:|---:|---|
| `corner-turbo-vs-max-base`（**R13-P2-04**） | `r14-turbo-base` -> `r14-max-base` | `69.822865 -> 62.313750` | **`-7.509115` (`-10.755%`)** | `400/400` | `7.0959 -> 6.4294` | `76.9025 -> 68.7628` | **OBSERVED（同配置 Base 工作点对照）** |
| `max-base-vs-qk-vtcm` | `r14-max-base` -> `r14-max-qk-vtcm` | `62.248620 -> 61.481432` | **`-0.767187` (`-1.232%`)** | `295/400` | `6.4744 -> 6.3783` | `68.9034 -> 67.9136` (`-0.9898`) | **RETAIN（实验候选）** |
| `turbo-base-vs-qk-vtcm` | `r14-turbo-base` -> `r14-turbo-qk-vtcm` | `70.222683 -> 69.039088` | **`-1.183594` (`-1.685%`)** | `345/400` | `7.2731 -> 6.9728` | `77.4470 -> 76.0972` (`-1.3498`) | **RETAIN（实验候选）** |
| `corner-turbo-vs-max-qk-vtcm` | `r14-turbo-qk-vtcm` -> `r14-max-qk-vtcm` | `69.040860 -> 61.783333` | **`-7.257526` (`-10.512%`)** | `400/400` | `6.9327 -> 6.4690` | `76.1114 -> 68.4890` | **OBSERVED（同配置 QK_VTCM 工作点对照）** |
| `max-base-vs-qkvo-vtcm` | `r14-max-base` -> `r14-max-qkvo-vtcm` | `62.339062 -> 61.739089` | `-0.599973` (`-0.962%`) | `329/400` | `6.4712 -> 6.5190` | `68.8273 -> 68.4248` | **REJECT**（独占 8 MiB VTCM，剩余 `0 B`，收益不及 `QK_VTCM_LUT`） |
| `turbo-base-vs-qkvo-vtcm` | `r14-turbo-base` -> `r14-turbo-qkvo-vtcm` | `70.526615 -> 70.096719` | `-0.429896` (`-0.610%`) | `221/400` | `7.2846 -> 7.0954` | `77.8879 -> 77.1041` | **REJECT**（TURBO 接近随机抛硬币 `221/400` 且独占全片 VTCM） |
| `max-base-vs-rms-opt` | `r14-max-base` -> `r14-max-rms-opt` | `62.296771 -> 62.634817` | `+0.338047` (`+0.543%`) | `118/400` | `6.4972 -> 6.6878` | `68.8416 -> 69.3809` | **REJECT**（负收益；HVX `vror` 归约与外提增加循环压力） |
| `max-base-vs-av-row64` | `r14-max-base` -> `r14-max-av-row64` | `62.379531 -> 62.180650` | `-0.198881` (`-0.319%`) | `256/400` | `6.5426 -> 6.5877` | `68.9068 -> 68.7073` | **REJECT**（`< 0.5%` 噪声带内，无显著净收益） |

### 4.1 连续 Decode（`short` 512 tokens / `long` 128 tokens @ L=3968）ABBA 对照

| 对比组 | 场景 | 数值一致性 | 整场总耗时 P50 (ms) | 单 token 步耗时 P50 (ms) | 说明 |
|---|---|---|---:|---:|---|
| `r14-max-base` vs `r14-max-qkvo-vtcm` | `short` | `72/72 EXACT` | `3180.122 -> 3176.897` (`-3.225`) | `6.1369 -> 6.1532` (`+0.0163`) | T1 Decode 不经过 Prefill QKVO VTCM 路径 |
| `r14-max-base` vs `r14-max-qkvo-vtcm` | `long` | `72/72 EXACT` | `2271.470 -> 2253.993` (`-17.478`) | `17.3209 -> 17.2536` (`-0.0673`) | 噪声范围内无结构性变化 |
| `r14-max-base` vs `r14-max-qk-vtcm` | `short` | `72/72 EXACT` | `3173.309 -> 3177.901` (`+4.592`) | `6.1197 -> 6.1560` (`+0.0363`) | T1 Decode 不执行 `fixed_prefill_hmx.c`；`60s` 持续 Decode P50 `6.1461 ms` vs Base `6.1589 ms` 持平 |
| `r14-max-base` vs `r14-max-qk-vtcm` | `long` | `72/72 EXACT` | `2220.493 -> 2259.724` (`+39.231`) | `17.2510 -> 17.5740` (`+0.3231`) | 运行间波动，结构上 T1 Decode 未改动（见 `sustained` 持续 Decode 复核） |

---

## 5. 第二阶段：统一 `CLOCK_MONOTONIC` `1.000 Hz` 长期持续负载与热稳定性（R13-P2-03）

本轮使用独立编译的 Android ARM64 C 采集器 [ondevice_thermal_monotonic.c](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r14-phase2-20261221/ondevice_thermal_monotonic.c)，与 `sustained_runner` 共享完全一致的 `CLOCK_MONOTONIC` 纳秒时钟域（**`0.000000 s` 时钟偏移**），采用 `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME)` 锁定 `1,000,000,000 ns` 周期，启动时强制校验 `nspss-*` 传感器（发现 4 个：`nspss-0/1/2/3` + `ddr` + `skin-msm-therm` + `socd`）：

| 变体 & 负载 | 实测时长 (s) | RPC 占空比 | 延迟 P50 / P95 / P99 (ms) | 首尾窗口 P50 漂移 (ms) | 实际频率 / `med_dt` / `max_dt` | `read_err` / `missed` | 同域重叠率 | NSP 温度首 -> 尾 (峰值) °C | 末 30s 温变 °C |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| `r14-max-base` Prefill+Next | `120.01` | `97.62%` | `62.511 / 63.431 / 65.415` (`n=1687`) | `62.428 -> 62.538` (`+0.110`) | `1.0000 Hz` / `1.000006 s` / `1.001306 s` | `0 / 0` | `99.27%` | `34.4 -> 45.5` (`47.5`) | **`+0.00`** |
| `r14-max-base` Decode | `92.43` | `99.62%` | `6.159 / 7.030 / 8.322` (`n=14336`) | `6.161 -> 6.105` (`-0.056`) | `1.0000 Hz` / `1.000001 s` / `1.000889 s` | `0 / 0` | `99.15%` | `41.6 -> 43.2` (`44.0`) | `-0.40` |
| `r14-turbo-base` Prefill+Next | `120.06` | `97.83%` | `71.035 / 72.766 / 73.913` (`n=1496`) | `70.922 -> 71.084` (`+0.162`) | `1.0000 Hz` / `1.000053 s` / `1.000876 s` | `0 / 0` | `100.00%` | `37.6 -> 44.0` (`46.7`) | `-0.80` |
| `r14-turbo-base` Decode | `92.78` | `99.65%` | `6.666 / 7.617 / 8.913` (`n=13312`) | `6.667 -> 6.662` (`-0.005`) | `1.0000 Hz` / `1.000000 s` / `1.001060 s` | `0 / 0` | `99.89%` | `40.8 -> 42.8` (`43.6`) | `+0.40` |
| `r14-max-qk-vtcm` Prefill+Next | `90.02` | `97.53%` | **`61.732 / 62.895 / 63.557`** (`n=1276`) | `61.748 -> 61.735` (`-0.013`) | `1.0000 Hz` / `1.000066 s` / `1.000677 s` | `0 / 0` | `100.00%` | `38.4 -> 45.5` (`49.5`) | `-3.60` |
| `r14-max-qk-vtcm` Decode | `60.54` | `99.63%` | `6.146 / 7.049 / 8.514` (`n=9216`) | `6.122 -> 6.170` (`+0.048`) | `1.0000 Hz` / `1.000003 s` / `1.004044 s` | `0 / 0` | `98.54%` | `42.8 -> 44.8` (`45.5`) | `-0.30` |

- 所有 6 组持续负载均验证 `pf_exact_first=1, pf_exact_last=1, nx_exact_first=1, nx_exact_last=1` / `seq_first_last_exact=1, close_rc=0`。
- **已知边界限制（透明声明）**：设备通过 USB 连接（`batt_states = ["Charging", "Not charging"]`），因此 `batt_power_mw_p50`（`125.5–173.8 mW`）不能作为整机电池放电能耗等价证明；同时 120s 窗口已观察到末 30s 温度趋稳（`+0.00 °C` 至 `-3.60 °C`）与零热降频，但更长周期（10–30 分钟）电池供电无风扇稳态仍属后续功率专项范围。

---

## 6. 遗留限制与下一轮建议（R15 入口）

1. **生产默认晋级仍为 `BLOCKED`**：需在维护者审批后处理两项正式发布门禁：① 为 SDK/libc 外部符号建立经实测或官方背书的外部栈预算表以关闭 `stack_audit.py --require-external-budgets`（当前 `UNVERIFIED`）；② 将经批准的固定路线构建旗标与正式发布合同对齐（当前 `formal/verdict.tsv` 中 `build=FAIL`）。
2. **`QK_VTCM_LUT`（64 KiB）作为唯一 R14 新增 `RETAIN` 实验候选**：在 MAX（`-0.767 ms`，持续负载 P50 `-0.780 ms` / P99 `-1.859 ms`）与 TURBO（`-1.184 ms`）均稳定正向且零额外 `4 MiB` VTCM 页消耗，建议作为 R15 候选基线继续与剩余大热点（`PREP = 10.11 ms`、`PROJECT = 10.90 ms`、`SOFTMAX_WORK = 6.49 ms`、`QK_WORK = 6.34 ms`、`SWIGLU = 5.23 ms`）组合探索，仍以 `60 ms` P50 作为研发预算而非承诺。
3. **未跟踪文件提示**：工作区存在未跟踪文件 `tests/common/unit/test_profile_tsv.py` 与 `.agents/skills/sm8550-npu-development/scripts/profile_tsv.py` 的 CLI 参数差异（`--kv-length` vs `--layer`），需由维护者决定是否同步更新 Skill 工具脚本。
