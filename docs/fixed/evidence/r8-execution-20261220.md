# R8 Execution Backlog 实测证据与 Agent Handoff 报告

- **日期**：2026-12-20
- **Route / 设备 / SDK**：`qnn_aligned_fixed_a16_v1`，QCS8550（`kalama`，`--transport 1`），Hexagon SDK 6.6.0.0 / Tools 19.0.07（v73，128B HVX）
- **冻结 R8 历史基线（保持不变）**：
  - `TURBO + RMS MASK`：`91.217292 ms`
  - `MAX + Base`：`81.683229 ms`
- **新增独立实测候选（严禁与旧基线做收益相加）**：
  - **`MAX + RMS MASK`（Variant D）**：两组无插桩 ABBA（n=20/arm）实测 T512 `p50 = 80.870521 ms`（`min 77.900 / p95 81.634 / max 82.419`，`nearest-rank ceil(0.95*n)`）；独立短突发 5 组 × 6 轮（30 reps = 60 次计时 RPC，n=25 有效样本，证据定级：`short-burst PASS`，非长时连续满载证明）`p50 = 80.827 ms`（`min 77.797 / p95 81.767 / max 82.333`）。**80 ms p50 尚未达成**，不作性能承诺。
- **默认路径与总验收状态**：默认构建路径未修改；生产默认验收仍为 **BLOCKED**（受限于正式 release commit/build 门禁、真实 17 节点 HTP dump、unsigned PD 外部运行库栈高水位）。

---

## 一、第一阶段 Finding Handoff

### 1. `R8-P2-01` — `MAX/Base` (C) vs `MAX/MASK` (D) 独立双组 ABBA 与栈审计
- **Status**：**CLOSED / RETAIN Variant D (`MAX/MASK`) 作为 `MAX` 工作点新工程候选**（Evidence: `RAW` + `REPLAY`）
- **Build flags 差异**：C 与 D 同快照构建，唯一差异为追加 `-DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK -DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK`；`d-profile` 另加 `--profile -DDECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE`。
- **无插桩 ABBA 原始路径**：`build/r8-max-mask-20261220/{s1,s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`（n=20/arm，统一 `p95 = nearest-rank ceil(0.95*n)`）：
  - **T512**：C `p50 = 81.448959 ms` (`min 78.763 / p95 83.088 / max 83.585`) → D **`p50 = 80.870521 ms`** (`min 77.900 / p95 81.634 / max 82.419`)，Delta **`-0.578438 ms (-0.710%)`**（`p95 -1.454 ms`，`pairwise B<A = 286/400`）。
  - **T1**：C `p50 = 6.320703 ms` (`p95 6.673 / max 8.097`) → D `p50 = 6.778750 ms` (`p95 6.854 / max 6.909`)，Delta `+0.458047 ms`（最大尾刺收敛，p50 略高，已如实记录并在持续运行压测中复核为 `6.499 ms`）。
- **逐字节校验**：9 轮 × 12 次调用 × 3 张张量 = **324 / 324 张输出 100% 逐字节一致**（对照 `build/rms-reference-refresh-20261218`）。
- **独立栈审计（`REPLAY`，不继承其他构建）**：
  - `MAX/Base`：main `5,960 / 8,192 B`，worker `3,304 / 4,096 B`（`budget_status=UNVERIFIED`）；
  - `MAX/MASK`：main `5,960 / 8,192 B`，worker **`3,240 / 4,096 B`**（`budget_status=UNVERIFIED`）；
  - `MAX/MASK + PRODUCER_PROFILE`：main `6,320 / 8,192 B`，worker `3,240 / 4,096 B`（`budget_status=UNVERIFIED`）。
- **`d-profile` 关键独立 p50**（`host_wall_ms = 82.028 ms`）：`PROJECT = 22.041 ms`（`PROJ_WEIGHT_COPY = 9.663 ms`、`PROJ_HMX_MM = 4.718 ms`、`PROJ_ACT_PACK = 3.354 ms`、`PROJ_MERGE = 1.608 ms`、`PROJ_READBACK = 1.553 ms`、`ROPE_WORK = 0.627 ms`），`SWIGLU = 11.962 ms`，`PREP = 10.358 ms`，`QK_WORK = 7.136 ms`，`SOFTMAX_WORK = 6.430 ms`，`MIDDLE = 6.170 ms`，`BIAS_ROPE = 6.092 ms`，`AV_WORK = 3.831 ms`，`COMMIT = 2.785 ms`。

### 2. `R8-P2-04` — TSan 状态冲突修正与 P95 口径统一
- **Status**：**CLOSED**（Evidence: `REPLAY` + `RAW`）
- **实跑命令与结果**：
  - `bash tests/fixed/integration/test_fixed_tsan.sh`（Clang `9.0.1-12`）→ **`FIXED_HOST_TSAN PASS (Host only; HMX/HAP test doubles)`**（`health-race` exit=66 检出 data race，`health-mutex` PASS，`pipeline-128/256/512` 3/3 PASS，`lifecycle-burst/corner/owner/profile` 4/4 PASS；原始日志见 `build/r8-max-mask-20261220/logs/tsan.log` 与 `build/fixed-tsan.8KxRDH`）。
  - GCC 直接 `-fsanitize=thread` 仍因缺少 `libtsan_preinit.o` 标记 `BLOCKED`。
  - P95 统一为 `nearest-rank ceil(0.95*n)`，已在 `r7-followup-rms-max-stack-20261219.md` 与 `R8_HANDOFF_20261220.md` 完成修订。
- **Python 全量门禁**：`test_build_contract` + `test_repository_layout` + `test_stack_audit` + `test_verify_bundle` + `test_fixed_tsan_entry` → **75 / 75 PASS**（`build/r8-max-mask-20261220/logs/python-gates.log`）。

### 3. `R8-P1-01 / R8-P1-02 / R8-P1-03` — 正式生产门禁阻断项诚实登记
- **Status**：**BLOCKED（保持不放宽任何契约）**：
  1. `R8-P1-01`：需要正式批准的默认配置、干净 release commit 及真实设备 17 节点 HTP dump；
  2. `R8-P1-02`：unsigned PD 无法读取运行期每线程高水位，外部运行库函数（`vsnprintf`/`sqrt`/`floor`）无证明上界，静态工具继续如实输出 `runtime_stack_status=UNVERIFIED`；
  3. `R8-P1-03`：长生命周期可恢复客户端策略（跨线程/多 loaded HMX session 资源仲裁与传输不确定态恢复）待生产客户端定义。

---

## 二、第二阶段隔离实验与持续运行压测

### 1. `R8-P2-02` — `RMS_EXACT_ROOT_ONCE` 隔离实验（`MAX/MASK` 同工作点，n=20/arm）
- **Status**：**CLOSED / REJECT（不替换 `RMS_HVX_SUM`）**（Evidence: `RAW`）
- **唯一变化因素**：`-DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM` ↔ `-DDECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE`（其余 flags 完全一致，含 `RMS_SPLIT_FALLBACK + RMS_MASK_FALLBACK`）。
- **原始路径**：`build/r8-rms-root-once-20261220/{s1,s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`：
  - **T512**：`A (RMS_HVX_SUM)` `p50 = 80.756562 ms` (`p95 81.642 / max 81.671`) vs `B (EXACT_ROOT_ONCE)` `p50 = 80.775495 ms` (`p95 81.715 / max 82.406`)，Delta **`+0.018933 ms (+0.023%)`**（`pairwise B<A = 208/400`）；`PREP` `10.358 → 10.046 ms`（仅 `-0.31 ms` 淹没在全调用波动中）。
  - **T1**：`6.523385 ms` → `6.603802 ms`（`+0.080 ms`）。
- **逐字节校验**：324 / 324 张输出 100% 逐字节一致；静态栈一致（main `5,960 B` / worker `3,240 B`）。
- **决策**：端到端无收益且失去全安全行跳过标量根的潜力，**REJECT**，保留 `RMS_HVX_SUM`。

### 2. 短突发（Short-Burst）温度与 T512 / T1 尾延迟表征（`MAX/MASK`，5 组 × 6 轮 = 30 reps / 60 次计时 RPC，R9-P2-02 修正定级：`short-burst PASS`，不可作为长时连续满载热稳态验收）
- **原始路径**：`build/r8-sustained-20261220/{blk1..blk5}/prefill/raw/steps.tsv`、`thermal-{before,after}.txt`
- **时间跨度与占比修正（R9-P2-02）**：5 组突发窗口时长约 `0.603–0.613 s`，组间间隔约 `12 s`，首末总跨度 `51.973451 s`，累计计时 RPC 总和 `2.699616 s`（占总跨度约 `5.2%`），且 `collect_prefill()` 每 rep 执行 `truncate(0)`，故本组数据仅定级为 **`short-burst PASS`**，不构成长时持续满载、连续自回归 decode 或热稳态无降频证明（历史归档压缩包保持不可变）。
- **逐字节校验**：**180 / 180 张输出 100% 逐字节一致**。
- **温度观测（R9-P2-02 峰值口径修正）**：`nspss-0` `33.7 → 34.8 °C`（`+1.1 °C`），`nspss-1` `34.4 → 35.6 °C`，`nspss-2` `33.7 → 33.7 °C`，`nspss-3` `34.4 → 35.2 °C`，**全 NSP 传感器峰值温升 `+1.2 °C`（`34.4 → 35.6 °C`）**；`skin-msm-therm` `32.579 → 32.998 °C`，`cpu-0-0` 恒 `36.0 °C`；短突发窗口内未见退化（前后快照不构成长时无热降频证明）。
- **性能与分窗漂移（n=25 有效样本，rep1..5）**：
  - **T512**：全部 `min 77.797 / p50 80.827 / p95 81.767 / max 82.333 ms`；前 10 次 `p50 81.002 ms` vs 后 10 次 **`p50 80.756 ms`**（0 漂移）；
  - **T1**：全部 `min 5.910 / p50 6.499 / p95 7.057 / max 9.084 ms`；前 10 次 `p50 6.599 ms`（含 1 次 `9.084 ms` 尾刺）vs 后 10 次 `p50 6.409 / p95 6.725 / max 6.725 ms`。

### 3. `R8-P2-05` — Projection Weight Copy 数据流评估
- `MAX/MASK` 下 `PROJ_WEIGHT_COPY = 9.663 ms` 仍占 `PROJECT (22.041 ms)` 的 `43.8%`；在不重复已淘汰的 `GROUP8`/`CHUNK512`/`l2fetch`/`COPY8` 的前提下，要进一步明显压缩该段并稳定击穿 `80 ms` 乃至探索 `70 ms`，需评估 Hexagon 异步 DMA（如 `HAP_dma` / VTCM 权重双缓冲）的 SDK 授权、所有权与完成语义契约，留作下一阶段专项立项。

---

## 三、归档登记

- **归档路径**：`artifacts/source/r8-execution-20261220.tar.gz`（含 `r8-max-mask-20261220`、`r8-rms-root-once-20261220`、`r8-sustained-20261220` 的全部 `build-identity.txt`、原始 `steps.tsv`/`profile.tsv`、温度记录、TSan 与 Python 门禁原始日志，SHA-256 已登记至 `artifacts/manifest.sha256`）。
