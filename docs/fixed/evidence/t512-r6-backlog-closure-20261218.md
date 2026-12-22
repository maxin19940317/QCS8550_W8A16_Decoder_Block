# R6 Execution Backlog 第一阶段闭环与第二阶段实测 Handoff 报告

- **日期**：2026-12-18
- **基础 Commit**：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`（工作区含未提交候选修复，默认路径未改）
- **Route / 设备 / 时钟**：`qnn_aligned_fixed_a16_v1`，QCS8550（`kalama`），Hexagon v73，`--transport 1`，未锁频（**ADVISORY**）
- **输入与参考**：`build/task-8f-next2-device-clean`（4 份输入匹配 `artifacts/manifest.sha256`），CPU 参考 `build/rms-reference-refresh-20261218`
- **冻结历史候选**：`262.957266 ms`（R6 审查前，未含 P1 严格修复）
- **P1 全部修复后的新实测基线**：**`277.632 ms`**（无 profile，ABBA pooled 10 reps，ADVISORY；180/180 张输出逐字节一致；`main` 栈 `6,320 / 8,192 B`，`worker` 栈 `3,240 / 4,096 B`）

---

## 一、第一阶段 Finding 逐项 Handoff

### 1. `R6-P1-01` — Projection Pipeline 共享指针数据竞争
- **Finding ID / Status**：`R6-P1-01` / **CLOSED（代码 + Host pthread + QuRT V73 多线程模拟 + Mutation 捕获）**
- **Modified file/line**：`src/fixed/dsp/fixed_prefill.c:744-766`，`src/fixed/dsp/fixed_prefill_hmx.c:1200-1226`
- **Root cause**：每次 `fixed_prefill_proj_pipeline_publish` 均以普通写重写 `pipe->blocks`，与已读前一批次的消费者构成 C11 数据竞争；容量溢出与非单调区间未显式报错。
- **Change & ownership**：仅在 `idx == 0` 写入 `pipe->blocks`（且要求 `col_begin == 0`），后续批次校验 `pipe->blocks == blocks`、单调连续 `col_begin == col_end[idx-1]`、32 对齐与容量上界，违规返回 `-1` 并由 producer 仍执行 `producer_done = 1` + `fixed_pool_bg_join`。
- **Test & Mutation**：
  - Host pthread：`gcc -pthread ... tests/fixed/unit/test_fixed_prefill_pipeline.c` → `FIXED_PREFILL_PIPELINE_UNIT PASS`；加 `-DFIXED_PREFILL_MUTATION_PROJ_PIPE_REWRITE` → 精准在 `test_fixed_prefill_pipeline.c:169` 失败捕获。
  - QuRT V73 多线程模拟器：`bash tests/fixed/unit/test_fixed_prefill_pipeline.sh` → `fixed projection pipeline QuRT V73 concurrency + fault matrix: PASS`。
- **Unverified / Note**：本机 WSL 缺少 `libtsan_preinit.o`，未运行 Host TSan；已用 Host pthread 并发压力 + QuRT V73 模拟器 + 契约 Mutation 覆盖。
- **Decision**：**RETAIN**

### 2. `R6-P1-03` + `R6-P2-05` — `SOFTMAX_OPT` 饱和前 Panel Sum 不一致与 Panel 契约校验
- **Finding ID / Status**：`R6-P1-03` / **CLOSED**；`R6-P2-05`（panel 边界部分）/ **CLOSED**
- **Modified file/line**：`src/fixed/dsp/fixed_prefill_softmax.c:49-58,171-177`
- **Root cause**：`sum == FIRST_WEIGHT (32768)` 时 `probability_words` 返回未饱和的 `w << 1 = 65536`，融合路径在 `Q6_Vuh_vpack_VwVw_sat` 之前将其计入 `v_psum`，导致 `panel->sums`（65536）与实际写入码和（65535）偏差 1；入口未校验 `panel->bytes/sums` 及 `head/row/first/visible` 边界。
- **Change & proof**：`sum == FIRST_WEIGHT` 时钳位 `Q6_Vw_vmin_VwVw(Q6_Vw_vasl_VwR(w, 1), 65535)`；对 `sum >= 32769`，最大精确商 `floor(32768*65536/32769) = 65534 <= 65535`，故 `lo/hi` 恒在 `[0, 65535]`，`panel->sums == sum(unpack_u16(panel))` 恒成立。入口校验 `!panel->bytes || !panel->sums || head >= 14 || row >= 64 || first % 64 || visible != first + row + 1`。
- **Test & Mutation**：`bash tests/fixed/unit/test_fixed_prefill_softmax_opt.sh` → Host `7,204` 用例 + V73 模拟器 8-tile 并发全过；`-DFIXED_PREFILL_MUTATION_SOFTMAX_PRE_SAT_SUM` 精准捕获 `panel sum mismatch first=0 head=0 row=63 visible=64 pattern=2 top=0 reference=65535 actual=65536`。
- **No-profile ABBA（修复后复测）**：`build/t512-r6-p1-abba-20261218` — Control A（无 `SOFTMAX_OPT`）`296.315 ms` → Candidate B（含修复后 `SOFTMAX_OPT`）`292.636 ms`（`-3.678 ms / -1.241%`，`Next(T=1)` `19.420 → 18.872 ms` 无回归）。
- **Decision**：**RETAIN**

### 3. `R6-P1-02` — `RMS_HVX_SUM` Exact Root Fallback 与 Dynamic Guard 分域证明
- **Finding ID / Status**：`R6-P1-02` / **CLOSED（DERIVED 证明 + Host/V73 模拟 + Mutation 捕获 + 真机 ABBA）**
- **Modified file/line**：`src/fixed/dsp/fixed_prefill.c:369-610`，`src/fixed/dsp/fixed_kernels.c:75-160`，`docs/fixed/evidence/t512-r6-rms-guard-proof-20261218.md`
- **Numerical contract & proof**：
  - 保留原 Scalar Oracle 顺序 Binary64 归约不变；`RMS_HVX_SUM` 启用时任何 lane fallback 均触发 `rms_exact_root()`（`noinline` cold helper）按原顺序 Binary64 重算 `root`；
  - 分域底噪证明：`E_int = 12q * M_hat + 2^-12` 用于 `[0, 1]` 内部小数与 `0` 下界比较（上界 `2q = 2^-22`，保留 >256× 裕量），`E_hi = E_int + 2^-6` 专用于 `65535` 饱和阈值比较（覆盖 `65536q = 2^-7` 并留 2× 裕量）；`INPUT_DYNAMIC_GUARD` 采用同一分域框架，并将非零次正规数检查以向量位模式判别 `0 < abs_bits < 0x00800000` 融合进 HVX 主循环（消除 458,752 次标量预扫描）。
- **Test & Mutation**：
  - `bash tests/fixed/unit/test_fixed_rms_hvx_sum.sh` → Host + V73 模拟器 `rows=134 codes=120064` PASS；`-DFIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK` 精准捕获 `RMS mismatch at i=0 actual=58631 expected=58632`。
  - `bash tests/fixed/unit/test_fixed_input_dynamic_guard.sh` → Host + V73 模拟器 `codes=98304 low=22271 high=22552` PASS。
- **Decision**：**RETAIN**（并在当前工作负载下建议关闭 `RMS_HVX_SUM`，见下文第二阶段实测）。

### 4. `R6-P1-04` + `R6-P2-01` — 失败原子性、所有权门禁与 `MEMORY_TRACE` 静态栈
- **Finding ID / Status**：`R6-P1-04`（代码 + V73 故障矩阵）/ **CLOSED-SIM**（正式 decode/QNN dump 门禁仍 **BLOCKED**）；`R6-P2-01` / **IMPROVED（`8,040 → 7,712 B`）**
- **Modified file/line**：`src/fixed/dsp/fixed_project.c:383-450`，`src/fixed/dsp/fixed_prefill_hmx.c`（`qk_score_pipelined` 拆离重回退帧）
- **Test**：`bash tests/fixed/unit/test_fixed_qk_pipeline.sh` → `fixed QK pipeline V73 fault injection + retry: PASS`；`test_fixed_prefill_pipeline.sh` → `PASS`；`python3 -m unittest common.test_build_contract` → `42/42 PASS`。
- **Stack audit**：
  - no-profile：main **`6,320 / 8,192 B`**（余 `1,872 B`），worker **`3,240 / 4,096 B`**（余 `856 B`）
  - `--profile`：main **`6,768 / 8,192 B`**（余 `1,424 B`），worker **`3,240 / 4,096 B`**
  - `--profile + MEMORY_TRACE`：main **`7,712 / 8,192 B`**（余 `480 B`，较 R6 的 `8,040 B` 释放 `328 B`），worker **`3,240 / 4,096 B`**

---

## 二、第二阶段单因子隔离 ABBA 实测汇总（ADVISORY，未锁频）

| 实验 | Control A p50 (ms) | Candidate B p50 (ms) | 净变化 | 关键归因 | 决策与归档 |
| --- | --- | --- | --- | --- | --- |
| Post-P1 `SOFTMAX_OPT` 复测 | `296.315` | **`292.636`** | **`-3.678 ms (-1.241%)`** | 修复后收益可复现，216/216 EXACT | **RETAIN** (`t512-r6-p1-abba-20261218.tar.gz`, `b1634ecf...`) |
| 分域 Guard（`2^-12` 内部 + `2^-6` 饱和上界） | `292.965` | **`283.172`** | **`-9.793 ms (-3.343%)`** | 消除 `[0,1]` 小数误回退，180/180 EXACT | **RETAIN** |
| `rms_exact_root` 冷抽离 + 向量内次正规数检测 | `282.416` | **`279.523`** | **`-2.894 ms (-1.025%)`** | `INPUT_ENCODE` `6.477 → 3.257 ms`，180/180 EXACT | **RETAIN** |
| RMS 内部底噪 `2^-12 → 2^-18` | `279.119` | `281.345` | `+2.226 ms (+0.797%)` | `bias_f ≈ 32768` 主导 `12q*M ≈ 0.047`，底噪非瓶颈 | **REJECT（已回退至 `2^-12`）** |
| **关闭 `RMS_HVX_SUM`（原生 Exact Root 零重算）** | `281.499` | **`277.632`** | **`-3.867 ms (-1.374%)`** | 消除“HVX 平方和 + 标量顺序 FP64 重算”双倍归约，worker 栈 `3,304 → 3,240 B` | **RETAIN** (`t512-r6-exact-sum-abba-20261218.tar.gz`, `45145fe6...`) |
| `PROJ_PREFETCH` 全量 `l2fetch` | `276.098` | `284.325` | `+8.226 ms (+2.980%)` | `QKV_BIAS_WORK` `69.5 → 39.9 ms`，但 L2 驱逐使 `ROPE_WORK` `2.1 → 36.9 ms` | **REJECT（已撤回）** (`t512-r6-proj-pf-rejected-abba-20261218.tar.gz`, `61a89fd1...`) |
| `PROJ_PREFETCH` 仅 `<=32KB` `l2fetch` | `277.441` | `287.616` | `+10.175 ms (+3.667%)` | `QKV_BIAS_WORK` `69.5 → 45.0 ms`，`ROPE_WORK` 仍涨至 `37.1 ms` | **REJECT（已撤回）** |

---

## 三、最新 Profile 阶段分布（`277.632 ms` 候选栈，`L=0`，`rep1..5` 独立 p50）

`host_wall_ms`：p50 `279.489 ms`（min `277.840`，max `282.985`）：
- `PROJECT`：`71.723 ms`（`QKV_BIAS_WORK` `69.477 ms`，`ROPE_WORK` 尾等待 `2.084 ms`）
- `PREP`（RMSNorm，原生 Exact Root）：`48.069 ms`
- `SWIGLU`：`34.731 ms`
- `QK_WORK`：`24.781 ms`
- `MIDDLE`：`23.059 ms`（`INPUT_ENCODE` `3.258 ms`）
- `SOFTMAX_WORK`：`21.375 ms`
- `BIAS_ROPE`：`19.330 ms`
- `AV_WORK`：`13.984 ms`（`AV_REQUANT_WORK` `7.950 ms`，`AV_PACK_WORK` `4.178 ms`）
- `COMMIT`：`12.958 ms`
- `RESIDUAL1_WORK` / `RESIDUAL2_WORK`：`8.222 ms` / `8.692 ms`

## 四、合入生产默认前剩余阻断项（BLOCKED / UNVERIFIED）

- 锁频复测与全场景 `short`/`long` decode 正式验收包；
- 真实 QNN 设备 Tensor Dump 逐码值对比（当前 `UNVERIFIED`，不宣称 QNN Bit-exact）；
- `build/device-inputs/hidden_short.f32` 缺失导致的 `test_fixed_prefill_hmx.sh` / `test_fixed_prefill_kernels.sh` 全脚本验证；
- 本机缺少 `libtsan_preinit.o` 导致的 Host TSan 运行。
