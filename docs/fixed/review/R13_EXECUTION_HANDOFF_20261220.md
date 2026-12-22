# SM8550 W8A16 Decoder Block — R13 Agent Handoff（2026-12-20）

> **审查范围**：`qnn_aligned_fixed_a16_v1` 路线（QCS8550 / SM8550 `kalama`, `soc_id=603`, Hexagon v73, SDK `6.6.0.0`, Tools `19.0.07`）单个量化 decoder block（short/long KV decode 与 T512 prefill，不声称完整模型 token 吞吐）。  
> **状态分类与证据契约**：严格区分验收状态（`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`）、证据类型（`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`）与实验决定（`RETAIN / REJECT / DEFER`）。  
> **核心结论**：（1）第一阶段闭环 `R12-P1-01`（多阶段 HMX 清理、部分成功与幂等重试）、`R12-P1-02`（正式 `summarize.py` 位置参数调用与完整 `verdict.tsv` 归档）、`R12-P1-03`（真实 Hexagon v73 VTCM 全 65536 索引 SwiGLU Gather 差分+3 组变异、ACTPAR 独立标量布局差分 `18/18`）与 `R12-P2-02`（显式 `worker_idx` 槽位与编译期 `#error` 宏拦截）；（2）第二阶段实测真实 Softmax `exp_entries = 4,492`（仅 `8,984 B`），并在真机验证 **`SOFTMAX_VTCM_LUT` 应登记为 `REJECT`**（`66/66` v73 VTCM 精确一致、真机 `288/288` EXACT，但因 `8.98 KiB` 变长表已常驻 `32 KiB` L1D 缓存，MAX 反升 `+0.452 ms`、TURBO 持平 `-0.122 ms`）；（3）完成同配置 `TURBO vs MAX` 2×ABBA 与设备端本地单调时钟 1 Hz 持续负载（消除 R12 48.89s 采样空洞，`max_gap = 1.24–1.25s`, 0 read errors）。  
> **生产晋级声明**：`R12-P1-04` 仍为 `BLOCKED`，**本轮未晋级任何生产默认路径，未自动修改 `.agents/` Skill Library，未放松任何构建/数值/栈门禁**。

---

## 1. 冻结基线与历史否决清单（不可变）

| 基线 / 路线 | 工作点 | T512 P50（ms） | 状态 | 备注 |
|---|---|---:|---|---|
| **R12 冻结工程基线（MAX）** | `MAX/MASK + DMA_SYNC + ACTPAR + SWIGLU_VTCM_LUT` | `62.107474` | 冻结基线 | R12 评审冻结，不可改写 |
| **R12 冻结工程基线（TURBO）** | `TURBO/MASK + DMA_SYNC + ACTPAR + SWIGLU_VTCM_LUT` | `69.775677` | 冻结基线 | R12 评审冻结，不可改写 |
| **R11 历史基线（MAX / TURBO）** | `MAX + ACTPAR` / `TURBO + DMA_SYNC` | `68.974505` / `79.822187` | 历史保留 | 不可改写 |
| **R10 / R9 回退基线（MAX）** | `DMA_SYNC` / `COPY4` | `71.461224` / `80.870521` | 回退基线 | 保留回退 |

**已证伪并保持 `REJECT` 的路线（新增 `SOFTMAX_VTCM_LUT`、`AV_EPILOGUE_OPT`）**：
- `DMA_ASYNC`、`EXACT_ROOT_ONCE`、`LUT8`、`GROUP8`、`CHUNK512`、`COPY8`、单线程 `PROJ_TILE_FUSE`（本轮均未重复实施）
- **`SOFTMAX_VTCM_LUT`（R13 新增 `REJECT`）**：实测 `exp_entries=4492`（`8.98 KiB`）已常驻 L1D 缓存，VTCM Gather 在 MAX 劣化 `+0.452 ms`、TURBO 持平 `-0.122 ms`
- **`AV_EPILOGUE_OPT`（R13 新增 `REJECT`）**：显式外提 `av_lut_row` 内 `floor(multiplier * 0x1p40)` 至 `hmx_av` 外层循环，真机 2×ABBA `62.296 -> 62.613 ms`（`+0.317 ms`, `138/400`, `288/288` EXACT），表明 `hexagon-clang -O2` 已内联并自动外提该不变量，额外 64-bit 参数略增寄存器压力

---

## 2. R13 第一阶段：正确性修复与目标验证闭环

### 2.1 修改文件清单（最小范围、可回退）

| 文件 | 变更内容 | 对应编号 |
|---|---|---|
| `src/fixed/dsp/fixed_prefill_hmx.c` | `fixed_prefill_hmx_destroy()` 逐项检查 `HAP_compute_res_hmx_unlock`、`HAP_compute_res_release` 与 `power(h, 0)` 返回值，任一步骤失败均保留对应状态位、不释放 `h` 与子缓冲并返回 `-1`（支持无重复解锁/释放的幂等重试）；`fixed_prefill_hmx_unlock()` 仅在解锁成功后清零 `h->locked`；新增 `-DFIXED_PREFILL_HMX_MUTATION_IGNORE_POWER_OFF` 变异钩子 | `R12-P1-01` |
| `src/fixed/dsp/fixed_prefill.c` | 移除 `fixed_prefill_destroy()` 中 `fixed_prefill_hmx_destroy()` 前的冗余 `fixed_prefill_hmx_unlock()` 调用，由 `fixed_prefill_hmx_destroy` 统一拥有多阶段清理状态机 | `R12-P1-01` |
| `src/fixed/dsp/fixed_prefill_kernels.h` & `.c`、`src/fixed/dsp/fixed_project.c`、`tests/fixed/unit/test_fixed_prefill.c` | `fixed_prefill_swiglu_part()` 增加显式 `size_t worker_idx` 参数（消除 `((first / rows) & 3u)` 在非均匀行数下的槽位碰撞），校验 `worker_idx < 4` 与 `vtcm_scratch` 128B 对齐；在 C 源码中增加 `SWIGLU_VTCM_LUT` 编译期 `#error` 宏依赖与 `LUT8` 互斥检查 | `R12-P2-02` |
| `src/fixed/dsp/fixed_prefill_softmax.{h,c}`、`fixed_prefill_hmx.{h,c}`、`fixed_project.{h,c}`、`fixed_prefill.c`、`scripts/build.sh` | 新增显式实验宏 `-DDECODER_BLOCK_FIXED_T512_SOFTMAX_VTCM_LUT`（默认关闭，含编译期 `#error` 禁止与 `SOFTMAX_DIRECT_LOOKUP` 混用，保留变量长表、首零哨兵、`entries <= UINT16_MAX` 融合条件与 `panel->sums` 契约）用于 R13 单因素隔离实测；因实测 `REJECT`，默认不启用 | `R12-P2-04` |

### 2.2 第一阶段与回归门禁实测清单（全部本轮重跑）

| 阻塞项 / 门禁 | 实际执行命令 | 结果 | 证据类型 | 产物路径 |
|---|---|---|---|---|
| `R12-P1-01` 多阶段清理 + 组合失败 + 双变异 | `python3 build/r13-phase1-20261220/test_r12_p1_01_cleanup.py` | **PASS**（clean 4 大组含单步与 4 阶段串联失败重试；`FREE_UNDRAINED_OWNER` `exit=171`，`IGNORE_POWER_OFF` `exit=181`） | `REPLAY` | `build/r13-phase1-20261220/test_r12_p1_01_cleanup.py` |
| `R12-P1-03` & `R12-P2-02` SwiGLU VTCM Gather 全 65536 索引 + 非均匀 `rows=5` + 3 变异 + 编译期 `#error` | `python3 build/r13-phase1-20261220/test_swiglu_vtcm_gather_v73.py`（真实 `hexagon-clang -mcpu=hexagonv73 -mhvx -mhvx-length=128B` + `hexagon-sim --mv73` + 256 KiB VTCM 映射 `(__rdcfg(0x038)<<16)`） | **PASS**（全 `0..65535` 独立置换表、极值边界、guard-reject FP64 回退、非均匀 `rows=5` 4-worker 显式槽位、`0xA5` 哨兵、未对齐与 `worker_idx>=4` 拒绝、非 64 尾部、multiplier-disabled 全通；`LUT8` 冲突编译拦截 `rc=1`；`mut_drop_vdeal` / `mut_bad_offset` / `mut_skip_fb_mat` 3/3 命中 `FAIL`） | `RAW`（v73 VTCM 仿真） | `build/r13-phase1-20261220/swiglu_vtcm_*.sim.log` |
| `R12-P1-03` ACTPAR 独立标量布局参考 + 哨兵 + 4 线程 TSan 并发 | `test_actpar_v73_r13.py` + `clang-9 -fsanitize=thread test_actpar_concurrent_tsan.c` | **PASS**（v73 独立标量布局 `18/18` + `0xA5` 哨兵；4 线程真实并发 TSan `10/10` 0 race） | `RAW`（v73 仿真 + Host TSan） | `build/r13-phase1-20261220/test_actpar_v73_r13.sim.log`、`test_actpar_concurrent_tsan.c` |
| `R12-P2-04` Softmax VTCM Gather 真实 v73 VTCM 差分 + 编译守卫 + 双变异 | `python3 build/r13-phase2-20261220/test_softmax_vtcm_gather_v73.py` | **PASS**（`66/66` 用例覆盖 `visible={1,63,64,65,127,128,129,255,256,511,512}`、真实 `exp_entries=4492` 与截断表 `17`、全相等/单峰 `65535` 饱和、`panel->bytes` 与 `panel->sums` 逐字节匹配独立标量；`DIRECT_LOOKUP` 冲突 `rc=1`；`mut_drop_vdeal` 与 `mut_pre_sat_sum` 均命中 `FAIL`） | `RAW`（v73 VTCM 仿真） | `build/r13-phase2-20261220/softmax_vtcm_*.sim.log` |
| Prefill / 生命周期 / 服务集成 / TSan / 动态隔离 / 仓库与 Python 单测 | `run_r13_all_host_gates.sh` + `test_fixed_prefill.sh` + `test_fixed_tsan.sh` | **PASS**（动态零回归 `114/114` 函数、`9/9` ALLOC 段；`check_repository.py`；Python 单测含 `test_build_contract` 新增 R13 宏守卫；`test_fixed_qk_pipeline.sh`；`test_fixed_lifecycle.sh` 4/4 `fixed-lifecycle.JkPpGH`；`test_fixed_service.sh`；`test_fixed_tsan.sh` `build/r13-phase1-20261220/tsan-r13` 0 race 且 `source-before.sha256` 199/199 全匹配） | `RAW`（Host / v73-sim） | `build/r13-phase1-20261220/tsan-r13/`、`build/r12-phase1-20261220/dynamic-isolation-r12.json` |

### 2.3 P1 验收项状态总表

| 编号 | 描述 | 状态 | 证据类型 | 剩余缺口 |
|---|---|---|---|---|
| `R12-P1-01` | HMX power-off / release / unlock 多阶段清理与幂等重试 | **PASS**（Host/静态/变异层）；物理硬件 DM0 挂起注入 `UNVERIFIED` | `STATIC + REPLAY` | 未在物理芯片人为挂死 DM0（按规则禁止破坏性硬件操作）；`INFLIGHT` 下 `dmwait` 有界性待 SDK 规格确认 |
| `R12-P1-02` | Formal `summarize.py` 正确位置参数调用与完整 `verdict.tsv` 归档 | **PASS**（门禁已真实执行并归档；`acceptance=FAIL` 按设计阻断未批准候选） | `RAW` | 见 §3.4 逐项 `verdict.tsv` |
| `R12-P1-03` | VTCM Gather 全 65536 索引 + ACTPAR 独立布局目标差分与变异 | **PASS**（v73 VTCM 仿真层）；多 session 真机并发仲裁仍为 `PARTIAL` | `RAW`（v73 VTCM 仿真） | 尚未在物理芯片运行多 session 并发锁抢占测试 |
| `R12-P1-04` | 生产默认晋级、外部函数栈上限与外部生产客户端集成 | **BLOCKED** | `STATIC + RAW` | `stack_audit --require-external-budgets` 因 `vsnprintf`/`floor` 返回 `rc=2`；正式 `build` 门禁 `FAIL`；外部生产客户端未端到端集成；10–30 分钟无 USB 供电热平衡 `UNVERIFIED` |

---

## 3. R13 第二阶段：构建身份、Softmax 实证否决、角点对照与设备端 1 Hz 持续负载

### 3.1 构建身份与栈审计（全部来自同一 R13 硬化源码快照）

| 构建变体 | `libqcs_decoder_block_skel.so` SHA-256（前 16 位） | FastRPC 入口静态栈（上限 8192 B） | Worker 入口静态栈（上限 4096 B） | `--require-external-budgets` |
|---|---|---|---|---|
| **`r13-max-base`**（保留候选） | `b4ccea4a0fdb123b` | `5840 B` | **`3280 B`**（较 R12 `3320 B` 下降 `40 B`） | `rc=2`（外部符号未知） |
| `r13-max-softmax-vtcm`（实验） | `7ee62c4f87610e25` | `5840 B` | `3280 B` | `rc=2` |
| **`r13-turbo-base`**（保留候选） | `6f353c896a81f0a6` | `5840 B` | `3280 B` | `rc=2` |
| `r13-turbo-softmax-vtcm`（实验） | `c0d2051dd12d8dc0` | `5840 B` | `3280 B` | `rc=2` |
| `r13-diag-softmax-vtcm`（诊断） | `67602ce9daffce73` | `6512 B` | `3280 B` | `rc=2` |

> 完整 64 位 SHA-256 归档于 `build/r13-phase2-20261220/builds-manifest.json`。

### 3.2 真实 `exp_entries` 测量与 `SOFTMAX_VTCM_LUT` 单因素 2×ABBA + 同配置角点 ABBA（QCS8550，`n=20/arm`，`288/288` EXACT）

- **真实表长测量（`OBSERVED`，来自 `fixed_t512.bin`）**：
  - `masked_qk` / `masked_qk_ncf`（PREFILL `graph=2`, `scale=0.00231513311155`）：**`exp_entries = 4,492`（仅 `8,984 B` = `8.77 KiB`）**。
  - `scaled_qk` / `scaled_qk_nfc`（PREFILL `graph=2`, `scale=0.000840756460093`）：`exp_entries = 12,368`（`24,736 B`）。

| 实验（严格 2×ABBA，`n=20/arm`） | Arm A T512 P50（ms） | Arm B T512 P50（ms） | ΔP50（ms） | `B < A` | Paired T512+T1 P50（ms） | 数值一致性 | 实验决定 |
|---|---:|---:|---:|---:|---|---|---|
| **Exp 1（MAX 单因素）**：`r13-max-base` vs `+SOFTMAX_VTCM_LUT` | `62.299` | `62.751` | **`+0.452`** | `128/400` | `68.902 -> 69.207` | `288/288` EXACT | **`REJECT`** |
| **Exp 2（TURBO 单因素）**：`r13-turbo-base` vs `+SOFTMAX_VTCM_LUT` | `70.474` | `70.352` | **`-0.122`** | `204/400` | `77.423 -> 77.387` | `288/288` EXACT | **`REJECT`** |
| **Exp 3（同配置角点 ABBA）**：`TURBO` vs `MAX` | `69.645` | **`62.526`** | **`-7.119`** | **`400/400`** | `76.692 -> 68.906` | `288/288` EXACT | 实证角点差（`OBSERVED`） |
| **Exp 4（MAX 单因素 AV Epilogue）**：`r13-max-base` vs `+AV_EPILOGUE_OPT` | `62.296` | `62.613` | **`+0.317`** | `138/400` | `68.892 -> 69.133` | `288/288` EXACT | **`REJECT`** |

- **诊断归因确认**：`r13-diag-softmax-vtcm` 测得 `SOFTMAX_WORK = 6.6404 ms`（对比 R12 `6.3956 ms` 反而增加 `+0.245 ms`），`SWIGLU = 5.2169 ms`、`PROJECT = 10.9523 ms`、`PREP = 10.0685 ms`、`QK_WORK = 7.1310 ms`、`AV_WORK = 3.8051 ms`。
- **物理根因（核心实证边界）**：SwiGLU 表为 `128 KiB`（远超 Hexagon `32 KiB` L1D 缓存），标量查表存在大量 L1D/L2 缺失，因此 VTCM `vgather` 带来 `-7.02 ms` 显著收益；而 Softmax 真实变长表仅 `8.98 KiB`（热点 delta 集中在 `< 2 KiB`），已 `100%` 常驻 L1D 缓存，改走 VTCM `vgather` + `vdeal` + 4 worker VTCM bank 争用反而增加额外开销。

### 3.3 连续 Short / Long Decode 对照（`MAX`，`144/144` EXACT）

来源：`build/r13-phase2-20261220/decode-max-base-vs-softmax-vtcm.json`：
- **Short**（`L=0..511`, `n=5120` tok / `10` seq）：per-token P50 `6.1327 -> 6.1184 ms`（`-0.0142 ms`），seq_sum P50 `3170.39 -> 3163.65 ms`，`72/72` EXACT。
- **Long**（`L=3968..4095`, `n=1280` tok / `10` seq）：per-token P50 `17.4969 -> 17.1943 ms`（`-0.3025 ms`），seq_sum P50 `2313.96 -> 2241.92 ms`，`72/72` EXACT。

### 3.4 正式 `summarize.py` 门禁实测结果（直接针对保留候选 `r13-max-base`，`RAW`，`exit=1`）

来源：`build/r13-phase2-20261220/formal-summarize-r13-max-base.log` 与 `formal-summary-r13-max-base/verdict.tsv`（针对保留候选 `r13-max-base`, `skel=b4ccea4a0fdb`）：
- **`PASS`**：`collection (formal)`、`device`、`inputs (manifest)`、`environment`、全部 **6/6 数值门禁**（`numeric.short.{hidden_out,k_out,v_out}`、`numeric.long.{hidden_out,k_out,v_out}`）与 **2/2 重复性门禁**（`repeat.short`, `repeat.long`, `reps=6 identical bytes`）。
- **`FAIL`**：`build`（`build flags differ from the route`，候选宏未晋级默认）、`bundle`（`invalid completed.txt`，三场景超出 `qnn-0.3c-formal-d2` 两场景集合）、`acceptance`（正式发布门禁按设计不通过）。
- **`TARGET_PENDING`**：`target.short (3166.693 ms)`、`target.long (2248.802 ms)`、`target.prefill (none)`。

### 3.5 设备端本地单调时钟 1 Hz 持续负载（`r13-max-base` & `r13-turbo-base`，彻底修复 `R12-P2-01` 48.89s 采样空洞）

采用设备端本地 `/proc/uptime` 预缓存 thermal zone 采样脚本 `ondevice_thermal_sampler.sh`（0 `adb` 轮询阻塞、0 读取错误），每工作点运行 **90s 连续 Prefill+Next + 60s 连续 Decode**，来源：`build/r13-phase2-20261220/r13-sustained-ondevice-1hz-summary.json`（**注：本组未混用独立 12s `sysMonApp` 作为全程硬件证据；90s/60s 窗口仍标明非多分钟热平衡**）：

| 保留候选 | 负载模式 | 有效样本 & 占空比 | 30s 分窗 P50（`[0,30) / [30,60) / [60,100)`, ms） | 全窗 P50 / P95 / P99 / Max（ms） | 设备端热采样（`n` / 中位间隔 / 最大间隔 / 错误数 / 1Hz 验收） | `NSP` 温度起止、峰值与斜率 / 供电状态 |
|---|---|---|---|---|---|---|
| **`r13-max-base`** | 90s Prefill+Next | `1254` T512 (`97.45%`, `pf/nx=1/1`) | `63.933 / 63.963 / 63.829` | `63.916 / 64.769 / 65.268 / 68.157` | **`n=74` / `1.21s` / `1.25s` / `0 err` / `PASS`** | `39.2 -> 45.1°C` (`max 46.3°C`, 斜率 `+4.02°C/min`, `Charging`) |
| **`r13-max-base`** | 60s Decode | `9728` T1 (`99.63%`, `exact=1`) | `6.044 / 6.088 / 6.250` | `6.075 / 7.002 / 8.421 / 22.173` | **`n=51` / `1.21s` / `1.24s` / `0 err` / `PASS`** | `42.4 -> 42.0°C` (`max 42.8°C`, 斜率 `-0.40°C/min`, `Charging/Not charging`) |
| **`r13-turbo-base`** | 90s Prefill+Next | `1127` T512 (`97.49%`, `pf/nx=1/1`) | `71.292 / 71.213 / 71.253` | `71.252 / 72.635 / 73.723 / 79.562` | **`n=74` / `1.22s` / `1.25s` / `0 err` / `PASS`** | `42.0 -> 43.6°C` (`max 44.4°C`, 斜率 `+1.08°C/min`, `Charging`) |
| **`r13-turbo-base`** | 60s Decode | `8704` T1 (`99.65%`, `exact=1`) | `6.536 / 6.537 / 7.420` | `6.549 / 7.611 / 8.967 / 16.627` | **`n=50` / `1.21s` / `1.24s` / `0 err` / `PASS`** | `41.6 -> 39.2°C` (`max 42.0°C`, 斜率 `-2.44°C/min`, `Charging/Not charging`) |

---

## 4. 下一步探索方向（面向 60 ms P50 探索目标，非性能承诺）

基于 R13 实证，`PROJECT`（`10.95 ms`）、`PREP/RMS`（`10.07 ms`）、`QK_WORK`（`7.13 ms`）、`SOFTMAX_WORK`（`6.64 ms`）、`BIAS_ROPE`（`5.95 ms`）、`SWIGLU`（`5.22 ms`）与 `AV_WORK`（`3.81 ms`，其中 `AV_REQUANT_WORK = 2.47 ms`）构成了主要耗时：
1. **不再尝试把 `< 32 KiB` L1D 常驻表搬入 VTCM**（`SOFTMAX_VTCM_LUT` 已证伪）。
2. **R14 高价值热点**：
   - `RMSNorm` 4%–5% 冷回退路径减枝/分支优化（严守精确 `RMS_HVX_SUM` 与 Lazy Exact Root，不碰 `EXACT_ROOT_ONCE`）；
   - `QK_WORK`（`7.13 ms`）与 `AV_REQUANT_WORK`（`2.47 ms`）的 HVX epilogue 向量化与打包融合；
   - 保持 `r13-max-base`（`62.299 ms`）与 `r13-turbo-base`（`70.474 ms`）作为 R13 硬化候选，待 `R12-P1-04` 闭环后再申请维护者批准生产晋级。

---

## 5. 限制与未验证事项（诚实边界）

1. **未晋级生产默认路径（`R12-P1-04`: `BLOCKED`）**：正式 `summarize.py` `build/bundle/acceptance` 门禁按设计 `FAIL`，未修改默认宏或放松阈值。
2. **外部函数栈上限（`UNVERIFIED`）**：`stack_audit.py --require-external-budgets` 仍返回 `rc=2`（`vsnprintf`/`floor` 外部符号栈帧未知）。
3. **物理硬件 DM0 挂起与多 Session 真机并发抢占（`UNVERIFIED` / `PARTIAL`）**：多阶段清理与双变异已在真实代码抽取回放闭环，未做破坏性物理硬件挂起注入。
4. **10–30 分钟无 USB 供电热平衡与独立功耗仪（`UNVERIFIED`）**：本轮设备端本地采样已消除 `adb` 48.89s 采样空洞（`max_gap=1.25s`, 0 errors），但 90s MAX Prefill 仍处于 `+4.02°C/min` 升温中且接入 USB 充电，尚未构成多分钟热平衡或独立能效比较。
5. **模型质量与 QNN 17-node 中间 dump（`N/A` / `UNVERIFIED`）**：仅验证单 decoder block 精确数值契约，不声称整模型生成质量。
