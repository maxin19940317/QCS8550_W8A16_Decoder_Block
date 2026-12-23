# R17 Execution Handoff（2026-12-23）

> **审查范围**：单量化 Transformer Decoder Block（`qnn_aligned_fixed_a16_v1`，QCS8550 / SM8550 Hexagon v73，HMX + 128B HVX）。**不声称完整 LLM 模型端到端 token 吞吐**。
> **冻结源码快照**：`HEAD = c6b0677`（已推送 `origin/main`，`frozen-source.sha256` `346` 文件冻结，4 套构建 `verify_frozen_snapshot.py` 均 `0 mismatch`）。

---

## 1. R16 评审 6 项 P1 + 4 项 P2 闭环总表

| ID | 问题描述 | 修复方案与位置 | 验证方式与结论 |
| :---: | :--- | :--- | :---: |
| **R16-P1-01** | RMSNorm 原生路径对精确负整数多减 1，通用 `≤1 ULP` 界缺依据 | [fixed_prefill.c](../../../src/fixed/dsp/fixed_prefill.c) 将 `est < 0` 改为 `float(trunc(cl)) > cl`；删除无条件 `≤1 ULP` 声明 | **PASS**（Hexagon v73 模拟器 `32/32 exact`，覆盖 `-1/-2/-0.0/±0.0001/±32768`） |
| **R16-P1-02** | T512 原生输入编码静默进入 T1 Decode | [fixed_kernels.c](../../../src/fixed/dsp/fixed_kernels.c) 将 T1 `fixed_encode_host_input`（`hvx=0`）固定走严格 `fp64` `encode_finite_strict` | **PASS**（Host UBSan `x=-0.5001f -> 32767`；真机 `next.k/v` `0/128`、Short/Long Decode `18/18` BIT-EXACT） |
| **R16-P1-03** | Strict/Native 身份未分离，DUMP 剥离默认优化栈 | [scripts/build.sh](../../../scripts/build.sh) 新增 `-DDECODER_BLOCK_FIXED_T512_STRICT`；`build-identity.txt` 写入 `numeric_contract`；正交化 `T512_DUMP` | **PASS**（4 套构建身份全部命中 + `test_build_contract.py` `47/47 OK`） |
| **R16-P1-04** | 并行 Commit 结构体不兼容 + `dispatch` 前写 `b->keys/b->values` | [fixed_block.c](../../../src/fixed/dsp/fixed_block.c) 统一单一文件级 `struct fixed_commit_work`；移除 `dispatch` 前 `memcpy`，改由 worker 在调度准入通过后从 `prefill_keys/values` 发布 | **PASS**（编译零告警 + 单元回归全绿） |
| **R16-P1-05** | 构建身份、张量、设备验收证据链不完整 | 全部构建基于干净 `c6b0677` 冻结快照（`0 mismatch`）；Bundle 附完整 `tests/`、`tools/`、`contracts/`、4 套 `build-identity.txt`、逐张量 SHA-256 与去零点 SNR、Short/Long Decode、60s 1 Hz 热稳态 | **PASS**（局部运行期未闭环项见第 6 节） |
| **R16-P1-06** | AV 原生分支 `int32` 行修正溢出 | [fixed_prefill_hmx.c](../../../src/fixed/dsp/fixed_prefill_hmx.c) 补 `ve.offset ∈ [-255, 0]` 与 `int64` 安全界 `p_total <= INT32_MAX / 255`，越界无缝回退精确 `int64` 路径 | **PASS**（Host UBSan 零溢出，`512×65535` 拒绝进窄路径） |
| **R16-P2-01** | Softmax 4-row `row0 + 4` 整数回绕 | [fixed_prefill_softmax.c](../../../src/fixed/dsp/fixed_prefill_softmax.c) 改为 `row0 > FIXED_AV_PANEL_ROWS - 4`；修复 strict 下 `fixed_project.c` 未用变量 `at0` | **PASS**（Host UBSan `SIZE_MAX-3 / 61 / 64` 返回 `-1` 且零污染） |
| **R16-P2-02** | `audit_hotloop_asm.py` 空匹配退出 0 + 嵌套循环重复计数 | [audit_hotloop_asm.py](../../../.agents/skills/npu-kernel-engineer/scripts/audit_hotloop_asm.py) 空输入/未命中非零退出 + `hw_loop_unique_hvx_spills` 去重；刷新 `.agents/manifest.sha256` | **PASS**（`130/130` manifest + `.agents/tests` `21/21 OK`） |
| **R16-P2-03** | `README.md` 性能表头混用 `288/288 EXACT` 与原生路径 | [README.md](../../../README.md) 明确分列 `strict_fp64_reference` 与 `native_qf32_approx` | **PASS**（`check_repository.py` PASS） |
| **R16-P2-04** | `INPUT_PARALLEL + FAKE_PIPELINE` 跳过有限性检查 | [fixed_prefill.c](../../../src/fixed/dsp/fixed_prefill.c) 当 `p->projector == NULL` 回退标量检查；[test_fixed_prefill.c](../../../tests/fixed/unit/test_fixed_prefill.c) 补充四分区 NaN/±Inf 拒绝与哨兵验证 | **PASS**（`test_fixed_prefill.sh` 12 变体全绿） |

---

## 2. 单一冻结快照全场景实测性能（`OBSERVED`，`c6b0677`）

所有 4 套产物均来自同一冻结快照 `c6b0677`（`verify_frozen_snapshot.py` 均 `0 mismatch`）：

| 构建变体 | `numeric_contract` | T512 P50 / P95 (ms) | T1 Next P50 (ms) | Short Decode 步 P50 / 序列总 P50 | Long Decode 步 P50 / 序列总 P50 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`native-max`** | `native_qf32_approx` | **`34.923` / `35.998`** | `6.731` | `6.175 ms` / `3218.7 ms` (`n=3072`) | `17.290 ms` / `2229.0 ms` (`n=768`) |
| **`native-turbo`** | `native_qf32_approx` | **`38.327` / `39.073`** | `7.235` | — | — |
| **`strict-max`** | `strict_fp64_reference` | **`52.012` / `53.192`** | `6.409` | `6.250 ms` / `3227.4 ms` (`n=3072`) | `17.437 ms` / `2263.0 ms` (`n=768`) |

> 另注：本轮对 `PREP / RMSNorm`（`4.274 ms`）做了双路交错 + HVX 归约单因子 `2×ABBA` 实验，实测 `34.829 -> 34.803 ms`（`-0.026 ms / -0.07%`，噪声内，主循环仍余 3 次 spill），已判定 **`REJECT`** 并彻底回退至 `c6b0677`。

---

## 3. 同快照 Strict vs Native 逐张量精度与 SHA-256（`rep1`）

| Tensor | 差异占比 | 码差 `p50 / p95 / p99 / max` | 去零点 `zc_cos` | 去零点 `zc_snr` | Native SHA-256 前 16 位 | Strict SHA-256 前 16 位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `prefill.hidden_out.u16` | `4.95%` (`22696/458752`) | `0 / 0 / 1 / 2` | `0.9999971236` | `52.40 dB` | `d1601a9b685dbc03` | `662aed21368d3a99` |
| `prefill.k.u16` | `19.48%` (`12765/65536`) | `0 / 1 / 3 / 25` | `0.9999999822` | `74.49 dB` | `860812023dbead70` | `39bc1f4f787305ce` |
| `prefill.v.u16` | `2.43%` (`1594/65536`) | `0 / 0 / 6 / 63` | `0.9999998971` | `66.86 dB` | `daf3d80b43ed06c1` | `d76846c187db0a2d` |
| `next.hidden_out.u16` | `65.85%` (`590/896`) | `1 / 3 / 4 / 7` | `0.9999996130` | `61.08 dB` | `e6c2f141c85862e1` | `dc2b7069fda66f57` |
| **`next.k.u16`** | **`0.00%` (`0/128`)** | **`0 / 0 / 0 / 0`** | **`1.0000000000`** | **`inf dB`** | **`629bd1f5efc14b7d`** | **`629bd1f5efc14b7d`** |
| **`next.v.u16`** | **`0.00%` (`0/128`)** | **`0 / 0 / 0 / 0`** | **`1.0000000000`** | **`inf dB`** | **`73fb0f0555d55e95`** | **`73fb0f0555d55e95`** |
| Short Decode (`512` 步) | `0%` | **`18/18` Tensor EXACT** | — | — | 逐字节一致 | 逐字节一致 |
| Long Decode (`L=3968..4095`) | `0%` | **`18/18` Tensor EXACT** | — | — | 逐字节一致 | 逐字节一致 |

---

## 4. 60 秒 1.000 Hz `CLOCK_MONOTONIC` 持续热稳态（`native-max`）

- **连续负载**：`60.014 s` 内完成 `2,724` 次调用（`1,362` 轮 Prefill+Next），RPC 占空比 `96.28%`，首尾校验 `pf_exact_first=1, pf_exact_last=1, nx_exact_first=1, nx_exact_last=1, close_rc=0`。
- **窗口稳态（零降频）**：`[0s, 30s)` P50 `35.532 ms` / P95 `36.164 ms`；`[30s, 60s)` P50 `35.536 ms` / P95 `36.164 ms`（漂移 `+0.0045 ms`，`min = 33.111 ms`）。
- **同源遥测**：`CLOCK_MONOTONIC`，`nsp_zone_count=4`，`samples=62`，`same_clock_overlap_pct=98.51%`，`effective_hz=1.0000 Hz`（`median_dt=0.999999 s`, `max_dt=1.000969 s`），`missed_deadlines=0`，`read_errors=0`，NSP 温度 `34.0°C -> 47.5°C`（峰值 `48.3°C`）。

---

## 5. `c6b0677` 最新 `--profile` 分段归因（仅作热点归因）

DSP 内互斥壁钟 `FULL_CALL p50 = 31.547 ms`（`19.2 MHz`, `n=5`, `rep>=1`）：
- `PROJECT` `10.513 ms`（33.3%） · `PREP` `4.274 ms`（13.5%） · `SOFTMAX_WORK` `3.334 ms`（10.6%） · `SWIGLU` `3.005 ms`（9.5%） · `BIAS_ROPE` `2.788 ms`（8.8%） · `QK_WORK` `2.573 ms`（8.2%） · `AV_WORK` `1.851 ms`（5.9%） · `MIDDLE` `1.431 ms`（4.5%，`INPUT_CHECK=0.137 ms`） · `COMMIT` `1.413 ms`（4.5%） · `ATTENTION` `0.242 ms`（0.8%） · `KV_CONVERT` `0.156 ms`（0.5%）。

---

## 6. 门禁与未验证项诚实声明
- `check_repository.py`：**PASS** · `test_build_contract.py`：**47/47 OK** · `.agents/tests`：**21/21 OK** · `.agents/manifest.sha256`：**130/130 match**
- `dynamic_a16_v1` 反汇编回归：**`114/114 functions 0 diff` PASS**
- 静态直接调用栈审计：Fixed main `3776 B / 8192 B`、worker `2184 B / 4096 B`（**PASS**；外部 SDK/libc 运行期栈深 **`UNVERIFIED`**）
- 宿主 TSan：**`NOT RUN`**（当前宿主缺 `libtsan_preinit.o`）
- `c6b0677` Multi-Session 并发探针：**`NOT RUN`**
- QNN 17-node 真实 dump 全节点对拍：**`NOT RUN`**（生产默认晋级仍保持 `BLOCKED` 至外部栈预算与真实 17-node 验收闭环）
