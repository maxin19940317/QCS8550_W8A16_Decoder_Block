# R7 Follow-up：RMS 冷路径优化、`TURBO`/`MAX` 单因子工作点与 `qurt_thread_attr_get` 栈属性实测

- **日期**：2026-12-19 / 2026-12-20
- **Route / 设备**：`qnn_aligned_fixed_a16_v1`，QCS8550（`kalama`，`--transport 1`），Hexagon SDK 6.6.0.0 / Tools 19.0.07（v73，128B HVX）
- **输入与参考**：`build/r7-followup-20261219/inputs` 与 `reference`（6 份参考已核对与已登记 R7 归档及 `build/rms-reference-refresh-20261218` 逐字节一致）
- **默认路径状态**：未修改默认构建路径；保留冻结 R7 TURBO 基线 `91.8578385 ms` 历史身份；生产默认总验收仍 `BLOCKED`（正式 build 门禁、17 节点真实 HTP dump、外部运行库栈高水位未闭环；Host Clang 9 TSan 见 `r7-followup-tsan-20261219.md` 及后续复测）。

---

## 一、RMS 冷路径两个单因子候选及组合候选（`TURBO` 无插桩 ABBA，n=20/arm）

| 实验 | Control A | Candidate B | T512 A p50 (ms) | T512 B p50 (ms) | 净变化 | T1 A → B p50 (ms) | 结论 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **split** | `base` | `+RMS_SPLIT_FALLBACK` | `92.594` | **`91.782`** | **`-0.812 ms (-0.877%)`** | `7.139 → 6.969` | **RETAIN** |
| **mask_vs_split** | `split` | `+RMS_MASK_FALLBACK` | `92.329` | **`90.564`** | **`-1.765 ms (-1.911%)`** | `7.088 → 7.005` | **RETAIN** |
| **combined** | `base` | `+RMS_SPLIT_FALLBACK +RMS_MASK_FALLBACK` | `92.455` (`p95 94.275`) | **`91.217`** (`p95 92.688`) | **`-1.238 ms (-1.339%)`** | `7.244 → 7.276` | **RETAIN（组合验证通过）** |

- **RMS 冷路径独立诊断归因**（`diag-base-run` → `diag-split-run` → `diag-mask-run`，四 worker 求和，不与 wall 混算）：
  - `RMS1`：`empty_helpers` `2,098 → 0`，`inspected_lanes` `441,344 → 374,208 → 23,777`（减少 **94.6%** 无效扫描），`fallback_worker_sum_ms` `7.578 → 7.070 → 5.075 ms`；
  - `RMS2`：`empty_helpers` `2,788 → 0`，`inspected_lanes` `424,192 → 334,976 → 18,635`（减少 **95.6%** 无效扫描），`fallback_worker_sum_ms` `6.544 → 5.911 → 4.123 ms`；
  - 两层 `fallback_lanes`（`23,777` / `18,635`）与 `exact_roots`（`512` / `512`）完全不变，证明数值判定边界与 Scalar Oracle 100% 等价。
- **组合候选（`mask`）静态栈顺带收益**：worker 镜像内小计从 `3,304 B` 降至 **`3,240 / 4,096 B`**（`fixed_prefill_rms_part` 退出最深 worker 栈链），main 镜像内小计保持 **`5,960 / 8,192 B`**（仍标 `budget_status=UNVERIFIED`，因外部函数未证明上界）。

---

## 二、`TURBO` vs `MAX` 单因子工作点对照（仅改变 `DECODER_BLOCK_DSP_CORNER`，n=20/arm）

严格与算子优化分开记账，不将工作点变化归因于 kernel 优化：

| 场景 | Control A (`TURBO`, n=20) | Candidate B (`MAX`, n=20) | 净变化 |
| --- | ---: | ---: | ---: |
| **T512 Prefill** | p50 **`92.855 ms`** (`min 88.796 / p95 94.581 / max 95.082`) | p50 **`81.683 ms`** (`min 80.251 / p95 82.966 / max 83.122`) | **`-11.172 ms (-12.032%)`**（0 样本重叠） |
| **T1 接续 Decode** | p50 `7.195 ms` (`min 6.768 / p95 7.491 / max 7.638`) | p50 **`6.396 ms`** (`min 6.107 / p95 6.775 / max 8.800`) | **`-0.799 ms (-11.104%)`** |

> 统计口径订正（R8-P2-04，2026-12-20）：统一采用 `p50 = median`、`p95 = nearest-rank ceil(0.95*n)`（n=20 取第 19 个有序样本，不取 max），已从 `build/r7-followup-20261219/max{,2}-{a1,a2,b1,b2}/prefill/raw/steps.tsv` 独立复算确认；`artifacts/source/r7-followup-rms-max-stack-20261219.tar.gz` 历史归档字节保持不可变。

- **同步 `sysMon` 与 HAP 实测关联**（`clocks.json`，`--debugLevel 1 --dcvsOption 1`）：

| 构建请求 | HAP / sysMon Q6 (MHz) | sysMon BIMC min / mean / max (MHz) | AXI RD / WR 均值 (MB/s) | HAP DCVS | `PROJECT` / `PROJ_WEIGHT_COPY` / `PREP` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TURBO` (`clock-turbo-run`) | `1401.6` | `547.35 / 2679.92 / 3194.89` | `1163.6 / 805.7` | `0` | `25.336 / 11.593 / 12.000` |
| `MAX` (`clock-max-run`) | **`1478.4`** | `547.35 / 3641.22 / 4237.29` | `1299.1 / 903.7` | `0` | **`22.153 / 9.672 / 11.199`** |

- **客观边界**：`MAX` 将 Q6 推至 `1478.4 MHz`（+5.5%）、将 BIMC 均值从 `2679.92 MHz` 推升至 `3641.22 MHz`（+35.9%，峰值 `4237.29 MHz`），但 BIMC 最小值仍会出现 `547.35 MHz`、且 `hmx_rc = -3`（HMX 时钟不可观测），因此**仍不宣称全系统锁频**。

---

## 三、unsigned PD 下公开 `qurt_thread_attr_get` 栈属性实测

在 `clock-turbo-attr` 与 `clock-max-attr` 两个独立构建中实测（`clocks.json`）：
- `context_stack_rc = -1`（unsigned PD 无法通过运行期上下文接口读取栈基址或真实高水位）；
- **`attr_rc = 0`，`attr_stack_size = 16384 B`**（公开 `qurt_thread_attr_get` 可读到 FastRPC 入口线程配置的栈容量为 `16,384 B`）。
- **严格区分**：`16,384 B` 仅是入口线程的**配置栈容量**，**不是**包含外部运行库（`vsnprintf`/`sqrt`/`floor`）在内的真实运行期高水位；完整每线程运行期高水位证明仍为 `BLOCKED / UNVERIFIED`。

---

## 四、正确性与回归验证

- **全量逐字节校验**：`build/r7-followup-20261219` 下全部 **37 轮 × 12 次调用 × 3 张张量 = 1,332 / 1,332 张输出** 与登记参考 100% 逐字节一致（`status=0, transport=0, ok=1`）。
- **short / long 六项 QNN 数值门（`decode-mask`）**：`summarize.py` 核对 `short`/`long` 的 `hidden_out`/`k_out`/`v_out` 六项数值门及 6 轮重复性全部 **PASS（0 超限行）**；总 `acceptance` 仅因候选 flags 非默认路径在 `build` 项返回预期 `FAIL`。
- **单元测试与隔离**：
  - `test_rms_cold_path.sh`（V73 映射 + 4,168 cases + 120,064 codes + 42,112 domain codes + R6 new-root mutation 捕获 + `all_safe_root_zero`/`high_only`/`lazy_root_once` 计数验证）：**PASS**；
  - `build-layout-tests.log`：**50 / 50 PASS**；
  - `dynamic-isolation.log`：dynamic 默认构建 **114 / 114 函数反汇编一致**，18 个 allocated ELF sections 一致。

---

## 五、归档登记

- **归档路径**：`artifacts/source/r7-followup-rms-max-stack-20261219.tar.gz`（含 `build/r7-followup-20261219` 的全部 `build-identity.txt`、原始 `steps.tsv`/`profile.tsv`、`sysmon/`、`summary.json`、`clocks.json`、`decode-mask-qnn-summary/verdict.tsv` 与全部测试日志，SHA-256 已登记至 `artifacts/manifest.sha256`）。
