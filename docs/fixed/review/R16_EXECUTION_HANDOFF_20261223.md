# R16 Execution Handoff（2026-12-23）

> **审查范围**：单量化 Transformer Decoder Block（`qnn_aligned_fixed_a16_v1`，QCS8550 / SM8550 Hexagon v73，HMX + 128B HVX）。**不声称完整 LLM 模型端到端 token 吞吐**。
> **基线快照**：`HEAD = f823faa`（`origin/main` 已同步，代码基线 `034f5fb`，前序里程碑 `9f25497` → `ef01dca` → `034f5fb`）。

---

## 1. 本轮核心结论与三维状态声明

| 维度 | 结论 | 说明 |
| :--- | :---: | :--- |
| **源码快照一致性** | **PASS** | 单一冻结快照（`frozen-source.sha256` `0 mismatch`）；`dynamic_a16_v1` `114/114` 函数反汇编 `0 diff` |
| **最新实测性能（MAX / TURBO T512）** | **`34.852 ms` / `38.362 ms`**（`OBSERVED`） | 较 R15 `fp64` bit-exact 栈（`59.952 ms` MAX）提速 **`-25.100 ms`（-41.87%）**；较 Plan B 晋级版 `ef01dca`（`40.741 ms` MAX / `46.198 ms` TURBO）再砍 **`-5.889 ms` MAX / `-7.836 ms` TURBO** |
| **数值契约** | **PASS（原生 HVX `qf32` 契约）** | `ef01dca` 相对 `fp64` 参考：`prefill.hidden_out.u16` `max_err = 2 ULP`、`SNR = 84.758 dB`、`cos = 0.9999999983`；`034f5fb` 3 项架构优化相对 `ef01dca` **36/36 张输出 Tensor 100% BIT-EXACT（`0 diff`）** |
| **核心单测与构建契约** | **PASS** | `check_repository.py` PASS、`test_build_contract.py` `47/47 OK`、固定路线 4 套 C 单元与故障注入全部 PASS |
| **静态 Stack 审计** | **PASS（运行期 `UNVERIFIED`）** | Fixed main `3776 B / 8192 B`、worker `2184 B / 4096 B`（外部 SDK/libc 符号运行期高水位仍为 `UNVERIFIED`） |
| **未闭环 / 限制项** | **`NOT RUN` / `UNVERIFIED`** | TSan 并发检查 `NOT RUN`（宿主缺 `libtsan_preinit.o`）；`034f5fb` 尚未补跑 Long Decode 连续序列、1 Hz `CLOCK_MONOTONIC` 持续热稳态与 Multi-Session 并发复测（`NOT RUN`） |

---

## 2. 完整提交链与变更清单（`ef3410c` → `f823faa`）

| Commit | 类型 | 核心内容 | 实验决定 |
| :---: | :---: | :--- | :---: |
| `ef3410c` | Skill V0.4.0 | 17 Skill 收敛为 7 个高内聚自包含 Skill，`.agents/tests` `20/20 PASS` | **RETAIN** |
| `161605a` | 审计工具 | 新增 Hexagon v73 热循环反汇编审计器 `audit_hotloop_asm.py`（`.agents/tests` `21/21 PASS`） | **RETAIN** |
| `9f25497` | 寄存器驻留 | 消除 `load_activation_rows` 7 次 HVX spill，栈帧 `1408 B -> 32 B`，MAX `60.428 -> 59.952 ms`（`288/288 EXACT`） | **RETAIN** |
| `bcb1c63` | 文档 | 按 `llama.cpp` 风格重构 `README.md` | **RETAIN** |
| `6a71394` | Plan B #1 | `SWIGLU_NATIVE_INT`（MAX `59.735 -> 57.503 ms`，`-2.233 ms`，HVX spill `13 -> 0`） | **RETAIN** |
| `5e78ea6` | Plan B #2 | `RMS_NATIVE_QF32`（`-5.996 ms` MAX，组合 `52.045 ms` MAX / `58.278 ms` TURBO） | **RETAIN** |
| `624d167` | Plan B #3 | `ROPE_NATIVE_QF32`（MAX `51.496 -> 49.158 ms`，`-2.338 ms`）；同期实测证伪 `PROJ_NATIVE_QF32`（`+0.915 ms`）与 `QK_NATIVE_CLAMP`（`+0.292 ms`）并彻底回退 | **RETAIN**（前 1）/ **REJECT**（后 2） |
| `2b8f278` | Plan B #4–#7 | `SOFTMAX_NATIVE_QF32`（`-2.150 ms`）、`ADD_PARALLEL`（`-2.976 ms`，`6/6` bit-exact）、`AV_NATIVE_QF32`（`-1.418 ms`）、`INPUT_NATIVE_QF32`（`-1.016 ms`）；7 项全量 vs Base MAX `60.338 -> 41.019 ms`（`-32.02%`） | **RETAIN** |
| `ef01dca` | 精度收口 + 默认晋级 | 修复 `INPUT_NATIVE_QF32` BOS 区间 `float32` 尾数相消（改为 `vx*(1/s)+(-offset+0.5f)`）及 `ROPE_NATIVE_QF32` 中间量钳位；移除 7 个散落 CLI 宏，3-macro 默认 T512 实测 `40.741 ms` MAX | **RETAIN** |
| `c8b3abb` | QK Query Pack | 4-row 纯 HVX 128B VTCM 写入，消除栈 `lo_buf/hi_buf` + 4×32B `memcpy` 与 HVX-to-Scalar 停顿（MAX `41.209 -> 37.777 ms`，**`-3.432 ms`**，36/36 `0 diff`） | **RETAIN** |
| `ad1ee17` | Softmax 4-row | 按 4-row 组分配消除 4-way False Sharing + 4-row 128B HVX 直接写 + 双路交错 `sm_exp2_neg_u16_pair`（MAX `37.484 -> 36.107 ms`，**`-1.377 ms`**，36/36 `0 diff`） | **RETAIN** |
| `034f5fb` | Input + KV HVX | `INPUT_CHECK` 4-worker 只读并行去重（保失败原子性）+ `KV_CONVERT` & `key_sum` HVX 向量化（MAX `35.857 -> 34.852 ms`，**`-1.005 ms`**，36/36 `0 diff`） | **RETAIN** |
| `f823faa` | 文档同步 | 更新 `README.md` 实测基线（`34.852 ms` MAX / `38.362 ms` TURBO） | **RETAIN** |

---

## 3. 真机单因子 `2×ABBA` 实测证据（`OBSERVED`，RAW）

所有 `2×ABBA` 均为 8-arm（`A1, B1, B2, A2, A3, B3, B4, A4`）、无 `--profile` 正式构建、同工作点未锁频（`ADVISORY`）：

| 实验阶段 | Base P50 (ms) | Opt P50 (ms) | Delta (ms) | 相对变化 | T1 Next P50 (ms) | 数值校验 | 原始路径（Bundle 内） |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| QK 4-row HVX VTCM Query Pack (`c8b3abb`) | `41.209` | `37.777` | **`-3.432`** | `-8.33%` | `6.448 -> 6.577` | 36/36 `0 diff` | `evidence/abba/qk-qpack/` |
| Softmax 4-row 零 False Sharing (`ad1ee17`) | `37.484` | `36.107` | **`-1.377`** | `-3.67%` | `6.499 -> 6.369` | 36/36 `0 diff` | `evidence/abba/softmax-4row/` |
| Input Check 去重 + KV Convert HVX (`034f5fb`) | `35.857` | **`34.852`** | **`-1.005`** | `-2.80%` | `6.538 -> 6.424` | 36/36 `0 diff` | `evidence/abba/input-kv/` |
| 3-macro **TURBO** 正式基线 (`034f5fb`) | `46.198` (`ef01dca`) | **`38.362`** | **`-7.836`** | `-16.96%` | `6.844` | 6-tensor 与 `ef01dca` 一致 | `evidence/turbo/steps.tsv` |

### `ef01dca` 诊断 Profile 分段归因（`--profile`，仅作热点定位，不作正式壁钟）
- DSP 内互斥壁钟 `FULL_CALL p50 = 38.114 ms`（`19.2 MHz`，`n=5`，`rep>=1`）：
  - `PROJECT` `10.522 ms`（Producer `9.823 ms`、暴露 Requant `0.655 ms`）
  - `QK_WORK` `6.316 ms`（探针拆解：Query Pack `3.922 ms` [64.1%]、Key Pack `0.560 ms`、Readback `0.507 ms`、HMX MM `0.077 ms`、Worker `bg_join` `0.127 ms`）→ 已由 `c8b3abb` 击穿
  - `SOFTMAX_WORK` `4.874 ms` → 已由 `ad1ee17` 优化
  - `PREP`（RMS1+RMS2）`4.151 ms`、`SWIGLU` `3.048 ms`、`BIAS_ROPE` `2.770 ms`
  - `MIDDLE` `2.042 ms`（其中 `INPUT_CHECK` `0.977 ms`）与 `KV_CONVERT` `0.903 ms` → 已由 `034f5fb` 优化
  - `AV_WORK` `1.790 ms`（`AV_PACK` `0.810 ms`、`AV_REQUANT` `0.455 ms`、`AV_HMX` `0.072 ms`）、`COMMIT` `1.437 ms`、`ATTENTION` `0.233 ms`

---

## 4. 数值精度对照（`034f5fb` 3-macro 默认构建 vs `fp64` 参考）

| Tensor | 差异元素数 / 总元素数 | `max_abs_code_error` (ULP) | Cosine Similarity | SNR (dB) |
| :--- | :---: | :---: | :---: | :---: |
| `prefill.hidden_out.u16` | `22696 / 458752` (`4.95%`) | **`2`** | `0.9999999983` | **`84.758`** |
| `prefill.k.u16` | `12765 / 65536` (`19.48%`) | `25` | `0.9999999997` | `91.666` |
| `prefill.v.u16` | `1594 / 65536` (`2.43%`) | `63` | `0.9999999988` | `86.286` |
| `next.hidden_out.u16` | `590 / 896` (`65.85%`) | `6` | `0.9999999990` | `86.783` |
| `next.k.u16` | `6 / 128` (`4.69%`) | `1` | `1.0000000000` | `102.902` |
| `next.v.u16` | `17 / 128` (`13.28%`) | `2` | `0.9999999999` | `98.110` |

> 说明：`c8b3abb`、`ad1ee17`、`034f5fb` 三项优化对 `ef01dca` 全部逐字节 `0 diff`，未引入任何额外数值误差。

---

## 5. 自动化门禁与未验证项清单

| 门禁 / 验证项 | 状态 | 备注 |
| :--- | :---: | :--- |
| `python3 tools/common/check_repository.py` | **PASS** | 三子树布局与文档规范通过 |
| `python3 -m unittest tests/common/test_build_contract.py` | **PASS** | `47/47 OK` |
| `tests/fixed/unit/test_fixed_{qk_pipeline,prefill,prefill_destroy,decode_hmx}.sh` | **PASS** | 含失败原子性、故障注入与四层生命周期测试 |
| `dynamic_a16_v1` 反汇编回归 | **PASS** | `114/114 functions 0 diff` |
| 静态直接调用 Stack 审计 | **PASS** | Fixed main `3776 B / 8192 B`、worker `2184 B / 4096 B` |
| 外部符号运行期 Stack 高水位（`--require-external-budgets`） | **UNVERIFIED** | 外部 SDK/libc 符号运行期栈预算未提供 |
| TSan 并发检测 | **NOT RUN** | 当前宿主缺少 `libtsan_preinit.o` |
| `034f5fb` 序列级 Long Decode / 1 Hz 持续热稳态 / Multi-Session 复验 | **NOT RUN** | 本轮聚焦单 Block T512 热点突破，待下轮补齐 |
| QNN 17-node 完整真实 dump 逐节点对拍 | **NOT RUN** | 无新 QNN dump，不宣称 QNN bit-exact |

---

## 6. 下一轮（R17）建议优先事项
1. **验收补齐**：对 `034f5fb` 补跑 Long Decode 序列对比、1 Hz `CLOCK_MONOTONIC` 持续热稳态及 Multi-Session 并发探针。
2. **剩余性能热点（若冲 `< 33 ms`）**：
   - `PREP` / `RMSNorm`（`4.151 ms`）：消除 `fixed_prefill_rms_part` 主 `loop0` 残留的 4 次 HVX spill（`i/p=1.74`）；
   - `AV_WORK`（`1.790 ms`）：优化占 45% 的 `AV_PACK_WORK`（`0.810 ms`）；
   - `BIAS_ROPE`（`2.770 ms`）：消除 `rope_rows_hvx` `loop1` 的 1 次 HVX spill 并提升 `i/p=1.98`；
   - `T1 Decode`（`6.424 ms`）专项独立 Profile 与优化。
