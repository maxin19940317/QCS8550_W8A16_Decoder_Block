# SM8550/QCS8550 Fixed 路线 T512 复现配置栈（R12–R14）

- **归属域**：全栈构建 / 性能复现 / 发布验收
- **目标**：在 QCS8550/kalama（`soc_id=603`，Hexagon v73，SDK `6.6.0.0`，Tools `19.0.07`）上端到端复现 R12 冻结基线（MAX `62.107474 ms` / TURBO `69.775677 ms`）、R14 加固基线 Base（MAX `62.313750 ms` / TURBO `69.822865 ms`）及 R14 `QK_VTCM_LUT` 实验候选（MAX `61.481432 ms` / TURBO `69.039088 ms`）。
- **适用范围**：单个量化 W8A16 decoder block（`qnn_aligned_fixed_a16_v1`）。
- **发布状态**：在正式 `build` 契约与外部符号栈预算闭环前，晋级生产默认路径保持 `BLOCKED`。

## 1. 完整编译宏配置栈（`BASE_T512_FLAGS`）

将下列宏传入 `bash scripts/build.sh build/<variant_dir> ...`：

```text
-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512
-DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
-DDECODER_BLOCK_FIXED_T512_AV_PANEL -DDECODER_BLOCK_FIXED_T512_KV_PANELS
-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_QK_INTEGER
-DDECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT -DDECODER_BLOCK_FIXED_T512_SCORE_LUT
-DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE -DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
-DDECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT -DDECODER_BLOCK_FIXED_T512_QK_PIPELINE
-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER -DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX
-DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT -DDECODER_BLOCK_FIXED_T512_ROPE_MAP
-DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER
-DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_HVX
-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS -DDECODER_BLOCK_FIXED_T512_INPUT_HVX
-DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD
-DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL -DDECODER_BLOCK_FIXED_T512_FFN_GROUP=4
-DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL -DDECODER_BLOCK_FIXED_T512_AV_ZP0
-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
-DDECODER_BLOCK_FIXED_T512_PROJ_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
-DDECODER_BLOCK_FIXED_T512_RMS_HVX -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM
-DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD -DDECODER_BLOCK_FIXED_T512_RMS_OPT
-DDECODER_BLOCK_FIXED_T512_RMS_CENTERED -DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK
-DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK -DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT
-DDECODER_BLOCK_FIXED_T512_ADD_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=256
-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC -DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
-DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
```

须且仅须追加一个工作点宏：
- MAX：`-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX`
- TURBO：`-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO`

可选单因子附加项：
- R14 保留实验候选：`+ -DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT`
- 纯净诊断 profile（严禁用于正式发布墙钟 ABBA）：`+ --profile -DDECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS`
- 独立 RMS 子剖析（单独构建，避免抬高主 profile 中的 `PREP`）：`+ --profile -DDECODER_BLOCK_FIXED_T512_RMS_PROFILE`

## 2. 复现与溯源检查清单（强制顺序）

1. **构建前冻结单一源码快照**：在 `PYTHONDONTWRITEBYTECODE=1` 环境下执行 `python3 .agents/skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py freeze --root . --output build/<run>/frozen-source.sha256`。在 ABBA 各臂构建或 TSan 执行期间，严禁修改任何受控源码。
2. **Host / Sim / TSan 门禁**：依次运行 `check_repository.py`、`test_build_contract.py`、`test_fixed_prefill_destroy.sh`、`test_fixed_lifecycle.sh`、`test_fixed_tsan.sh`、`tests/run_all.sh`、4 层生命周期矩阵 + 6 项变异测试，以及 v73 `65,536`-index Gather + 8 项变异测试。
3. **目标端构建、溯源与并发审计**：
   - 构建全部变体，并通过 `compare_disassembly.py` 确认 `dynamic_a16_v1` 零回退。
   - 运行 `verify_frozen_snapshot.py verify --root . --frozen ... --identity ... --tsan ...` 校验 `0` SHA-256 mismatch。
   - 交叉编译 `.agents/skills/npu-runtime-engineer/scripts/target_concurrency_vtcm_probe.c`，用于真机多 PD / 多会话 / Owner 线程验证。
   - 同时记录 `linked_image_status=PASS`（入口 `5840/8192 B`、worker `3280/4096 B`）与严格 `--require-external-budgets`（`UNVERIFIED`）。
4. **真机执行（`tools/common/run_device.py --transport <id>`）**：
   - **正式双场景验收**：执行 `--mode formal --scenes short long` 并写入独立目录（严禁将 `prefill` 混入正式目录），随后运行 `tools/common/summarize.py <run_dir> artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz <summary_dir>` -> 预期 `bundle=PASS`、`6/6` 数值 `PASS`、`2/2` 重复性 `PASS`、`build=FAIL`、`acceptance=FAIL`（须如实保留）。
   - **纯净 Base Profile**：在 `--profile -DDECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS` 构建上运行 `prefill`，校验 `vtcm_plan_bytes <= 4,194,304` 且 `vtcm_avail_bytes == 4,194,304`（剩余 `4.000 MiB`）。
   - **`2×ABBA`（`A1 B1 B2 A2` × 2，`n=20/arm`）**：校验 `288/288` 个输出张量相对 CPU Oracle 逐字节一致（`prefill.{hidden_out,k,v}.u16`、`next.{hidden_out,k,v}.u16`），以 `.agents/tools/abba_analyzer.py` 统计，并补充连续 `short` 与 `long` Decode ABBA（各自 `72/72` 一致）。
   - **统一 `CLOCK_MONOTONIC` `1.000 Hz` 持续负载**：交叉编译 `.agents/skills/npu-power-engineer/scripts/ondevice_thermal_monotonic.c`，与 `sustained_runner` 并行运行（Prefill+Next `>= 120 s`、Decode `>= 90 s`），通过 `.agents/skills/npu-power-engineer/scripts/analyze_sustained_monotonic.py` 审计 -> 校验时钟域偏移 `0.000 s`、重叠率 `>= 98%`、`med_dt ~ 1.0000 s`、`0` 读取错误、`0` 截止期错失。
