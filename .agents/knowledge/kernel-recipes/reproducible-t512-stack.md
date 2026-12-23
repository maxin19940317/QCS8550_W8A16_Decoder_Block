# SM8550/QCS8550 Fixed 路线 T512 复现配置栈（R17 封版）

- **归属域**：全栈构建 / 性能复现 / 发布验收
- **目标**：在 QCS8550/kalama（`soc_id=603`，Hexagon v73，SDK `6.6.0.0`，Tools `19.0.07`）上端到端复现封版 `c6b0677`：
  - **默认 Native `qf32` 栈**：MAX **`34.923 ms`** / TURBO **`38.327 ms`**（T1 Next `6.731 ms`，Short/Long Decode `18/18` 与 Strict 逐字节一致，60s 1.000 Hz 压测零降频）。
  - **显式 Strict `fp64` 参考栈**（`-DDECODER_BLOCK_FIXED_T512_STRICT`）：MAX **`52.012 ms`**（全张量严格 `fp64` 契约，较 R15 `59.952 ms` 净降 `-7.94 ms`）。
- **适用范围**：单个量化 W8A16 decoder block（`qnn_aligned_fixed_a16_v1`），不声称完整模型 token 吞吐。

## 1. 封版精简构建命令（3-Macro 默认 / 4-Macro Strict）

```bash
# 1) 默认硬件原生 HVX qf32 栈（build-identity 标注 numeric_contract=native_qf32_approx）
bash scripts/build.sh build/fixed-t512-native-max \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 \
    -DDECODER_BLOCK_FIXED_T512 \
    -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX

bash scripts/build.sh build/fixed-t512-native-turbo \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 \
    -DDECODER_BLOCK_FIXED_T512 \
    -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO

# 2) 显式严格 fp64 参考栈（build-identity 标注 numeric_contract=strict_fp64_reference）
bash scripts/build.sh build/fixed-t512-strict-max \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 \
    -DDECODER_BLOCK_FIXED_T512 \
    -DDECODER_BLOCK_FIXED_T512_STRICT \
    -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX

# 3) 正交节点采样（DUMP 不再剥离默认优化栈，直接采样实际运行候选）
bash scripts/build.sh build/fixed-t512-dump1-max \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 \
    -DDECODER_BLOCK_FIXED_T512 \
    -DDECODER_BLOCK_FIXED_T512_DUMP=1 \
    -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX

# 4) 分段归因诊断构建（仅作分段归因，绝不作为正式壁钟性能结论）
bash scripts/build.sh build/fixed-t512-profile-max --profile \
    -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 \
    -DDECODER_BLOCK_FIXED_T512 \
    -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX
```

## 2. 复现与溯源检查清单（强制顺序）

1. **构建前冻结单一源码快照**：在 `PYTHONDONTWRITEBYTECODE=1` 环境下执行 `python3 .agents/skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py freeze --root . --output build/<run>/frozen-source.sha256`。
2. **Host / Sim / 契约门禁**：运行 `check_repository.py`、`test_build_contract.py`（`47/47`）、`test_fixed_{prefill_destroy,decode_hmx,qk_pipeline,prefill}.sh` 及 `.agents/tests`（`21/21`）。
3. **目标端构建与零回退验证**：
   - 校验 `verify_frozen_snapshot.py verify` 全构建 `0 mismatch`；
   - 通过 `tools/common/compare_disassembly.py` 确认 `dynamic_a16_v1` `114/114` 函数 `0 diff`；
   - 运行 `.agents/skills/npu-kernel-engineer/scripts/audit_hotloop_asm.py` 核查热循环寄存器驻留与 HVX spill。
4. **真机执行（`tools/common/run_device.py --transport <id>`）**：
   - 运行 `--mode formal --scenes prefill short long`，校验 Short/Long Decode 与 `next.k/v` 在 Native vs Strict 间 `0 diff`；
   - 运行统一 `CLOCK_MONOTONIC` `1.000 Hz` 持续压测（`.agents/skills/npu-performance-engineer/scripts/ondevice_thermal_monotonic.c` + `analyze_sustained_monotonic.py`），核验 `same_clock_overlap_pct >= 98%`、`effective_hz ~ 1.000`、`missed_deadlines == 0`、`read_errors == 0`。
