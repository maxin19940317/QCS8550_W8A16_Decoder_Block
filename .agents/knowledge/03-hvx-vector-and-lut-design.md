# 03 · HVX 向量算子、查表设计与反汇编效率审计

> **核心思维**：HVX 优化不是“调用了几个 `Q6_*` intrinsic 就完事”，而是要消灭热路径里的一切隐蔽标量、栈缓冲重同步、低 VLIW 打包密度与寄存器 spill，并用真实 Hexagon v73 反汇编验收。

---

## 1. 算子级向量化设计原则
- **零隐蔽标量**：热循环禁止逐元素 `double`、`exp/floor/ldexp`、除法/取模、`malloc/free`、日志与计时；拒绝“HVX load/store + 标量循环”伪向量化。
- **不凭记忆猜 Intrinsic 语义**：所有 HVX 指令（尤其是 `vpacke/vpacko`、`vshuff/vdeal`、有符号/无符号饱和打包）均以 SDK 头文件为准，并在 `hexagon-sim --mv73` 跑通差分测试；保持 `-fno-vectorize -fno-slp-vectorize`，禁用 `-ffast-math`。
- **KV 窄化与归约向量化**：`uint16 → uint8` 窄化直接用 `Q6_Wuw_vunpack_Vuh` + 加偏置右移 8 + `Q6_Vh_vpack_VwVw_sat` + `Q6_Vub_vpack_VhVh_sat` 整行 128B 写出；整行求和优先使用 5 步 `Q6_V_vror_VR` 树归约替代栈缓冲 + 标量循环（须先证明不溢出 `uint32_t`）。

## 2. VTCM Gather LUT 设计铁律（SwiGLU / QK）
- **适用条件**：大表（如 `128 KiB` SwiGLU LUT、`64 KiB` QK LUT）无法驻留 L1D，且查表位于关键路径。
- **四条硬约束**：
  1. 表基址与每 worker scratch 严格 **128B 对齐**；
  2. `Q6_vgather_ARMWw` 长度参数为完整字节跨度 `entries * 2 - 1`，**必配 `Q6_Vh_vdeal_Vh` 解交织**；
  3. 每 worker 独占 128B VTCM scratch + guard band，互不重叠；
  4. 必须在 `hexagon-sim --mv73`（`add_translation_extended` 映射真实 VTCM 页）通过全索引 `hit_bitmap` 覆盖、乘法前原始码值比对与 Mutation 门禁。
- **已证伪方案**：`SWIGLU_LUT8`（8-bit 降精度表，收益与精度均不成立）、`SOFTMAX_VTCM_LUT`（8.77 KiB 小表进 VTCM 倒退 `+0.452 ms`）。

## 3. Standalone HVX 算子的两代演进
- **第一代（Strict `fp64` 精确快路径）**：通过动态误差上界 Guard（`hvx-dynamic-error-guard`）+ 稀疏掩码回退（`hvx-mask-fallback`）+ 精确平方根（`RMS_HVX_SUM`）实现 `288/288 EXACT`，将单 Block 压到 `52.01 ms`（MAX）。
  - 已证伪：`EXACT_ROOT_ONCE`、`RMS_FALLBACK_OPT`（`+0.338 ms`）、`AV_ROW64_OPT`（`-0.199 ms` 噪声内）。
- **第二代（硬件原生 HVX `qf32` 栈）**：在误差预算受控下，将 7 个无 HMX 掩盖的 standalone HVX 阶段（RMSNorm、SwiGLU、RoPE、Softmax、AV Requant、Input Encode、Parallel Add）升级为无 Guard 原生 `qf32`/整数路径，一次性再砍 **`-19.32 ms`**（直达 `34.92 ms` MAX）并降低调用栈 ~35%。

## 4. 反汇编效率审计（`audit_hotloop_asm.py`）
- 每次热循环优化前后，必须对**正式无-profile 构建**的 `disassembly.txt` 运行 `audit_hotloop_asm.py`：
  1. 核查 `v0..v31` 寄存器驻留与循环内 `hvx_spill`（注意：`RMSNorm` 双路交错实验因拉高寄存器活跃度仍留 3 次 spill，实测仅 `-0.026 ms` 而被 `REJECT`）；
  2. 核查 `inst/pkt`（VLIW 打包密度）、标量栈 spill 与热区意外 `call`；
  3. 审计脚本对空解析/缺失函数必须非零退出，嵌套硬件循环须按唯一 packet 地址去重统计。
