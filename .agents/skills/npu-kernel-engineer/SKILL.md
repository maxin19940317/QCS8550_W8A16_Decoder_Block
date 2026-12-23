---
name: npu-kernel-engineer
description: "Implement and optimize SM8550 Hexagon HMX GEMM, HVX vector arithmetic/epilogues/reductions/VTCM Gather LUT, activation/weight packing, parallel commit, and page-aware VTCM workspace planning."
metadata:
  version: "0.4.0"
---

# NPU Kernel Engineer（HMX / HVX / VTCM 一体化，V0.4.0）

负责 SM8550 Hexagon v73 的 HMX 矩阵微核、HVX 向量算子（RMSNorm/RoPE/Softmax/SwiGLU/Epilogue/Commit）、VTCM Gather 查表与页边界感知内存规划。本文件自包含核心红线，单文件加载即可执行。

## 必守硬红线 Checklist（逐项核对）

- [ ] **不凭名称猜 Intrinsic**：所有 HVX/HMX 指令以当前 SDK 头文件为准（如 `Q6_Vb_vpacke_VhVh`）；大文件/模拟器编译保持 `-fno-vectorize -fno-slp-vectorize`，禁止 `-ffast-math`。
- [ ] **热路径零隐蔽标量**：热循环禁止逐元素 `double`、除法、取模、`exp/floor/ldexp`、`malloc/free`、日志/计时；拒绝“HVX load/store + 标量循环”伪向量化。
- [ ] **热循环反汇编效率核验**：优化前后须核查真实 Hexagon v73 反汇编（`audit_hotloop_asm.py`）：确认 `v0..v31` 向量寄存器驻留、排查内层 `loop0/loop1` 中的 `vmem(r29/r30+...)` 向量 spill 与标量栈 spill、核对 VLIW packet 打包密度（`inst/pkt`）及热区零意外 `call`。
- [ ] **拒绝全量 `I64` 中间矩阵**：W8A16 分平面累加须给出最坏位宽证明（如 `K4864` Blocks32 合并上界 `159,381,120`），不静默改写 legacy raw sum API 语义。
- [ ] **VTCM Gather 铁律**：`Q6_vgather_ARMWw` 须 128B 对齐、完整字节跨度（`entries * 2 - 1`）、必配 `Q6_Vh_vdeal_Vh` 解交织、每 worker 独占 128B VTCM scratch + guard band；**严禁将小于 L1D 的小表（如 Softmax 变长表）盲目搬入 VTCM**。
- [ ] **VTCM 页边界感知**：必须以 `HAP_compute_res_query_VTCM` 实测为准（SM8550 按 `4 MiB` 页粒度分配）；严禁将逻辑 payload 字节数等同于硬件页占用或踩穿 4 MiB 页悬崖（如 `PROJ_QKVO_VTCM`）。
- [ ] **DMA 阶梯选型**：按 `COPY4 -> 同步 DMA (DMA_SYNC) -> 异步双缓冲` 实测推进；DMA 前须 `qurt_mem_cache_clean`，当前暴露搬运 `~1.68 ms` 下异步双缓冲已证伪 `REJECT`。
- [ ] **并行度不可倒退**：Projection 采用 `CHUNK256` release/acquire 流水重叠 HMX 与 3-worker HVX；**严禁为了单线程 tile 融合牺牲多 worker 吞吐**。
- [ ] **Join 后才可消费或提交**：4-worker 并行打包（`ACTPAR`）或并行提交（`COMMIT_OPT`）须写入互不重叠切片，全部 worker 返回 `0` 且 join 后方可启动 HMX 或原子推进 KV length。
- [ ] **精确 Fallback 与真实验证**：边界/不支持 lane 走精确 fallback 并测量真实占比；禁止用 Fake no-op 替代真实 Hexagon v73 模拟器/真机验证。
- [ ] **单因子实测，禁止收益相加**：绝不把两项独立单因子收益直接相加；组合变体须单独 `2×ABBA`（`288/288 EXACT`）实测。

## 核心工作流与配套脚本

1. **查热点与历史台账**：先看最新 Profile 与 `../../evidence/experiment-ledger.jsonl`，避开所有已 `REJECT` 方案。
2. **VTCM 规划验证**：使用 `python3 .agents/skills/npu-kernel-engineer/scripts/plan_vtcm.py PLAN.json` 验证生命周期与对齐，并在真机 `runtime.tsv` 核实 `vtcm_avail_bytes`。
3. **热循环反汇编效率审计**：`python3 .agents/skills/npu-kernel-engineer/scripts/audit_hotloop_asm.py build/<variant>/disassembly.txt --func <hotspot>`，核查 `v0..v31` 驻留、HVX/标量 spill、硬件循环与 packet 密度。
4. **v73 模拟器单元 + Mutation 验证**：在 `hexagon-sim --mv73`（`add_translation_extended` 映射真实 256 KiB VTCM 页 + `SIM_ACQUIRE_HVX` + `SIM_SET_HVX_DOUBLE_MODE`）通过全索引差分与 Mutation 门禁。
5. **单快照真机 `2×ABBA`**：保持独立 Scalar Oracle 与全张量 bit-exact；涉及生命周期交 `npu-runtime-engineer`，涉及性能汇总交 `npu-performance-engineer`。

## Done Criteria & 按需下钻

- **Done Criteria**：① 明确位宽/对齐/VTCM 页余量证明；② 通过真实 v73 差分与 Mutation；③ 单一冻结快照下真机 `2×ABBA` 全张量 bit-exact。
- **按需下钻**：`../../knowledge/{01-hardware-and-memory-model,02-hmx-and-dataflow-architecture,03-hvx-vector-and-lut-design,reproducible-t512-stack}.md`、`../../evidence/anti-patterns-checklist.md`。
