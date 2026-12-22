---
name: vtcm-memory-planner
description: "Plan and validate Hexagon VTCM workspace lifetimes, alignment, buffer reuse, DMA staging and residency; use for scratch allocation, memory footprint and asynchronous resource ownership."
metadata:
  version: "0.3.0"
---

# VTCM Memory Planner

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,kernel-playbook,acceptance}.md`，以及 `knowledge/hardware/sm8550-scope.md`、`knowledge/runtime-patterns/weight-dma-pipeline.md`。不要递归调用总入口。

## 输入与硬约束

- 明确目标申请容量、alignment、每个 tensor/packed tile/LUT/per-worker scratch 的 size、layout、producer/consumer、异步完成事件、固定 offset 与失败清理契约。
- 严禁硬编码可用 VTCM 容量或假设线性剩余字节等价于真实分配粒度；必须结合目标实测 `HAP_compute_res_query_VTCM`（`vtcm_total_bytes` / `vtcm_avail_bytes`）评估硬件页步进边界（如 SM8550 跨越 `4 MiB` 页边界会导致剩余可用 VTCM 骤降至 `0 B`）。

## 核心流程

1. **资源与生命周期建模**：建立完整 buffer 表（含配置、accumulator、DMA slot、LUT、每 worker 128B scratch、padding 与 guard band），明确字节数、对齐、访问者、最后完成事件与是否常驻。
2. **异步区间保守扩展**：离散生命周期采用闭区间 `[start, end]`、地址采用半开区间 `[offset, offset+size)`。异步 DMA/HMX/多 worker 访问必须将生命周期延伸至**最后硬件完成与所有 consumer join 之后**；C 原子操作不能替代设备 fence。
3. **确定性规划与下界校验**：先计算 peak live bytes 理论下界，再运行 `scripts/plan_vtcm.py INPUT.json --output PLAN.json` 进行启发式放置，并用 `--check` 独立核验所有重叠生命周期的地址无冲突；不将启发式不可行等同于无解证明。
4. **驻留与双缓冲权衡**：常驻 Activation/Weight 须以 immutable generation 与作用域证明内容不变（异常与 unlock 必须失效）。双 slot 遵循 `FREE -> FILLING -> READY -> IN_USE -> FREE`，统筹额外 payload、对齐、DMA metadata 与跨页代价；若跨越硬件页边界导致全芯片 VTCM 饥饿且端到端收益不足，应拒绝常驻方案。
5. **安全边界与实机验收**：补齐 DMA source/destination 所有权、cache clean/invalidate、barrier、失败 drain 与未静默保留契约；通过 guard-band sentinel（`0xA5`）、资源不足拒绝（`DECODER_BLOCK_RESOURCE`）及实机 `HAP_compute_res_query_VTCM` 遥测验证。

## 交付与 Done Criteria

- **配套脚本**：`scripts/plan_vtcm.py`（`--check` 冲突校验）、`../../examples/vtcm.json`。
- **Done Criteria**：① 输出生命周期表、理论下界、规划峰值与 `--check` 无冲突报告；② 结合真机 `HAP_compute_res_query_VTCM` 明确 `vtcm_plan_bytes` 与 `vtcm_avail_bytes` 页边界影响；③ 异步 DMA/HMX/worker 区间覆盖至最后硬件完成与排空后。
