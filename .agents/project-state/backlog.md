# R15 起始待办事项（R14 后快照）

首先核实当前仓库状态、冻结快照溯源以及 `knowledge/kernel-recipes/reproducible-t512-stack.md`。完整保留不可变 R12 基线（`62.107474 ms` MAX / `69.775677 ms` TURBO）及 R11/R10/R9 回退基线。R14 加固 Base（`62.313750 ms` MAX / `69.822865 ms` TURBO）与 R14 opt-in `QK_VTCM_LUT`（`61.481432 ms` MAX / `69.039088 ms` TURBO）目前仍属实验候选（`production: BLOCKED`）。`60 ms` P50 仅为探索性研发目标，绝不构成交付承诺。

1. **生产发布阻塞项（须维护者决策）**：
   - 为 SDK/libc 外部符号调用（`vsnprintf`、`floor` 等）建立经验证的栈预算，使 `stack_audit.py --require-external-budgets` 在不放宽 `8192/4096 B` 限制的前提下，从 `UNVERIFIED` 转为经审计 `PASS`。
   - 将经批准的 fixed 路线编译标志与正式路线构建契约对齐，使 `summarize.py` 的 `build` 与 `acceptance` 门禁干净通过。
2. **剩余 T512 热点探索（基于 R14 干净 Base / `QK_VTCM_LUT` profile）**：
   - `PROJECT`（`10.90 ms`）、`PREP`（`10.11 ms`：精确开方 `2.69 ms` + `2.02%` fallback `2.19 ms`）、`SOFTMAX_WORK`（`6.49 ms`）、`QK_WORK`（开启 `QK_VTCM_LUT` 后 `6.34 ms`）、`MIDDLE`（`6.04 ms`）、`BIAS_ROPE`（`5.91 ms`）、`SWIGLU`（`5.23 ms`）、`AV_WORK`（`3.83 ms`）、`COMMIT`（`2.73 ms`）。
   - 若无新的可证伪假设，严禁重复已拒绝变体（`DMA_ASYNC`、`PROJ_QKVO_VTCM`、`SOFTMAX_VTCM_LUT`、`RMS_FALLBACK_OPT`、`AV_EPILOGUE_OPT`、`AV_ROW64_OPT`、`EXACT_ROOT_ONCE`、`LUT8`、`GROUP8`、`CHUNK512`、`COPY8`、`full-l2fetch`、单线程 `PROJ_TILE_FUSE`）。
3. **纯电池长时功耗与热稳审计**：
   - 若需要单次推理能耗签核，将统一 `CLOCK_MONOTONIC` `1.000 Hz` 遥测扩展至 10–30 分钟纯电池供电（非充电态）持续运行。
