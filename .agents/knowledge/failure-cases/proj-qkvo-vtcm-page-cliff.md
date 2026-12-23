# QKVO Session 驻留 VTCM 4 MiB 页悬崖（`PROJ_QKVO_VTCM`）

## 状态与结论

- **分类与决定**：`PERF_REJECT / RESOURCE_CLIFF`（R14）
- **工程处置**：维持 `REJECT`；严禁仅按线性字节预算将 session 常驻 VTCM 推过 `4.000 MiB` 页边界。

## 现象与根因

QCS8550 真机、单一冻结快照、288/288 `EXACT` 实测结果：

- **MAX `2×ABBA`**：`62.339062 -> 61.739089 ms`（`-0.599973 ms / -0.962%`，`329/400`；`PROJECT` `-0.836 ms`）。
- **TURBO `2×ABBA`**：`70.526615 -> 70.096719 ms`（`-0.429896 ms / -0.610%`，`221/400`，接近随机波动）。
- **`HAP_compute_res_query_VTCM` 硬件遥测**：
  - `r14-max-base`（`vtcm_plan_bytes = 2,810,368 B`，`2.680 MiB`）：`vtcm_total_bytes = 8,388,608 B`，`vtcm_avail_bytes = 4,194,304 B`（`4.000 MiB` 可用）。
  - `r14-max-qkvo-vtcm`（`vtcm_plan_bytes = 4,645,376 B`，`4.430 MiB > 4.000 MiB`）：`vtcm_total_bytes = 8,388,608 B`，`vtcm_avail_bytes = 0 B`（`0.000 MiB` 可用）。
- **根因结论**：QCS8550 上 QuRT 在超过 `2 MiB` 后按 `4 MiB` 页粒度分配 VTCM。需求一旦越过 `4.000 MiB`，将在整个已加载 session 生命周期内耗尽剩余 `4.000 MiB` VTCM 页，仅换取 `< 1%` 收益却饿死 SoC 其他 CDSP 负载；该方案严格劣于 `QK_VTCM_LUT`（仅增 `+64.5 KiB`，MAX `-0.767 ms` / TURBO `-1.184 ms`，且保留 `4.000 MiB` 可用 VTCM）。

## 复现条件与重开前提

- 仅当整体 VTCM 规划可严格控制在 `4.000 MiB` 页边界以内，或存在独立硬件遥测证实不触发整页耗尽且收益显著时，方可重新设计评估。

## 证据来源

- `docs/fixed/review/（仓库归档）`

## 防复发门禁

- VTCM 规划必须结合真机 `HAP_compute_res_query_VTCM` 页分配边界与剩余可用容量遥测，禁止仅做线性字节加减估算。
