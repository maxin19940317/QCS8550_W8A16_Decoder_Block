# QKVO session-resident VTCM (`PROJ_QKVO_VTCM`) 4 MiB page cliff — PERF/RESOURCE_REJECT

- **Category**: `PERF_REJECT / RESOURCE_CLIFF` (R14)
- **Observed (QCS8550 real silicon, single frozen snapshot, 288/288 EXACT)**:
  - MAX 2×ABBA: `62.339062 -> 61.739089 ms` (`-0.599973 ms / -0.962%`, `329/400`; `PROJECT` `-0.836 ms`).
  - TURBO 2×ABBA: `70.526615 -> 70.096719 ms` (`-0.429896 ms / -0.610%`, `221/400` near coin-flip).
  - **`HAP_compute_res_query_VTCM` hardware telemetry**:
    - `r14-max-base` (`vtcm_plan_bytes = 2,810,368 B`, `2.680 MiB`): `vtcm_total_bytes = 8,388,608 B`, **`vtcm_avail_bytes = 4,194,304 B` (`4.000 MiB` free)**.
    - `r14-max-qkvo-vtcm` (`vtcm_plan_bytes = 4,645,376 B`, `4.430 MiB > 4.000 MiB`): `vtcm_total_bytes = 8,388,608 B`, **`vtcm_avail_bytes = 0 B` (`0.000 MiB` free)**!
- **Lesson**: On QCS8550, QuRT allocates VTCM in `4 MiB` page granularity above `2 MiB`. Crossing `4.000 MiB` consumes the remaining `4.000 MiB` VTCM page for the entire loaded session lifetime, starving all other SoC CDSP workloads for `< 1%` gain — strictly dominated by `QK_VTCM_LUT` (`+64.5 KiB`, `-0.767 ms` MAX / `-1.184 ms` TURBO, `4.000 MiB` still free).
- **Evidence**: `evidence/reviews/R14.md`.
