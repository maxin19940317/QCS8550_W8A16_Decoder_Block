# 06 · 实证测量、持续热稳态与发布治理门禁

> **核心思维**：没有严格测量边界与溯源链的性能数字一文不值；**诚实标注 `NOT RUN / UNVERIFIED / BLOCKED` 永远比凑出一个虚假 `PASS` 更重要。**

---

## 1. 三维状态严格分离
- **证据类型**：`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`
- **验收状态**：`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`
- **实验决定**：`RETAIN / REJECT / DEFER`
- **铁律**：工程候选性能 `RETAIN` ≠ 生产发布 `PASS`；CLI 用法错误（如 `exit=2`）绝不是门禁 Verdict；Host/模拟器通过不自动升级为真机验收通过。

## 2. 单一冻结快照与同条件 `2×ABBA`
- **先冻结后构建**：构建与并发验收前用 `verify_frozen_snapshot.py freeze` 冻结源码，所有变体 `build-identity.txt` 必须校验 `0 mismatch`；严禁跨不同源码快照归因单因子收益。
- **`2×ABBA` 统计纪律**：
  - 诊断构建（`--profile`）仅用于分段热点定位，绝不作为正式壁钟性能结论；
  - 19.2 MHz counter 换算 `ms = ticks / 19200`；不相加独立分位数（各阶段 `p50` 之和 ≠ 整次 `p50`），不重复相加嵌套字段，**绝不将两项独立单因子收益直接相加**；
  - 每次变更须同时评估 `T512` Prefill、`T1 Next` 与 `short/long` 连续 Decode，且验证 `dynamic_a16_v1` `114/114` 函数反汇编 `0 diff`。

## 3. 统一 `CLOCK_MONOTONIC` `1.000 Hz` 持续热稳态
- 持续压测必须使用与负载同源的 `CLOCK_MONOTONIC` + `TIMER_ABSTIME` 采样（`ondevice_thermal_monotonic.c` + `analyze_sustained_monotonic.py`）；
- 必须核验 `same_clock_overlap_pct >= 98%`、`effective_hz ~ 1.000 Hz`、`missed_deadlines == 0`、`read_errors == 0` 及前后时间窗口 P50 漂移；
- **供电诚实口径**：USB 连接 ADB 时的电池净流仅反映充放电净流，绝不解释为整机或 NPU 功耗。

## 4. 正式发布门禁与知识更新治理
- **栈预算**：保留 main `8192 B` / worker `4096 B` 预算不放宽；静态直接调用子计 `PASS` 不等同于外部 SDK/libc 符号运行期栈高水位已验证（无外部预算时诚实标 `UNVERIFIED`）。
- **外部产物**：所有外部模型、权重与归档仅在 SHA-256 匹配 `artifacts/manifest.sha256` 时接受。
- **知识更新**：每轮先出 Knowledge Delta 提案，经维护者批准后再合入 `.agents/`，同步更新 `.agents/manifest.sha256` 并跑通 `.agents/tests` + `tests/common/unit/test_profile_tsv.py` + `check_repository.py`。
