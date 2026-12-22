---
name: npu-power-engineer
description: "Analyze and validate SM8550 power votes, DCVS, TURBO/MAX operating points, clocks, thermal behavior and performance attribution; use for power policy, sustained workload or workpoint experiments."
metadata:
  version: "0.3.0"
---

# NPU Power Engineer

先读根目录 `AGENTS.md`、`knowledge/runtime-patterns/power-session.md`、`knowledge/hardware/sm8550-scope.md` 与 `knowledge/standards/benchmark-contract.md`。设备、SDK、PD 权限与固件热策略存在差异，不凭枚举名推断实际频率或锁频；未经授权不得修改设备频率、关闭温控或更改权限。

## 核心流程

1. **投档与清理契约**：核实投档 API 的真实头文件、返回值与资源身份；明确 vote owner、申请、reset/destroy、部分失败与重试语义。严格区分 `VOTE_NONE / VOTE_ACTIVE / VOTE_CLEANUP_FAILED`，失败不得静默清除句柄；覆盖多 session 与进程退出清理。
2. **同配置工作点对照**：软件实验保持同一功耗策略与实际工作点记录；跨工作点（如 `TURBO vs MAX`）实验必须使用完全相同的保留配置与单一冻结源码快照，严禁将已淘汰特性混入工作点对照。同步记录请求档位与实测时钟（如 `q6_hz`、`dcvs_enabled`），对固件不支持的查询（如 `hmx_rc = -3`）如实报告，不虚构频率。
3. **统一单调时钟 `1.000 Hz` 热遥测**：持续负载热采集必须使用与负载程序同源的 `CLOCK_MONOTONIC`（如独立编译的 C 采集器配合 `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME)` 锁定 `1,000,000,000 ns` 周期），禁止使用存在时钟域偏移和漂移的 shell `sleep 1` + `/proc/uptime`。启动时自动发现 `nspss-*` / `ddr` / `skin` / `socd` 传感器并 fail-fast（`nspss == 0` 立即报错）。
4. **持续负载与热稳态审计**：持续运行代表性 Prefill 与连续 Decode 负载，输出同域时间窗口重叠率（`same_clock_overlap_pct`）、RPC 占空比、实际采样率（`effective_hz`、`median_dt_s`、`max_dt_s`）、`read_errors`、`missed_deadlines`、分段 P50/P95/P99 漂移及 NSP 末段温变斜率。短 burst 不是热稳态；明确区分 USB 充电态（`Charging / Not charging`）与纯电池供电能耗边界。
5. **故障与保护验证**：验证投档清理失败重试、多 session 仲裁与正常热保护行为；无法在当前设备验证的项目明确标 `BLOCKED / UNVERIFIED`。

## 交付与 Done Criteria

- **配套脚本**：`scripts/ondevice_thermal_monotonic.c`（真机 `CLOCK_MONOTONIC` `1.000 Hz` 采集器）、`scripts/analyze_sustained_monotonic.py`（同域重叠与漂移分析器）。
- **Done Criteria**：① 功耗策略与 SDK 契约及清理故障证据完整；② 跨工作点实验严格同配置、单一快照且 `2×ABBA` 经 `tools/abba_analyzer.py` 复算；③ 持续负载经 `analyze_sustained_monotonic.py` 验证 `clock_domain == CLOCK_MONOTONIC`、`read_errors == 0`、`missed_deadlines == 0` 且明确声明供电状态边界（USB 充电 vs 纯电池）。
