# 硬件平台与项目范围（QCS8550 / SM8550，R14 实测）

1. **实测目标平台**：QCS8550/kalama（`soc_id=603`，Android 13 `TKQ1.231222.001/328`），Hexagon v73，128-byte HVX 模式，SDK `6.6.0.0` / Tools `19.0.07`，NDK `r25c`，4 个 worker 线程。路线 `qnn_aligned_fixed_a16_v1`：单个 decoder block T512，`hidden=896`，`14 Q / 2 KV` heads（`head_dim=64`），`FFN=4864`，W8A16。以上仅限本项目实测范围，严禁外推至其他 SoC 或完整模型 token 吞吐。
2. **R14 真机遥测观测值（`HAP_compute_res_query_VTCM` 与 `HAP_power_get`）**：
   - `vtcm_total_bytes = 8,388,608 B`（`8.000 MiB`）。
   - QuRT 在超过 `2 MiB` 后按 `4 MiB` 页粒度分配 VTCM：`r14-max-base`（`2,810,368 B`）与 `r14-max-qk-vtcm`（`2,876,416 B`）剩余可用 **`4,194,304 B`（`4.000 MiB`）**（`vtcm_avail_bytes`）；而 `r14-max-qkvo-vtcm`（`4,645,376 B > 4 MiB`）剩余可用 **`0 B`**。
   - 在 `HAP_DCVS_VCORNER_MAX`（`dcvs_enabled = 0`）下，`q6_hz = 1,478,400,000 Hz`（`1.4784 GHz`）；`HAP_power_get_hmx_core_clk_Freq` 返回 `hmx_rc = -3`（当前固件不支持该查询——须显式如实报告，严禁伪造 HMX 频率）。
   - `qurt_thread_attr_get` 报告 FastRPC 入口线程 `attr_stack_size = 16,384 B`（静态门禁仍严格保持 `8,192 B` 入口 / `4,096 B` worker；全栈验收仍需为外部 SDK/libc 符号建立显式预算）。
   - 单 HMX 硬件上下文（在 `load()` 时获取 `hmx_param=1`）：并发已加载会话准入上限为 `1`（无论同 PD 还是多 PD）；第 2 个会话返回 `DECODER_BLOCK_RESOURCE (3)`。
3. **实测热传感器清单**：4 个 NSP 温区（`nspss-0/1/2/3`）、`ddr`、`skin-msm-therm`、`socd`。运行时必须校验传感器发现结果，若 `nspss-* == 0` 须立即失败退出（fail fast）。
4. 通用架构约束见 `kernel-playbook.md`，R12–R14 精确复现命令见 `kernel-recipes/reproducible-t512-stack.md`。
