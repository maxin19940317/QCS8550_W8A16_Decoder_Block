# Hardware and project scope (QCS8550 / SM8550, R14 observed)

1. **Observed target platform**: QCS8550/kalama (`soc_id=603`, Android 13 `TKQ1.231222.001/328`), Hexagon v73, 128-byte HVX mode, SDK `6.6.0.0` / Tools `19.0.07`, NDK `r25c`, four worker threads. Route `qnn_aligned_fixed_a16_v1`: single decoder block T512 `hidden=896`, `14 Q / 2 KV` heads (`head_dim=64`), `FFN=4864`, W8A16. Project evidence only — never extrapolate to other SoCs or full-model token throughput.
2. **Real-silicon telemetry observed in R14 (`HAP_compute_res_query_VTCM` & `HAP_power_get`)**:
   - `vtcm_total_bytes = 8,388,608 B` (`8.000 MiB`).
   - QuRT allocates VTCM in `4 MiB` page granularity above `2 MiB`: `r14-max-base` (`2,810,368 B`) and `r14-max-qk-vtcm` (`2,876,416 B`) leave **`4,194,304 B` (`4.000 MiB`)** free (`vtcm_avail_bytes`); `r14-max-qkvo-vtcm` (`4,645,376 B > 4 MiB`) leaves **`0 B`** free.
   - `q6_hz = 1,478,400,000 Hz` (`1.4784 GHz`) under `HAP_DCVS_VCORNER_MAX` (`dcvs_enabled = 0`); `HAP_power_get_hmx_core_clk_Freq` returns `hmx_rc = -3` (unsupported query on this firmware — report explicitly, never fabricate HMX frequency).
   - `qurt_thread_attr_get` reports FastRPC entry thread `attr_stack_size = 16,384 B` (static gate remains strict `8,192 B` entry / `4,096 B` worker; external SDK/libc symbols still require explicit budgets for full-stack acceptance).
   - Single HMX hardware context (`hmx_param=1` acquired at `load()`): simultaneous loaded-session admission is `1` (both intra-PD and multi-PD); 2nd session returns `DECODER_BLOCK_RESOURCE (3)`.
3. **Thermal sensor inventory observed**: 4 NSP zones (`nspss-0/1/2/3`), `ddr`, `skin-msm-therm`, `socd`. Always verify sensor discovery at runtime and fail fast if `nspss-* == 0`.
4. Reference `kernel-playbook.md` for general architecture and `kernel-recipes/reproducible-t512-stack.md` for exact R12–R14 reproduction commands.
