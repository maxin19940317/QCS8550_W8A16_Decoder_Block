# Fixed T512 AV 同步完成与读回探针

## 问题与状态

路线为 `qnn_aligned_fixed_a16_v1`，目标为空 KV T512 prefill。目标是用当前 AV prefix、
block-LUT、panel 与输入优化组合重采 AV 分段，并测真实 HMX issue / accumulator readback
API 边界，以决定后续先优化 AV 重定标还是数据搬运。

状态：**诊断通过**。分段数据支持优先处理 AV 重定标；没有实现或晋级新的生产优化候选。
profile 是归因数据，G3 是局部诊断；两者都不构成无 profile 整块 A/B。

## 当前组合 profile

- 设备：QCS8550 / kalama，transport 1，fingerprint
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。设备未锁频。
- Build route 为 `qnn_aligned_fixed_a16_v1`，开启 AV prefix、AV block-LUT、AV panel、
  projection precompute/integer/cached、QK integer/block-LUT、score LUT、SwiGLU integer、
  RoPE map/integer、parallel rows、input HVX/parallel、FFN group 4；未启用 Rope inplace。
  G3 build identity 记录 `source_dirty=dirty`；profile build identity 与 G3 build identity
  均保留 route/flags/源码 SHA-256。
- 原始 profile 以 19.2 MHz QTimer ticks 计量，转换为毫秒使用 `ticks / 19,200`。
  丢弃 rep0，按 rep1–5 取 P50 和五样本范围。单位为 ms：

| 区间 | P50 | 范围 |
| --- | ---: | ---: |
| profile-call 完整 T512 wall | 2022.478 | 2010.241–2056.582 |
| AV_WORK 外层 | 149.920 | 149.462–149.964 |
| AV_PACK_WORK | 11.276 | 10.985–11.336 |
| AV_HMX_WORK | 0.254 | 0.252–0.256 |
| AV_READBACK_WORK | 0.426 | 0.422–0.428 |
| AV_HMX + AV_READBACK（每样本先相加再取 P50） | 0.680 | 0.673–0.684 |
| AV_REQUANT_WORK | 136.478 | 136.389–136.533 |
| AV 子段和（每样本先求和再取 P50） | 148.434 | 148.049–148.553 |

`AV_REQUANT_WORK` 约占 AV_WORK 的 91.0%，HMX API 与 readback API 合计约占 0.45%。
完整 profile wall 带插桩；2022.478 ms 不等于此前的无 profile 2.010 秒候选结果，二者
不可拼接或当作同一 build 的 paired wall。

## 真实 HMX G3 API 探针

使用已登记 deterministic fixture，执行完整 8 个 64-row tile；每臂预热一次、测量五次。
两臂分别是一个 DSP caller 与四个 Softmax worker，不是 control/candidate 性能比较。两臂
每次均检查 QK、score、P16 各 1,838,592 码和 AV 458,752 码，所有 mismatch 均为 0，
输出 digest 一致。AV block-LUT 统计为 14,336 个 batch rows、0 个 scalar rows、
405,160 个 LUT hits 和 53,592 个精确 fallback misses。

G3 请求 turbo，且走非 panel 的 `fixed_prefill_hmx_av` 分支；因此以下耗时只能用于观测该
probe 中的 API 边界，不与上方 AV panel profile 或完整调用比较。单位为 ms：

| Worker 配置 | AV pack | HMX API | readback API | HMX + readback | AV 重定标 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A，1 caller | 23.293 | 0.104 | 0.166 | 0.269 | 47.966 |
| B，4 workers | 24.117 | 0.114 | 0.195 | 0.311 | 50.502 |

所有计时均对 rep0 warm-up 后五个样本取 P50。Probe 在 `hexkl_micro_hmx_acc_read_int32`
返回后消费并逐码核对 AV 输出；这证明本次 workload 的结果在调用链返回后可用，但 API wall
不是 HMX hardware active-time，也不能单独证明芯片内部异步等待的精确位置。

## 判读、上限与下一步

同一当前组合的 profile 显示 HMX 与 accumulator-readback API 时间低于 1 ms，AV 重定标仍约
136.5 ms；因此下一轮优先优化 AV 重定标，不先压 issue/readback 搬运。若仅以本次 profile
wall 计算并假设 AV_REQUANT 可完全消除，乐观节省上限约为 136.5 ms（6.75%）；这是带插桩
wall 上的 Amdahl 估算，不是实际收益或无 profile 预测。现无可比的持续 HMX 吞吐、HMX
active-time/有效频率或同步 DDR 带宽，硬件利用率与 roofline 下界均未知。

G3 中 53,592/458,752 个输出走精确 fallback，是下一候选的可测线索。可单独评估将 AV LUT
域从当前 `[-16,384, 16,383]` 扩大到 `[-32,768, 32,767]`，同时保留域外精确 fallback；
须核算额外 64 KiB LUT，
先过全尺寸逐码和 miss-count 检查，再做同输入无 profile 整块 A/B。该候选尚未实施。

## 验证与归档

- `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.fake_adb.test_t512_g3_run_device`：12 项通过。
- `bash -n tests/fixed/probes/t512_g3/run_device.sh` 与 `git diff --check`：通过。
- 真机 G3 probe 命令：
  `FIXED_G3_ALLOW_DIRTY=1 FIXED_G3_AV_BLOCK_LUT=1 FIXED_G3_AV_SYNC_PROFILE=1 ADB=adb bash tests/fixed/probes/t512_g3/run_device.sh build/fixed-t512-av-lut-g3-fixture-20261217 build/t512-av-sync-g3-profile-r2-20261217 1`
- G3 内部 replay 通过；独立原始 G3 归档 SHA-256 为
  `ba3f59aaeee41044c81c2ff94e47b3bb164c6377472062fc9ac4870c480e62f2`。
- 当前 profile TSV、steps、build/device/input identity 与 G3 evidence 合并包 SHA-256 为
  `0002f83b413529e5ee27defaab36618434de98b1c8fbb714961e85caebd348e1`，已登记于
  [manifest.sha256](../../../artifacts/manifest.sha256)。
- 完整 profile-call wall 与未插桩整块 A/B、QNN Q3 数值门、HMX/HVX PMU、频率及 DDR 计数
  尚未在本轮重测。
