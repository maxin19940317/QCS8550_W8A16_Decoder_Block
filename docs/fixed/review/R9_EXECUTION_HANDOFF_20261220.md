# SM8550 W8A16 Decoder Block R9 执行交接报告（2026-12-20）

- **依据文档**：`AGENTS.md`、`.agents/AGENTS.md`、`docs/fixed/review/SM8550_W8A16_CODE_REVIEW_R9.md`
- **基线提交（HEAD）**：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`（分支 `qnn-fixed-hmx`，dirty 候选工作区，未创建新提交、未推送、未修改默认发布路径）
- **目标设备**：QCS8550 / SM8550（`kalama`，`soc_id=603`，`qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，Hexagon v73，SDK `6.6.0.0`，Tools `19.0.07`）
- **目标边界声明**：本报告覆盖单层量化 decoder block（`qnn_aligned_fixed_a16_v1` 路线），不代表完整模型端到端 TTFT 或 token 吞吐；`80 ms` P50 为近期探索目标，`70 ms` 为后续研发预算，均不构成正式性能承诺。所有优化保持显式 opt-in 宏开关，**未修改默认生产路径、未放宽数值阈值/正式构建门禁/`8192 B / 4096 B` 栈预算**。

---

## 1. 冻结基线与淘汰登记（不可变）

| 冻结项 | 路线 / 工作点 / 配置 | T512 P50 (ms) | 状态 | 备注 |
|---|---|---|---|---|
| 历史基线 A | `TURBO / base` | `91.858` | FROZEN | 历史对比参考 |
| 历史基线 B | `TURBO / mask` | `91.217292` | FROZEN | R8 冻结基线 |
| 历史基线 C | `MAX / base` | `81.683229`（同期 `81.4489585`） | FROZEN | R8 冻结基线 |
| **当前 R9 工程基线 D** | **`MAX / mask`（保留 `RMS_HVX_SUM`）** | **`80.870521`** | **FROZEN** | **本轮唯一基线锚点** |
| 淘汰项 `R9-P3-01` | `RMS_EXACT_ROOT_ONCE` | `81.076`（vs `80.871`） | **CLOSED / REJECT** | `RMS_HVX_SUM` 保留，`EXACT_ROOT_ONCE` 维持 REJECT |

已证伪方案禁复测清单（本轮严格遵守，无新可测假设未重复实施）：`EXACT_ROOT_ONCE`、`FFN_GROUP=8`、`CHUNK512`、`COPY8`、单线程 `PROJ_TILE_FUSE`、`LUT8`。

---

## 2. R9 Backlog 总览矩阵

| ID | 级别 | 执行状态 | 证据等级 | 核心结论摘要 |
|---|---|---|---|---|
| `R9-P1-01` | P1 | **BLOCKED** | STATIC / RAW | 仓库 `artifacts/qnn-evidence/` 无 17 节点 HTP tensor dump，且未获正式发布提交授权；`B-dma-sync` 形式 `short/long` 6/6 数值门禁 + 6-rep 字节一致 `PASS`，正式 `build` 门禁维持 `FAIL`（未放宽） |
| `R9-P1-02` | P1 | **BLOCKED** | STATIC | `B-dma-sync` 静态小计维持 `5960/8192 B`（主）与 `3240/4096 B`（worker），`--strict` 仍因未知外部符号（`vsnprintf`/`floor`）退出 `2`；运行时高水位仍 `UNVERIFIED` |
| `R9-P1-03` | P1 | **PARTIAL（开发态可恢复状态机 + 真机压测 PASS；生产接入待宿主集成）** | RAW | `src/fixed/host/fixed_call.h` 新增类型化返回与自动中毒状态机（覆盖 `transport!=0` 与畸形信封），真机 `lifecycle-stress`（实测 DSP 业务拒单非中毒、20 次快速周期、重复 release 幂等、双 handle 并发仲裁）全 `PASS` |
| `R9-P1-04` | P1 | **BLOCKED（真机 98–99.7% 连续持续热稳态 PASS；独立 CDSP 功耗与产品热指标待补）** | RAW | 完成 `MAX` 与 `TURBO` 真机连续零间隙持续负载（各 90s Prefill+Next + 60s 512-token Decode + `sysMonApp` 实际 Q6/BIMC/AXI），`MAX` 稳态 T512 `69.233 ms` / T1 `5.840 ms`，`TURBO` 稳态 T512 `77.265 ms` / T1 `6.307 ms`，热降频 `0.0 MHz`；USB 供电下 `battery/power_now` 静态无独立 CDSP 功耗 |
| `R9-P2-01` | P2 | **PASS** | RAW | `MAX/Base` vs `MAX/MASK` 独立连续 Decode 对照：`short`（`n=5120/arm`）`+0.0073 ms (+0.12%)`，`long`（`n=1280/arm`）`-0.0210 ms (-0.12%)`，零 Decode 退化；`432/432` 输出 EXACT |
| `R9-P2-02` | P2 | **PASS** | RAW / REPLAY | 已修正 `r8-execution-20261220.md` 与 `R9_HANDOFF_20261220.md`：原 5-burst 重定级为 `short-burst PASS`，NSP 峰值温升修正为 `+1.2 °C`（`34.4 → 35.6 °C`），并补齐真机连续零间隙持续负载实验 |
| `R9-P2-03` | P2 | **PASS（宿主并发模型证明扩展）** | RAW | `test_fixed_tsan.sh` 增补 `lifecycle-max` corner 并全量实跑 `PASS`；Hexagon V73 仿真器 `test_fixed_qk_pipeline.sh` 与 `test_fixed_service.sh` 均 `PASS`；TSan 覆盖边界仍显式限定为宿主 pthread + 桩，非 QuRT 真机内核 |
| `R9-P2-04` | P2 | **PASS（`B-dma-sync` RETAIN 候选；`C-dma-async` REJECT；`E-dma-sync-actpar` DEFER 探索）** | RAW | 实证 QCS8550 unsigned PD 支持 Hexagon V73 DM0 User DMA（描述符须在 32B 对齐 DDR，禁止放 VTCM）；`B-dma-sync` T512 `80.944 → 71.481 ms`（`-9.463 ms / -11.69%`，`400/400`），Decode 零退化，额外 VTCM/栈 `0 B`，`288/288`+`144/144` EXACT |
| `R9-P2-05` | P2 | **PASS** | RAW | 建立完整三指标（**Prefill / Decode / Full Workload**）+ 全链路 SHA-256 清单（ELF/Host/Identity/输入/权重/常量）数据集 |
| `R9-P2-06` | P2 | **DEFER** | STATIC / RAW | 在 `B-dma-sync` 下 `SwiGLU (11.83 ms)` 与 `RMS (10.07 ms)` 升为下一阶段最大剩余项；本轮探索性验证 `E-dma-sync-actpar`（`68.841 ms`），其余次级内核延后 |
| `R9-P3-01` | P3 | **CLOSED / REJECT** | REPLAY / RAW | `RMS_EXACT_ROOT_ONCE` 已正式登记为 `CLOSED / REJECT`，`RMS_HVX_SUM` 保持保留 |

---

## 3. R9 Agent Handoff 明细卡片（严格按 R9 §10 模板）

### 3.1 `R9-P2-01` & `R9-P2-05`：`MAX/Base` vs `MAX/MASK` 独立 T1 / 连续 Decode 与三指标工作负载基线

```text
Finding: R9-P2-01 / R9-P2-05 — MAX/Base vs MAX/MASK 独立 T1、连续 Decode 及三指标（Prefill / Decode / Full Workload）基线
Status: PASS
Source/commit/diff:
  - 使用冻结 R8/R9 编译产物（零源码改动）：HEAD=7c218fbcf0faf7e0ebf7f3e962a404355407c3ee
  - 测试驱动：build/r9-phase1-decode-20261220/run_decode_compare.py
Variant flags & artifact SHA:
  - Arm A (MAX/Base): build/r8-max-mask-20261220/max-base
    skel_sha256=8af3c27dd00cde96bd3ccbf399b485bf1acc2d1ac208c821fe30f16709ff369b
    host_sha256=a87af5c76e98774809d0ab4afe39c04a17f9d960be1e23f3643792398a2c98d5
    build_identity_sha256=6d0621f66d73209622cc4635a14e1f107e3658027296ce40911d73e90d2f38f0
  - Arm B (MAX/MASK): build/r8-max-mask-20261220/max-mask
    skel_sha256=119622ae29a608e8d51cc3c1bd4807eae70437d0f471ff33a458ed67de9752ff
    host_sha256=84bb76f9c2af924280a4b120c28f638a7c35360c84631837affd9462a1c5b8fc
    build_identity_sha256=bb19f3db22e80473fe919b4c10304944b45228482f8f362a3ebc2d2add68d1e3
Input/weights/constant SHA:
  - 完整记录于 build/r9-phase1-decode-20261220/run-manifest.json（均与 artifacts/manifest.sha256 核对一致）：
    fixed_weights.bin=3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af
    fixed_t512.bin=b62aad82ac2179294170ccc34857b23219208c9a308cfb036328ab95c79f3d24
    fixed_c512.bin=a1cf1082d56deae26fa6e4229b21b253bf297203e39646cf987e76ec2b629f03
    fixed_c4096.bin=e7e363e6fefc604c342cd20297e9ad0c78743cf8d05b30ab9565932d07de0fff
    hidden_short.f32=500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c
    hidden_long.f32=cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688
    hidden_next.f32=59127fb893bf66db7e2de997426c8a692a3645a00c8904b5056e72fc985c5d41
    prefill.hidden_out.u16=662aed21368d3a99e46bc052cbfa63f389a9f1c8e9cfe9abc2885444f78ca74b
    next.hidden_out.u16=dc2b7069fda66f5777a71e2ed0555d97615a6f21a179b24d9fae119675aa25b7
Numerical contract / oracle:
  - 独立 CPU Scalar Oracle 全字节精确比对（p50=median，p95/p99=nearest-rank ceil(q*n)）。
  - 实测：short 72/72 EXACT (A==B)、long 72/72 EXACT (A==B)、prefill 288/288 EXACT (vs CPU Oracle)，合计 432/432 100% EXACT。
Unit + mutation + target test raw paths:
  - build/r9-phase1-decode-20261220/decode-workload-summary.json
  - build/r9-phase1-decode-20261220/run-manifest.json
  - build/r9-phase1-decode-20261220/{short,long,prefill-s1,prefill-s2}-{a1,b1,b2,a2}/steps.tsv
Concurrency / lifetime / failure injection: N/A（冻结基线只读对比）
Stack subtotal + external/runtime: 沿用冻结 R8 产物（5960/8192 B 主，3240/4096 B worker，runtime UNVERIFIED）
ABBA raw arms / p50 / p95 / max / paired / T1:
  [指标 1: Prefill (T512, L=0, 2x ABBA, n=20/arm)]
  - A (MAX/Base): p50=81.8366 ms, p95=82.6028 ms, max=83.0756 ms (arms: 81.883, 82.482, 81.663, 81.843)
  - B (MAX/MASK): p50=80.8767 ms, p95=82.3035 ms, max=82.3285 ms (arms: 79.948, 80.389, 81.151, 81.321)
  - Delta: -0.9599 ms (-1.17%), b_lt_a=290/400
  [指标 2: Decode (零 T512 干扰，独立 ABBA)]
  - short 连续 Decode (L=0..511, n=5120 T1/arm):
    A p50=6.1185 ms (p95=6.9754, p99=8.4108, max=12.0182)
    B p50=6.1258 ms (p95=6.9440, p99=8.0184, max=21.3404)
    Delta=+0.0073 ms (+0.12%) — 零退化（L=0:+0.056, L=1:-0.057, L=63:+0.003, L=64:+0.021, L=255:+0.015, L=511:-0.060 ms）
  - long 连续 Decode (L=3968..4095, n=1280 T1/arm):
    A p50=17.2691 ms (p95=19.9971, p99=20.3432, max=23.3238)
    B p50=17.2481 ms (p95=19.9341, p99=20.1751, max=23.1238)
    Delta=-0.0210 ms (-0.12%) — 零退化（L=4095:-0.156 ms）
  - Post-prefill T1 (L=512, n=20/arm): A 6.5179 → B 6.3498 ms (-0.1681 ms)
  [指标 3: Full Workload (按单次 rep 同次相加后取分位，禁止独立 p50 相加)]
  - 配对 T512+T1 (n=20/arm): A p50=88.3960 ms (p95=89.6690) → B p50=87.3499 ms (p95=88.8821), Delta=-1.0461 ms (-1.18%), b_lt_a=284/400
  - 连续 512-token short Decode (n=10/arm): A 3160.18 ms → B 3165.74 ms (+5.56 ms / +0.18%)
  - 连续 128-token long Decode (n=10/arm): A 2272.30 ms → B 2224.40 ms (-47.90 ms / -2.11%)
Workpoint / clocks / thermal / power: HAP_DCVS_VCORNER_MAX，设备热态/环境随 steps.tsv 归档；两 arm 完全交替执行
Decision RETAIN/REJECT/DEFER and justification:
  - RETAIN MAX/MASK (80.870521 ms 冻结基线)：实证 RMS_MASK_FALLBACK 仅编译于 fixed_prefill.c，对独立连续 short/long Decode 零代码影响、零性能退化，且 T512 与配对 T512+T1 均稳定受益约 -1.0 ms。
Unverified & next action:
  - 当前为单层 block、代表性固定输入序列；多序列多样性覆盖与整模型端到端 TTFT/TPS 需在接入完整模型后另行评测。
```

---

### 3.2 `R9-P2-02` & `R9-P1-04`：证据定级修正 + 真机连续零间隙持续负载（`MAX` vs `TURBO`）

```text
Finding: R9-P2-02 / R9-P1-04 — 修正原 5-burst 证据定级，并执行 MAX 与 TURBO 真机连续零间隙持续热/时钟/尾延迟验证
Status: R9-P2-02 PASS; R9-P1-04 BLOCKED（真机 98.2–99.7% 占空比热稳态与零降频 PASS；缺独立 CDSP 动态功耗仪表与产品热规范审批）
Source/commit/diff:
  - 文档修正：docs/fixed/evidence/r8-execution-20261220.md、docs/fixed/review/R9_HANDOFF_20261220.md
    * 原 5-burst（2.700 s / 51.973 s ≈ 5.2% 占空比，60 次含 warmup，~12s 间隔）重标注为 short-burst PASS
    * NSP 峰值温升修正为 +1.2 °C（34.4 → 35.6 °C；原 +1.1 °C 仅为 nspss-0 单传感器）
    * 保留 artifacts/source/r8-execution-20261220.tar.gz 不可变
  - 持续测试驱动：build/r9-phase1-sustained-20261220/{sustained_runner.c, run_sustained_and_lifecycle.py}
Variant flags & artifact SHA:
  - MAX (B-dma-sync):
    skel_sha256=38f6c15899a4e5ae304bd6735e89a775bb5e79916e45afdebcedffe496c18766
    host_sha256=770f3981f818547ca16a3040b8507a2e4c9416b66724a2198e049a160ba22fe0
    build_identity_sha256=5ca554c060278281d436007c709fde37a5138a07d7fb42fe852bcd943c807c27
  - TURBO (B-dma-sync-turbo，仅将 CORNER 改为 HAP_DCVS_VCORNER_TURBO):
    skel_sha256=2ab02cfbedd6b1d19e756fb4dcddb37a23dd203478bd6e5058a7da42c095859b
    host_sha256=44b7a18117bef662918c9f52d580f12e0284b11cf1f33a726e7b0504ff8a33a5
    build_identity_sha256=66da112ad70cd30e4c89dcdf47e0e77a8f30e642f867742a7c4de121122849e2
  - sustained_runner sha256=4326f5b247f20782df9e95bc67590da1a0301bf4734e4c7e77a54b38de0ffb60
Input/weights/constant SHA: 同 §3.1（fixed_weights.bin / fixed_t512.bin / fixed_c512.bin / hidden_short.f32 / hidden_next.f32 / prefill.hidden_out.u16 / next.hidden_out.u16）
Numerical contract / oracle:
  - Prefill+Next 持续测试：首轮与末轮全张量 memcmp 对比 CPU Oracle 参考（pf_exact_first=1, pf_exact_last=1, nx_exact_first=1, nx_exact_last=1）。
  - 512-token 连续 Decode 持续测试：首轮 512 步与末轮 512 步全字节一致（seq_first_last_exact=1）。
Unit + mutation + target test raw paths:
  - build/r9-phase1-sustained-20261220/sustained-and-lifecycle-summary.json
  - build/r9-phase1-sustained-20261220/sustained-prefill-max-dma-sync.tsv (sha256=10b8e45d1ec0c3127f00b893f4d2fa5ffb1c027cd518d2de436ce1a228ae0ffb)
  - build/r9-phase1-sustained-20261220/sustained-decode-max-dma-sync.tsv (sha256=4da518288ef42a91fd24a5c867f503ff6c9228ebabdb81e41d612e159cf7f95c)
  - build/r9-phase1-sustained-20261220/sustained-prefill-turbo-dma-sync.tsv (sha256=59bb8ffa9fb523b9fcd2d1e1a60a623441b4d9fe81af09b591d2bc2494620226)
  - build/r9-phase1-sustained-20261220/sustained-decode-turbo-dma-sync.tsv (sha256=a25c77261e94f4fdebe0586c9ecab44139f5454f93fa7a10254912214e53e2f0)
  - build/r9-phase1-sustained-20261220/sysmon-max-dma-sync.bin (sha256=b9df09340f7b6b47d6f590a751a33bc182bf8ef25d03ee1629bf880460d975b8)
  - build/r9-phase1-sustained-20261220/sysmon-turbo-dma-sync.bin (sha256=d9fed122c80158a23b0146b66549a9204e5c1bcdac7b7b85d8357c27530343d7)
  - build/r9-phase1-sustained-20261220/telemetry-{prefill,decode}-{max,turbo}-dma-sync.json
Concurrency / lifetime / failure injection: 全程通过 decoder_block_fixed_client 状态机执行，close_rc=0
Stack subtotal + external/runtime: MAX 与 TURBO 均为 5960/8192 B（主）、3240/4096 B（worker），runtime UNVERIFIED
ABBA raw arms / p50 / p95 / max / paired / T1 (持续负载稳态，排除 cycle 0 warmup):
  [MAX — B-dma-sync]
  - 90s 连续 Prefill+Next (1156 cycles, active 88.425s / 90.057s, duty=98.19%):
    * T512 (n=1155): p50=69.233 ms, p95=72.664 ms, p99=73.360 ms, max=75.941 ms; 前后半程漂移=-0.062 ms (69.271 → 69.209 ms)
    * T1@L=512 (n=1155): p50=6.637 ms, p95=7.324 ms, p99=8.276 ms, max=10.987 ms
    * 配对 T512+T1 (n=1155): p50=75.989 ms, p95=79.695 ms, max=82.951 ms
  - 60s 连续 512-token Decode (20 cycles, 10240 tokens, active 60.417s / 60.642s, duty=99.63%):
    * T1 (n=9728 steady): p50=5.840 ms, p95=7.067 ms, p99=8.340 ms, p999=10.425 ms, max=15.350 ms; 漂移=-0.004 ms
    * 整段 512-tok (n=19): p50=3023.35 ms, p95=3139.78 ms
  [TURBO — B-dma-sync-turbo]
  - 90s 连续 Prefill+Next (1039 cycles, active 88.455s / 90.032s, duty=98.25%):
    * T512 (n=1038): p50=77.265 ms, p95=81.571 ms, p99=82.862 ms, max=86.495 ms; 前后半程漂移=-0.457 ms (77.507 → 77.050 ms)
    * T1@L=512 (n=1038): p50=7.244 ms, p95=7.975 ms, p99=9.338 ms, max=23.816 ms
    * 配对 T512+T1 (n=1038): p50=84.491 ms, p95=89.124 ms, max=102.277 ms
  - 60s 连续 512-token Decode (19 cycles, 9728 tokens, active 62.127s / 62.340s, duty=99.66%):
    * T1 (n=9216 steady): p50=6.307 ms, p95=7.727 ms, p99=9.049 ms, p999=10.857 ms, max=14.784 ms; 漂移=+0.123 ms
    * 整段 512-tok (n=18): p50=3275.56 ms, p95=3337.60 ms
Workpoint / clocks / thermal / power:
  - MAX sysMonApp (n=8977): QDSP6 clk mean=1419.25 MHz / max=1478.4 MHz; Measured BIMC mean=3952.81 MHz / max=4237.29 MHz; Thermal Q6 throttle=0.0 MHz; AXI_RD max=6958.84 MB/s, AXI_WR max=5570.99 MB/s
  - MAX 热遥测: Prefill NSP peak 35.2 → 47.9 °C (+12.7 °C, ddr_max=42.8 °C, skin_max=37.27 °C); Decode NSP peak 39.6 → 44.8 °C (+5.2 °C, skin_max=37.71 °C)
  - TURBO sysMonApp (n=9009): QDSP6 clk mean=1347.81 MHz / max=1478.4 MHz; Measured BIMC mean=3018.02 MHz / max=4237.29 MHz; Thermal Q6 throttle=0.0 MHz; AXI_RD max=5669.16 MB/s, AXI_WR max=5228.63 MB/s
  - TURBO 热遥测: Prefill NSP peak 38.4 → 46.3 °C (+7.9 °C, ddr_max=43.2 °C, skin_max=38.28 °C); Decode NSP peak 40.4 → 44.0 °C (+3.6 °C, skin_max=38.16 °C)
  - 功耗限制（诚实声明）：USB 连接下 battery/power_now 恒定 83502242（静态缓存值），无法归因为独立 CDSP 动态功耗。
Decision RETAIN/REJECT/DEFER and justification:
  - RETAIN 持续负载诊断框架。关键工程发现：启用 B-dma-sync 后，即便在更低热负载的 TURBO corner 下，连续 T512 P50 也达到 77.265 ms（已低于 80 ms 近期目标且快于旧 MAX/MASK 80.871 ms 达 3.61 ms），同时 NSP 温升比 MAX 低 4.8 °C（+7.9 °C vs +12.7 °C）。
Unverified & next action:
  - R9-P1-04 保持 BLOCKED：需在断开 USB 电池供电或外部功率计（Monsoon / PMIC rail）下采集独立 CDSP 动态功耗，并由产品定义 10–30 分钟整机热预算验收线。
```

---

### 3.3 `R9-P1-03` & `R9-P2-03`：宿主可恢复客户端状态机、真机生命周期压测与 TSan 扩展

```text
Finding: R9-P1-03 / R9-P2-03 — 生产级未知完成/中毒状态机、真机生命周期压测与 TSan 覆盖扩展
Status: R9-P1-03 PARTIAL（宿主状态机 + 故障注入 + 真机压测 PASS；完整宿主框架集成待定）; R9-P2-03 PASS（宿主并发证明）
Source/commit/diff:
  - src/fixed/host/fixed_call.h:
    * 新增 enum decoder_block_fixed_call_outcome (OK/LOCAL_INVALID/REJECTED/UNKNOWN/POISONED)
    * 新增 decoder_block_fixed_batch_call_checked：transport!=0 与任意畸形/不可信信封（magic/version 错误、OK 时 backend/workers/length 不符、非 OK 时非零错误 backend/workers 或 length 异常）统一返回 UNKNOWN；同时兼容 service_fixed.c:336 非 OK 业务拒单时 backend==0 && workers==0 的真实 DSP 行为，正确归类为 REJECTED（不中毒）
    * 新增 struct decoder_block_fixed_client（init / batch_call / close_retry），UNKNOWN 自动置 poisoned=1，禁止继续复用旧 expected 盲重试，close_retry 区分 release 失败（保持 open 可重试）与 raw close 歧义
  - tests/fixed/integration/test_fixed_read_kv_call.c: 补齐本地非法、真实 zero-backend 业务拒单、7 类 transport==0 畸形信封、transport 失败后自动中毒、中毒后拒调、release 重试恢复、raw close 失败矩阵
  - tests/fixed/integration/test_fixed_tsan.sh: 新增 lifecycle-max (HAP_DCVS_VCORNER_MAX) corner
Variant flags & artifact SHA:
  - 真机压测使用 B-dma-sync (skel=38f6c15899a4e5ae304bd6735e89a775bb5e79916e45afdebcedffe496c18766) + sustained_runner (4326f5b247f20782df9e95bc67590da1a0301bf4734e4c7e77a54b38de0ffb60)
Input/weights/constant SHA: 同 §3.1
Numerical contract / oracle: 不改变任何数值路径；业务拒单/异常调用保证输出缓冲区逐字节保持原值（0x5a5a）且 KV 长度不推进
Unit + mutation + target test raw paths:
  - 宿主状态机故障注入：build/r9-final-gates-20261220/test_fixed_read_kv_call_v2 → FIXED_READ_KV_TRANSACTION PASS
  - 宿主全量服务与仿真器测试：tests/fixed/integration/test_fixed_service.sh → PASS（含 hexagon-sim v73 fixed block PASS、fixed softmax max HVX PASS、fixed next dump atomic 8/8 PASS）
  - 宿主生命周期测试：tests/fixed/integration/test_fixed_lifecycle.sh → 4/4 corner FIXED_LIFECYCLE PASS
  - 宿主 TSan（含 lifecycle-max）：build/r9-tsan-20261220 与 build/r9-final-gates-20261220/tsan-final → PASS，test_fixed_tsan_entry 5/5 PASS
  - Hexagon V73 QuRT 仿真器 QK 流水线故障注入：tests/fixed/unit/test_fixed_qk_pipeline.sh → PASS
  - 真机生命周期压测原始输出：build/r9-phase1-sustained-20261220/lifecycle-stress-device.txt
Concurrency / lifetime / failure injection:
  - 真机实测（QCS8550 unsigned PD）：
    * business_reject_check: T=1 at L=0 on fixed_t512.bin → outcome=2 (REJECTED), transport=0, st=1, len=0, poisoned=0, y0=0x5a5a (PASS)
    * test_rapid_20_cycles: 20 次快速 open → load → T512 → T1(L=512) → 重复 release 幂等 (rc=0, st=0) → close_retry 全 PASS，零资源泄漏
    * test_multi_session_arbitration: h1_load=(0,0), h2_concurrent_load=(0,3=DECODER_BLOCK_RESOURCE), h1_run_outcome=0 (len=512), h1_close=0, h2_reload=(0,0), h2_run_outcome=0, h2_close=0 (PASS)
  - 边界诚实声明：TSan 证明的是 C11/pthread 宿主侧并发与 RPC 生命周期原子性，不是 QuRT 真机内核内存模型。
Stack subtotal + external/runtime: 不涉及 DSP 栈增量（仅改宿主头文件）
ABBA raw arms / p50 / p95 / max / paired / T1: N/A
Workpoint / clocks / thermal / power: 真机压测在 HAP_DCVS_VCORNER_MAX 下完成
Decision RETAIN/REJECT/DEFER and justification:
  - RETAIN：修复了 R9 §5 指出的畸形信封未触发 UNKNOWN 中毒缺口，并在真机上暴露且修复了 service_fixed.c 非 OK 返回 backend=0/workers=0 的真实契约差异。
Unverified & next action:
  - 需将 decoder_block_fixed_client 接入正式上层推理宿主，并补充真机强制 kill/SSR（subsystem restart）恢复验证后方可完全关闭 R9-P1-03。
```

---

### 3.4 `R9-P2-04`（第二阶段主专项）：Projection Weight Dataflow（`COPY4` vs `DMA_SYNC` vs `DMA_ASYNC` 及探索性 `DMA_SYNC+ACT_PARALLEL`）

#### 3.4.1 Hexagon SDK 6.6.0.0 DMA 与 VTCM 硬件能力实证（前置孤立微基准）

- **SDK 文档与头文件核实（STATIC）**：
  - `Hexagon_SDK/6.6.0.0/docs/reference/feature_matrix.html` 确认 SM8550 / QCS8550 支持 `VTCM APIs`、`Unsigned PD`、`User DMA`（`Simulator: No`、`QEMU: No`，必须真机实测）。
  - Hexagon Tools `19.0.07` 内置 V73 User DMA（DM0）定义：`hexagon_types.h:2604–2655`（`hexagon_udma_descriptor_type0_t`、`HEXAGON_UDMA_*`）与 `hexagon_protos.h:8303–8390`（`Q6_dmstart_A`、`Q6_R_dmwait`、`Q6_R_dmpoll`）。
- **QCS8550 真机孤立探针实测（RAW，`build/r9-dma-probe-20261220/report.txt`，`libdma_probe.so` SHA-256 `7d111886666e174f14b4063f80cbad8a0bdfdc21061366e99ddad776dd6e2c91`）**：
  - **VTCM 容量**：`HAP_query_total_VTCM = 8,388,608 B`（`8 MiB`，1 page），`HAP_query_avail_VTCM = 8,388,608 B`（`8 MiB`）。
  - **Unsigned PD 权限边界（关键硬件实测发现）**：
    - `qurt_user_dma_dmsyncht` 未导出（`=0`）；`Q6_R_dmsyncht()` 与 `Q6_R_dmcfgrd_A()` 为特权指令，在 unsigned PD 中触发硬件异常 `0x8000040D`。
    - **`Q6_dmstart_A`、`Q6_R_dmwait`、`Q6_R_dmpoll` 在 unsigned PD 原生可用**（`dmwait=0x0`、`dstate=1`、`memcmp=0` 对 `28,672 B` 与 `155,648 B` DDR → VTCM 逐字节一致）。
    - **描述符位置铁律**：DM0 描述符**必须位于 32B 对齐的 L2-cached DDR/heap**（实测 Mode 1 & Mode 2 PASS）；将描述符放在 VTCM 会触发异常 `0x8000040D`（Mode 3 FAIL）。
    - **缓存一致性**：`qurt_mem_cache_clean` 可用（`rc=0`）；打包后的投影权重为只读缓冲区，在 `prepare()` 完成重排后执行一次 `qurt_mem_cache_clean(..., QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE)` 即可保证 DDR 数据对 DM0 全局可见，热路径零额外 cache flush；配合 `srcbypass=1` 跳过 L2 分配，避免污染 L2 缓存。
  - **孤立微基准性能（QCS8550 真机）**：
    - `K=896, N=4864, G=4`（纯传输）：`COPY4` `1.0281 ms (4.24 GB/s)` → `DMA_SYNC_BP1` **`0.1402 ms (31.08 GB/s, 7.33×)`**；带 4×HMX Producer：`COPY4` `1.8092 ms` → `DMA_SYNC_BP1` `0.9636 ms` → `DMA_ASYNC_BP1` `0.7928 ms`（`xor_match=1`）。
    - `K=4864, N=896, G=4`（纯传输）：`COPY4` `1.0218 ms (4.27 GB/s)` → `DMA_SYNC_BP1` **`0.0945 ms (46.14 GB/s, 10.81×)`**；带 4×HMX Producer：`COPY4` `1.5042 ms` → `DMA_SYNC_BP1` `0.6080 ms` → `DMA_ASYNC_BP1` `0.5056 ms`（`xor_match=1`）。

#### 3.4.2 端到端四变体对照总表（2x ABBA + 独立 Producer Profile + 连续 Decode 验证）

| Variant | 宏开关（均基于冻结 `MAX/MASK` + `CHUNK256` + `FFN_GROUP=4`） | 额外 VTCM | 栈小计（主/worker） | T512 P50 (ms) | 相对基线变化 | 配对 `T512+T1` P50 (ms) | `PROJECT` / `WEIGHT_COPY` / `ROPE_JOIN` (Profile ms) | 连续 Decode 回归（`short` / `long`） | 数值正确性 | 决策 |
|---|---|---:|---|---:|---:|---:|---|---|---|---|
| **A (`A-copy4`)** | 冻结基线（同步 `COPY4`） | `0 B` | `5960 / 3240 B` | `80.944`（vs B）<br>`80.747`（vs C） | 基线 | `87.376` | `22.133 / 9.673 / 0.622` | 基线 | `288/288` EXACT | **FROZEN** |
| **B (`B-dma-sync`)** | `-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC` | **`0 B`** | **`5960 / 3240 B`** | **`71.481`** | **`-9.463 ms (-11.69%)`**<br>(`400/400`) | **`77.885`**<br>(`-9.491 ms`) | **`13.735 / 1.683 / 0.661`** | `short`: **`+0.0008 ms`**<br>`long`: **`-0.0716 ms`**（零退化） | `288/288` T512 + `144/144` Decode EXACT + `6/6` 形式 QNN 门禁 PASS | **RETAIN（opt-in 候选最优）** |
| **C (`C-dma-async`)** | `-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC` | `+155,648 B` | `5960 / 3240 B` | `77.119` | `-3.628 ms (-4.49%)`<br>（比 B 慢 **`+5.638 ms`**） | `83.648` | `18.753 / 0.158 / 7.938` | `short`: `-0.0327 ms`<br>`long`: `-2.157 ms` | `288/288` + `144/144` EXACT | **REJECT（劣于 B）** |
| **D (`D-dma-async-actpar`)** | `DMA_ASYNC + PROJ_ACT_PARALLEL` | `+155,648 B` | `5832 / 3240 B` | `74.234` | 比 C 快 `-3.092 ms`，仍比 B 慢 `+2.75 ms` | `80.759` | 未单采 | 未单测 | `288/288` EXACT | **REJECT（劣于 B/E）** |
| **E (`E-dma-sync-actpar`)** | `DMA_SYNC + PROJ_ACT_PARALLEL`（探索性） | **`0 B`** | **`5832 / 3240 B`** | **`68.841`** | 比 B 再快 **`-2.784 ms (-3.89%)`**<br>(`397/400`) | **`75.485`**<br>(`-2.691 ms`) | **`10.854 / 1.653 / 0.656`**<br>(`ACT_PACK 3.379 → 0.932`) | 待补独立连续 Decode 与持续负载验证 | `288/288` EXACT | **DEFER / EXPLORATORY** |

> **关键根因解释（为什么 `DMA_SYNC` 胜出 `DMA_ASYNC` 达 `5.64 ms`）**：
> 独立 Producer Profile（`build/r9-phase2-dma-20261220/profiles-summary.json`，同为 `Q6=1478.4 MHz`、`dcvs=0`）直接揭示了物理瓶颈：
> - `C-dma-async` 虽将 `PROJ_WEIGHT_COPY` 压至 `0.158 ms`、Producer 墙钟 `QKV_BIAS_WORK` 压至 `10.774 ms`，但**在 HMX 计算与 HVX merge 的同时并发驱动 DM0 写 VTCM，严重挤占了 3 个后台 HVX requant consumer 线程的 SMT/内存带宽，导致消费者汇合尾延迟 `ROPE_WORK (ROPE_JOIN)` 从 `0.661 ms` 暴涨至 `7.938 ms`（`+7.277 ms`）**，最终 `PROJECT` 反而倒退至 `18.753 ms`！
> - 相反，`B-dma-sync` 每次发出 `Q6_dmstart_A` 后立即 `Q6_R_dmwait()`，在 DM0 以 `31–46 GB/s` 极速搬运期间短暂让出 producer 硬件线程资源，后台 3 个 HVX requant worker 几乎零争抢（`ROPE_JOIN = 0.661 ms`），且 `srcbypass=1` 避免污染 L2，连带使 `MIDDLE (6.235→5.887)`、`RESIDUAL1 (2.005→1.752)`、`SWIGLU (12.048→11.828)`、`PREP (10.254→10.069)` 同步加速，实测总收益达到 **`-9.463 ms`** 且**额外 VTCM 需求为 `0 B`**！

#### 3.4.3 `R9-P2-04` 标准 Handoff 卡片

```text
Finding: R9-P2-04 — Projection Weight Dataflow 专项（COPY4 vs DMA_SYNC vs DMA_ASYNC + 探索性 DMA_SYNC+ACT_PARALLEL）
Status: PASS（B-dma-sync RETAIN 为 opt-in 候选；C-dma-async REJECT；E-dma-sync-actpar DEFER 探索）
Source/commit/diff:
  - src/fixed/dsp/fixed_prefill_hmx.c:
    * 新增互斥 opt-in 开关 DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC 与 DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC
    * 保留四 worker 并行、CHUNK256、FFN_GROUP=4、独立 Scalar Oracle
    * 64B 对齐堆内存 h->dma_desc（规避 V73 VTCM 描述符异常）、prepare() 一次性 qurt_mem_cache_clean、热路径 srcbypass=1 DM0 传输
    * async 变体在 plan_hmx_vtcm() 中显式分配 +155,648 B weight_slot1_at，维护 slot 生命周期 FREE→FILLING→READY→IN_USE→FREE，所有错误路径无条件执行 if (dma_inflight) (void)Q6_R_dmwait() 排空后才允许释放或退出
  - scripts/build.sh: 注册两枚显式互斥开关并校验依赖关系
  - tests/common/test_build_contract.py: 新增 DMA 开关及互斥性合约测试（44/44 PASS）
  - 动态路线零改动隔离证据：build/r9-final-gates-20261220/dynamic-isolation.json（114/114 函数反汇编与 9/9 ALLOC 段完全一致）
  - 符号增量：build/r9-final-gates-20261220/dma-sym-diffs.json（A-copy4 vs B-dma-sync 仅 5 个函数尺寸变化：fixed_prefill_hmx_attention_begin/create/project_blocks_stream、hmx_qk_impl、prepare）
Variant flags & artifact SHA (见 build/r9-phase2-dma-20261220/builds-manifest.json):
  - A-copy4: skel=186787cfed3a7d2059e6984be304271ec660dc9fcc885652ec064322cc54ff30, host=69b6695020af71f1728ae3af846f48e8dd97613fe4cad18779804ed2df422dca, id=bcdf1a5bfbdf9823dc212d7530193b1b68fc529b59f12afcd352dbc47f946634
  - B-dma-sync: skel=38f6c15899a4e5ae304bd6735e89a775bb5e79916e45afdebcedffe496c18766, host=770f3981f818547ca16a3040b8507a2e4c9416b66724a2198e049a160ba22fe0, id=5ca554c060278281d436007c709fde37a5138a07d7fb42fe852bcd943c807c27
  - C-dma-async: skel=722de27d1d16923b2d9af018d151830c91a531c861ed53e4690fb4c60671f7b0, host=2750067f41534459343795b0813ec9df351a3acfa4e6e50c87efafed9e3e806c, id=cc671d837227abf10d51fdf3df10bb947bb423dfb41167646ad442d4d6895e29
  - D-dma-async-actpar: skel=803692acd24a3c66be68dfae64a580b01e56013e5172f093fbf4bcb97473b1dd, id=6875aa1a54f99a3363a11c122d6337ed23b982fb0274eb9933010f10498dc004
  - E-dma-sync-actpar: skel=6d98851f959cb83d4f2413376cbdc1c31d500f021c543492b74a4b5bb72f6254, host=b002b24cf241add93500b81c703203528d64cfa332fbc6a23af2eaaac49113e7, id=f5fea226add77087768a81ac3746503befa0414fd8cf56a7a0d2a05940697ea2
  - diag-{copy4,dma-sync,dma-async,dma-sync-actpar}: 见 builds-manifest.json（诊断与 benchmark 严格分离）
Input/weights/constant SHA: 同 §3.1；形式验证对照 artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz
Numerical contract / oracle:
  - 独立 CPU Scalar Oracle 全量精确一致：每组 2x ABBA 288/288 T512 张量 EXACT；连续 Decode short 72/72 + long 72/72 EXACT。
  - B-dma-sync 形式 short+long 验证（tools/common/summarize.py 对照 qnn-0.3c-formal-d2.tar.gz）：
    6/6 数值门禁 PASS（short hidden_out rel_l2=0.00497226, long hidden_out rel_l2=0.00153943, k/v 全 PASS），repeat.short/long 6-rep 字节完全一致 PASS；正式 build 门禁维持 FAIL（未放宽）。
Unit + mutation + target test raw paths:
  - DMA 探针微基准：build/r9-dma-probe-20261220/report.txt
  - 端到端 ABBA：build/r9-phase2-dma-20261220/abba-{copy4-vs-dma-sync,copy4-vs-dma-async,dma-async-vs-actpar,dma-sync-vs-actpar}.json
  - 独立 Producer Profile：build/r9-phase2-dma-20261220/profiles-summary.json
  - 连续 Decode 回归：build/r9-phase2-dma-20261220/decode-check-copy4-vs-dma-{sync,async}.json
  - 形式 short/long 汇总：build/r9-phase2-dma-20261220/formal-short-long-b-dma-sync/summary-qnn-d2.md
  - 宿主全量回归：build/r9-final-gates-20261220/{common-unit-tests,rpc-lifecycle-tests,lifecycle-tests,prefill-unit-tests,tsan-final,check-repository}.log
Concurrency / lifetime / failure injection:
  - DM0 描述符位于 64B 对齐堆内存，权重缓存 prepare() 一次性 flush；同步模式每次传输后立即 Q6_R_dmwait() 建立硬件完成 happens-before HMX 消费；异步模式所有错误退出路径无条件排空 Q6_R_dmwait()。
  - 真机 20 次快速 open/load/T512/T1/close 压测 + 双 handle 并发仲裁 + 90s/60s 持续负载零错误通过。
Stack subtotal + external/runtime:
  - A-copy4 / B-dma-sync / C-dma-async: 主 5960/8192 B，worker 3240/4096 B（strict_rc=2，external unknown: vsnprintf/floor，runtime UNVERIFIED）
  - E-dma-sync-actpar: 主 5832/8192 B，worker 3240/4096 B（strict_rc=2，runtime UNVERIFIED）
ABBA raw arms / p50 / p95 / max / paired / T1:
  - A-copy4 vs B-dma-sync (2x ABBA, n=20/arm):
    T512: A 80.9437 (p95=81.7784, max=81.9170) → B 71.4808 (p95=72.5152, max=72.6097), Delta=-9.4629 ms (-11.69%), b_lt_a=400/400
    Post-prefill T1: A 6.4787 → B 6.3796 ms (-0.0991 ms, b_lt_a=235/400)
    Paired T512+T1: A 87.3764 (p95=88.5058) → B 77.8853 (p95=79.0513), Delta=-9.4911 ms (-10.86%), b_lt_a=400/400
    连续 Decode 回归: short (n=5120/arm) 6.1351 → 6.1359 ms (+0.0008 ms); long (n=1280/arm) 17.3868 → 17.3153 ms (-0.0716 ms)
  - A-copy4 vs C-dma-async (2x ABBA, n=20/arm):
    T512: A 80.7468 → C 77.1192 ms (-3.6275 ms / -4.49%, b_lt_a=400/400); Paired 87.4603 → 83.6479 ms (-3.8124 ms)
  - B-dma-sync vs E-dma-sync-actpar (2x ABBA, n=20/arm):
    T512: B 71.6252 (p95=72.1679) → E 68.8410 (p95=69.9078, max=70.5401), Delta=-2.7842 ms (-3.89%), b_lt_a=397/400
    Paired T512+T1: B 78.1753 → E 75.4846 ms (-2.6907 ms, b_lt_a=388/400)
Workpoint / clocks / thermal / power:
  - ABBA 与独立 Profile 均在 HAP_DCVS_VCORNER_MAX（Q6=1478.4 MHz，dcvs=0）；持续负载（MAX 与 TURBO）见 §3.2。
Decision RETAIN/REJECT/DEFER and justification:
  - B-dma-sync: RETAIN（显式 opt-in 候选，暂不改生产默认，待 P1 全关闭后审批晋级）— 零额外 VTCM、零额外栈、零 Decode 退化、T512 大幅提速 -9.463 ms（持续态 MAX 69.233 ms / TURBO 77.265 ms 均突破 80 ms 近期目标）。
  - C-dma-async / D-dma-async-actpar: REJECT — 硬件并发挤占 3 worker HVX requant 导致 ROPE_JOIN 暴涨 +7.28 ms，端到端反慢于 B-dma-sync 达 5.64 ms 且多占 152 KiB VTCM。
  - E-dma-sync-actpar: DEFER（探索性保留）— 虽在单层 T512 上达成 68.841 ms（突破 70 ms 研发探索预算），但尚未完成独立 short/long 连续 Decode 与持续热稳态验证，不凭单一 T512 决定晋级。
Unverified & next action:
  - 需补齐 E-dma-sync-actpar 的独立 short/long 连续 Decode 回归与持续负载验证；在关闭 R9-P1-01/02/04 前不得修改默认路由或正式 build 门禁。
```

---

### 3.5 `R9-P1-01`、`R9-P1-02`、`R9-P2-06`、`R9-P3-01` 状态摘要卡片

```text
Finding: R9-P1-01 — 正式发布身份、17 节点真实 HTP dump 与全节点数值一致性
Status: BLOCKED
Evidence: STATIC / RAW
Summary:
  - 经核查 artifacts/qnn-evidence/，当前仓库不存在真实 QNN HTP 17 节点中间张量 dump；同时工作区为未审批候选状态，不伪造发布提交或 QNN bit-exact 宣称。
  - B-dma-sync 在现有 qnn-0.3c-formal-d2.tar.gz 下的 formal short/long 6/6 数值门禁 + 6-rep 字节一致均 PASS，正式 build 门禁按规范维持 FAIL。
Next action: 外部导出并按 artifacts/manifest.sha256 登记 17 节点真实 HTP dump，并在全部 P1 关闭后由维护者批准正式发布提交与默认开关晋级。
```

```text
Finding: R9-P1-02 — 全调用链栈上界证明 / 真机运行时栈高水位
Status: BLOCKED
Evidence: STATIC
Summary:
  - 所有新构建（B-dma-sync / C-dma-async / E-dma-sync-actpar / B-dma-sync-turbo）主线程静态小计 5832–5960/8192 B，worker 3240/4096 B，未增加任何栈占用。
  - tools/common/stack_audit.py --strict 因未知外部符号（vsnprintf / floor / QuRT / libhexkl_micro 内部）返回 exit 2；运行时栈高水位未在真机测得，维持 UNVERIFIED / BLOCKED。
Next action: 通过 QuRT 栈哨兵/高水位 API 在真机实测主线程与 4 worker 峰值栈，或提供经审批的外部符号栈预算清单。
```

```text
Finding: R9-P3-01 — RMS_EXACT_ROOT_ONCE 淘汰登记
Status: CLOSED / REJECT
Evidence: REPLAY / RAW
Summary:
  - 已在 docs/fixed/evidence/r8-execution-20261220.md 与 docs/fixed/review/R9_HANDOFF_20261220.md 正式登记为 REJECT；生产候选保留 RMS_HVX_SUM。
```

```text
Finding: R9-P2-06 — 次级内核优化（SwiGLU / RMS / QK / Softmax / Commit）
Status: DEFER
Evidence: RAW（来自 diag-dma-sync 与 diag-dma-sync-actpar Profile）
Summary:
  - 在 B-dma-sync（wall 72.514 ms）下，PROJECT 已从 22.133 ms 降至 13.735 ms（E-dma-sync-actpar 进一步降至 10.854 ms）；下一阶段最大剩余热点转为 SWIGLU（11.828 ms）、PREP/RMS（10.069 ms）、QK_WORK（7.150 ms）、SOFTMAX_WORK（6.396 ms）。
  - 遵循 R9 规则，不重复已证伪方案，待 P1 推进与 E-dma-sync-actpar 完整 Decode/持续验证后再排期。
```

---

## 4. 实际执行命令与全量门禁结果

| 验证项 | 命令 / 路径 | 状态 | 备注 |
|---|---|---|---|
| 动态路线零改动隔离 | `build/r9-final-gates-20261220/dynamic-isolation.json` | **PASS** | `114/114` 函数、`9/9` ALLOC 段完全一致 |
| 仓库布局与脚本合约 | `python3 tools/common/check_repository.py` + `tests.common.test_build_contract` + `test_repository_layout` + `test_stack_audit` + `test_verify_bundle` + `test_fixed_tsan_entry` | **PASS** | 覆盖 DMA 开关与互斥合约 |
| 宿主状态机与故障注入 | `build/r9-final-gates-20261220/test_fixed_read_kv_call_v2` | **PASS** | `FIXED_READ_KV_TRANSACTION PASS`（含 7 类畸形信封与 zero-backend 拒单） |
| 宿主 RPC/生命周期/仿真器 | `tests/fixed/integration/test_fixed_lifecycle.sh` + `test_fixed_service.sh` + `tests/fixed/probes/rpc_lifecycle/test_probe.py` + `tests/fixed/unit/test_fixed_prefill.sh` + `test_fixed_qk_pipeline.sh` | **PASS** | 含 Hexagon v73 sim `fixed block PASS`、`fixed softmax max HVX PASS`、`next dump atomic 8/8 PASS`、QK 流水线故障注入 `PASS` |
| 宿主 TSan（含 `lifecycle-max`） | `tests/fixed/integration/test_fixed_tsan.sh` (`build/r9-tsan-20261220`, `build/r9-final-gates-20261220/tsan-final`) | **PASS** | 仅证明宿主 pthread 模型 |
| 真机生命周期压测 | `build/r9-phase1-sustained-20261220/lifecycle-stress-device.txt` | **PASS** | 实测业务拒单非中毒、20 次快速周期、重复 release、双 handle 并发仲裁 |
| 真机 `MAX/Base` vs `MAX/MASK` 三指标 | `build/r9-phase1-decode-20261220/decode-workload-summary.json` | **PASS** | `432/432` EXACT，short/long Decode 零退化 |
| 真机 DMA 探针 + 端到端 4 变体 | `build/r9-dma-probe-20261220/report.txt` + `build/r9-phase2-dma-20261220/abba-*.json` | **PASS** | `B-dma-sync` `-9.463 ms` (`400/400`)，Decode 零退化；`C-dma-async` 证伪并 REJECT |
| 真机 `MAX` & `TURBO` 持续负载 + `sysMonApp` | `build/r9-phase1-sustained-20261220/sustained-and-lifecycle-summary.json` | **PASS（诊断态）/ BLOCKED（生产功耗）** | `98.2–99.7%` 占空比，零热降频；独立 CDSP 功耗缺失 |
| `B-dma-sync` 形式 `short/long` 数值验证 | `build/r9-phase2-dma-20261220/formal-short-long-b-dma-sync/summary-qnn-d2.md` | **6/6 数值 PASS / 形式总门禁 FAIL（预期）** | 正式 `build` 门禁严格保留未放宽 |

---

## 5. Knowledge Delta（本轮新增实证知识）

1. **QCS8550 Hexagon v73 Unsigned PD User DMA（DM0）硬约束（OBSERVED / RAW）**：
   - `Q6_dmstart_A` / `Q6_R_dmwait` / `Q6_R_dmpoll` 可在 unsigned PD 原生运行，DDR → VTCM（`srcbypass=1`）带宽达 `31.08–46.14 GB/s`（相对 `COPY4` `4.25 GB/s` 提升 `7.3–10.8×`）。
   - `Q6_R_dmsyncht`、`Q6_R_dmcfgrd_A` 为特权指令，`qurt_user_dma_dmsyncht` 未导出；**DM0 描述符必须位于 32B 对齐的 L2-cached DDR/heap，放 VTCM 必触发 `0x8000040D` 异常**。
2. **为什么同步 DMA 远胜异步双缓冲 DMA（OBSERVED / RAW）**：
   - 在 4-worker SMT 流水线中，异步双缓冲（`C-dma-async`）使 DM0 写 VTCM、HMX 矩阵乘、HVX merge 与 3 个后台 HVX requant 消费者高度重叠，导致消费者汇合尾延迟 `ROPE_JOIN` 由 `0.661 ms` 暴涨至 `7.938 ms`，端到端反而比 `B-dma-sync` 慢 `5.638 ms` 且多耗 `152 KiB` VTCM。
   - 同步 `B-dma-sync` 借 `Q6_R_dmwait()` 短暂让出 producer SMT 槽位并配合 `srcbypass=1` 免污染 L2，零额外 VTCM、零额外栈，实现端到端 `-9.463 ms` 提速；且在 `TURBO` 下连续 T512 即可达到 `77.265 ms`（`< 80 ms` 且比 `MAX` 低温 `4.8 °C`）。
3. **真实 DSP 业务拒单信封契约（OBSERVED / RAW）**：
   - `src/fixed/rpc/service_fixed.c:336` 仅在 `reply.status == DECODER_BLOCK_OK` 时填充 `reply.backend` 与 `reply.workers`，非 OK 业务拒单时两字段保持 `0`；宿主校验层必须分别校验 OK 信封与非 OK 拒单信封，才能既拦截畸形信封（触发 `UNKNOWN` 中毒）又不误伤正常业务拒单（`REJECTED` 不中毒）。
