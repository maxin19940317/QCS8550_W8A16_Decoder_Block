# SM8550 W8A16 Decoder Block — R8 两阶段工程执行交接报告（Agent Handoff）

- 报告日期：2026-12-20
- 对应评审：`docs/fixed/review/SM8550_W8A16_CODE_REVIEW_R8.md`（R8 / 2026-12-20）
- 路线与平台：`qnn_aligned_fixed_a16_v1`，QCS8550 / SM8550（`kalama`，`soc_id=603`，Hexagon v73，SDK 6.6.0.0，Hexagon Tools 19.0.07）
- 源码基线：`branch=qnn-fixed-hmx`，`HEAD=7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`（dirty candidate workspace；未执行 `git commit` / `git push`，未修改设备频率或权限）
- 历史归档完整性（`REPLAY` / `RAW`）：`artifacts/manifest.sha256` 及历史归档保持完全不可变，经本轮复核 SHA-256 匹配：
  - `artifacts/source/r7-execution-20261219-evidence.tar.gz`：`afcf8ee9...`（PASS）
  - `artifacts/source/r7-followup-rms-max-stack-20261219.tar.gz`：`67de30d1...`（PASS）
- 综合结论：**RETAIN ENGINEERING CANDIDATES（工程候选证据通过） / PRODUCTION ACCEPTANCE BLOCKED（正式生产验收仍由 `R8-P1-01`、`R8-P1-02`、`R8-P1-03` 硬件压测项阻塞）**。

---

## 0. 冻结基线、变体矩阵与口径声明

### 0.1 冻结 R8 工程性能基线（不可修改）

| 冻结基线 | 配置 | T512 P50 (ms) | 来源与证据标签 |
|---|---|---:|---|
| R8 冻结基线 1 | `TURBO + RMS MASK`（变体 B） | `91.217292` | `build/r7-followup-20261219/` `combined` B 臂（`RAW` 复算） |
| R8 冻结基线 2 | `MAX + Base`（变体 C） | `81.683229` | `build/r7-followup-20261219/` `MAX` B 臂（`RAW` 复算） |

### 0.2 变体胜出矩阵（严禁混用变体或相加独立收益）

> 严格约束：禁止将 `TURBO` 下 `MASK` 独立收益（`-1.238 ms`）与 `Base` 下 `MAX` 独立收益（`-11.172 ms`）直接相加。`MAX/Base` → `MAX/MASK` 的实际隔离 2x ABBA 收益为 **`-0.978 ms`**（`81.822 → 80.844 ms`），证实两者不可线性叠加。
> 性能目标口径：`80 ms` 为近期探索目标（本轮 `win-max` 候选在无 profile ABBA p50 `73.751 ms`、sustained p50 `73.645 ms` 上已突破 80 ms）；`70 ms` 仅为后续研发预算，**不构成任何延迟承诺**。

| 变体 ID | Corner | 相对 Base 增量宏（均显式 opt-in） | 场景 / 样本数 | T512 Min / **P50** / P95 / Max (ms) | T1 Min / **P50** / P95 / Max (ms) | 数值一致性（相对 CPU Oracle） | 静态栈（Main / Worker） | 候选结论 |
|---|---|---|---|---:|---:|---|---|---|
| `A-turbo-base` | `TURBO` | 无（R8 Base 冻结配置） | R8 `combined` A（n=20，`RAW`） | `89.766 / 92.455 / 94.275 / 94.421` | `6.954 / 7.244 / 8.120 / 8.146` | 历史 100% 匹配 | `5960 / 3304 B` | 冻结对照组 |
| `B-turbo-mask` | `TURBO` | `+RMS_SPLIT_FALLBACK +RMS_MASK_FALLBACK` | R8 `combined` B（n=20，`RAW`） | `87.134 / 91.217 / 92.688 / 92.924` | `6.724 / 7.276 / 8.159 / 8.813` | 历史 100% 匹配 | `5960 / 3240 B` | **R8 冻结基线 1** |
| `C-max-base` | `MAX` | 仅 `DSP_CORNER=MAX` | R8 `MAX` B（n=20，`RAW`） / Phase1 ABBA C（n=20，`RAW`） | `80.251 / 81.683 / 82.966 / 83.122`（R8）<br>`79.518 / 81.822 / 82.696 / 83.195`（P1） | `6.107 / 6.396 / 6.775 / 8.800`（R8）<br>`5.709 / 6.458 / 7.163 / 7.192`（P1） | 288/288 EXACT（P1） | `5960 / 3304 B` | **R8 冻结基线 2** |
| `D-max-mask` | `MAX` | `+RMS_SPLIT +RMS_MASK` | Phase1 ABBA D（n=20，`RAW`） | `79.537 / 80.844 / 81.751 / 82.394` | `6.039 / 6.723 / 7.193 / 7.210` | 288/288 EXACT；short/long 6/6 QNN 门禁 PASS | `5960 / 3240 B` | Phase 1 胜出（较 C `-0.978 ms`） |
| `cand-exact-once` | `MAX` | D 去掉 `RMS_HVX_SUM`，改 `+RMS_EXACT_ROOT_ONCE` | Phase2 RMS ABBA B（n=20，`RAW`） | `79.444 / 80.846 / 81.317 / 81.451` | `6.129 / 6.467 / 7.369 / 7.559` | 360/360 EXACT；V73 sim 7/7 PASS | `5960 / 3240 B` | **DEFER / 不晋级**（`+0.167 ms`, 199/400） |
| `cand-qkvo-vtcm` | `MAX` | D `+PROJ_QKVO_VTCM` | Phase2 5A ABBA B（n=20，`RAW`） | `73.808 / 76.366 / 77.332 / 77.895` | `5.855 / 6.626 / 7.027 / 7.534` | 324/324 EXACT | `5960 / 3240 B` | **RETAIN**（较 D `-4.307 ms`, `400/400`） |
| `cand-qkvo-pingpong` | `MAX` | 5A `+PROJ_WEIGHT_PINGPONG`（已回退） | Phase2 5B ABBA B（n=20，`RAW`） | `87.518 / 88.537 / 89.739 / 89.888` | `5.803 / 6.587 / 6.986 / 7.093` | 324/324 EXACT | N/A（已移除） | **REJECT & REVERT**（`+11.663 ms`, `0/400`） |
| `cand-qkvo-actpar` / **`win-max`** | `MAX` | D `+PROJ_QKVO_VTCM +PROJ_ACT_PARALLEL` | Phase2 5C ABBA B（n=20，`RAW`）<br>Sustained `win-max`（n=50，`RAW`） | `70.737 / 73.751 / 74.758 / 75.531`（ABBA）<br>`71.477 / 73.645 / 75.243 / 75.502`（Sust） | `6.090 / 6.424 / 7.015 / 7.128`（ABBA）<br>`5.850 / 6.684 / 7.274 / 10.856`（Sust） | 324/324 + 360/360 EXACT；short/long 6/6 QNN 门禁 PASS | **`5832 / 3240 B`**（Main 降 128 B） | **MAX 档胜出候选**（较 5A `-2.761 ms`, `395/400`） |
| **`win-turbo`** | `TURBO` | B `+PROJ_QKVO_VTCM +PROJ_ACT_PARALLEL` | Sustained `win-turbo`（n=50，`RAW`） | `79.590 / 82.078 / 83.632 / 84.750` | `6.443 / 7.147 / 7.464 / 7.783` | 360/360 EXACT | **`5832 / 3240 B`** | **TURBO 档胜出候选**（较冻结 B `-9.14 ms` 量级，需单独 ABBA 若需精确 delta） |

- **统计口径（统一执行）**：P50 = 样本中位数；P90/P95/P99 = nearest-rank `ceil(q * n)`（`n=20` 时 P95 取排序后第 19 个样本，而非 max；`n=50` 时 P90/P95/P99 分别取第 45/48/50 个样本）。独立阶段 Profile P50 严禁相加作为整次 P50。

---

## 1. 全量构建身份与二进制哈希表（RAW）

所有构建均基于 `qnn_aligned_fixed_a16_v1`、`branch=qnn-fixed-hmx`、`HEAD=7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`（dirty candidate），使用 Hexagon SDK 6.6.0.0 + Tools 19.0.07。

| 构建目录 | 关键增量标志 | `libqcs_decoder_block_skel.so` SHA-256 | `decoder_block_host` SHA-256 | `build-identity.txt` SHA-256 |
|---|---|---|---|---|
| `build/r8-phase1-20261220/A-turbo-base` | `DSP_CORNER=TURBO`（Phase1 改前快照） | `943769e1c6cc46602dab0b721daa674b6a2f62e60cefe3427384e6251bc6a7fe` | `5538e4924e410304085782b9cad4b008d6f43be1fd7557f20066c094cc0c0c09` | `ce632fffa731e28ff4a780a284ea8f20f6741e89e7f827a5ae061d2246bca03a` |
| `build/r8-phase1-20261220/B-turbo-mask` | `DSP_CORNER=TURBO +RMS_SPLIT +RMS_MASK` | `df65a2179bb6bb418f285f39e2cf4bb45b983023e60185e12f663aafa04a526f` | `9382c03dedf4ee001d910350cf1fd5fb99f197fd170c3e09a7aec43fe99dad18` | `efe8712865943b638484bd71dd093931c4e11eba2acb2faab428583dd31e9523` |
| `build/r8-phase1-20261220/C-max-base` | `DSP_CORNER=MAX` | `cc08a969fec4f1e816748e31818e7b4509ca459f1b1b18a510bdda9dcd483932` | `329a5eda8d75aaabcea02c3714e28f8cb1cdf2b9188cc5665b3ebd791e4b1f25` | `59648afd6c79569341dc7925f702f0a63e8b54169dc3a9ca1d4f0f25f3c3e765` |
| `build/r8-phase1-20261220/D-max-mask` | `DSP_CORNER=MAX +RMS_SPLIT +RMS_MASK` | `26cd05010bc9bc0e94d9a5cb459347fa8289b6a639fc5fa2c677f5ec336fd79d` | `8dbd73b243c1d54aff64111cc7b7743ac817e6f0ad88ce973f70f48b7aa3b5de` | `9dde48c046c31a934417c061483f3d6d34d9606ce227f496d1ebbcd12e267225` |
| `build/r8-phase1-20261220/diag-max-mask-rms` | D `+PROFILE +RMS_PROFILE`（独立诊断） | `7b88fdb43f1a9a8212c8b6dc05a65ca01d1ba260f420bd60f74ff9b14c8a2aa1` | `7740f9cfaa4313367e74bf58d869f1cb064bf2e45ef45c326ddf66a3dbe9308c` | `146410b304ebb187ebc0a373b2c903ee3252c5140f3b98345e195971b63ba1d8` |
| `build/r8-phase1-20261220/diag-max-mask-prod` | D `+PROFILE +RUNTIME_DIAGNOSTICS +PRODUCER_PROFILE` | `6b8c147e7fa1a070f5f078cf9a2077ec23d3d240318ba8d2f576a39ef65fcbec` | `e176280020046506351606f5e026237ef3f2e5c536b862c982baf55f8f1aa720` | `e476cc93964d68b141ecccd5100e11469bb7b8cd61425194dba8c438db1e22a8` |
| `build/r8-phase2-rms-20261220/cand-exact-once` | D `-RMS_HVX_SUM +RMS_EXACT_ROOT_ONCE` | `1ae34950acdac2e475ecead3d6a397f7c4d5e22bf25a409c44c0b7eb4f90379e` | `d30b48154fadf7945646ee9535488d74d8df7acf9152bb9cbebdb62605c3a66e` | `990088e8612b2556bcaf21f9b19ff519cdd557f54878e76ff25d519983b24065` |
| `build/r8-phase2-proj-20261220/cand-qkvo-vtcm` | D `+PROJ_QKVO_VTCM` | `9692aed0fc931699aaaeb0620396cd588b0d2b0b8ffa936f1fe2eabf877d1a64` | `c5f5007c0d96330c2605bb0f93c64106a87c5276781e6bca8cc1df40e05a5374` | `410d58754ff505149ee711834e3ec5a454539b12dd3f26cf0c8d066fd809a2de` |
| `build/r8-phase2-proj-20261220/cand-qkvo-actpar` | D `+PROJ_QKVO_VTCM +PROJ_ACT_PARALLEL` | `9fe38cd3567a2426c016c6ece655c2ba94ebb00ff165a49802cebe1c96bec1f8` | `d31a644bb0bbed2289f3acd36db15448e44a221b22689623493a9b8b2033e7b4` | `b10fb04addeef7012fdc24947c2c4db1a5c56919e0072499cd2469c5e8c1fa52` |
| `build/r8-phase2-sustained-20261220/win-turbo` | B `+PROJ_QKVO_VTCM +PROJ_ACT_PARALLEL` | `040bb41ccad0e4a6b497c42bad6ebcd474b8502f59dfab24cccd21947967efe1` | `ab6e35ad75dc8167264e33116caa3c8c330747340da7d61de629a389bdfa53d7` | `b23e2d0e6bd281edd02e757bb3f782ea0999d2c378c3e3c882ae7f186a89eed0` |
| `build/r8-phase2-sustained-20261220/win-max` | D `+PROJ_QKVO_VTCM +PROJ_ACT_PARALLEL`（最终源码） | `6d1c81400c5a0caa0fa140c6b18f46b0ce416978c0e6df9fce2d60485222c359` | `6a919725cc1c3f64c90f444f2691c9498a147bf94ef7d428ef68eee7ed5f943c` | `dc79921733c8e1245c0ff81510359419168269ab3ee9804a17cd40abe07bef02` |

### 1.1 本轮修改的源码与文档文件哈希（STATIC / RAW）

| 文件路径 | SHA-256 | 对应 Finding |
|---|---|---|
| `src/fixed/rpc/service_fixed.c` | `0a3f90bcd9da548114e9865eddadd1680375df92bbc47aec917ac0b7531865a9` | `R8-P1-03` |
| `src/fixed/host/fixed_call.h` | `db033d604202a71b1d9c2689ff244e65fdb3baaee9b59fe0be11d65858f41dda` | `R8-P1-03`, `R8-P2-03` |
| `src/fixed/dsp/fixed_prefill.c` | `d03c75c8f38e3a725dd4d13fc38c2cdb5b025251dc5bf1dc15fc68a2fa5cad30` | `R8-P2-02`, `R8-P2-05` |
| `src/fixed/dsp/fixed_prefill_hmx.c` | `da92e75f4b3f744714a8f1ab621a2e7e2f579c859cb505384a93be4705061b1f` | `R8-P2-05` |
| `src/fixed/dsp/fixed_prefill_hmx.h` | `eaa4e0cf9ff4e5a835535230edd89e0a630f12fec6ae854f67076fc8ab6f028a` | `R8-P2-05` |
| `src/fixed/dsp/fixed_prefill_kernels.h` | `885ad4d535e168fde17444288a065fdd0599aa65963d44f71740159481c8afa9` | `R8-P2-05` |
| `src/fixed/dsp/fixed_project.h` | `fe56e63255606bd9f562baf6e21a0e12c86e0cb54e6d780a7560d569a40effed` | `R8-P2-05` |
| `src/fixed/dsp/fixed_project.c` | `c074edfb720e339831d4084ce2a7af3a7bf1dbfa42162f5769490215be6e6023` | `R8-P2-05` |
| `scripts/build.sh` | `2979c8321626fe3f6168b1b770ab7bf25a85ad14e492ba430291034bc247e352` | `R8-P2-02`, `R8-P2-05` |
| `tests/common/test_build_contract.py` | `4226a8206b5bc3a7b5ede41bd86291162688fb5cb6e15c3e5aa0e58a63314622` | `R8-P2-02`, `R8-P2-05` |
| `tests/fixed/unit/test_rms_cold_counts.c` | `e280eb5ce3a96099cc5b6e2a354bc26eaa5ea2ff686f80807adf02494ef95b47` | `R8-P2-02` |
| `tests/fixed/integration/test_fixed_read_kv_call.c` | `e0ab8ff18b2ccefeb9ff18254b480fd14aab9d120a04250c6e78db6e2f199dcc` | `R8-P2-03` |
| `tests/fixed/integration/test_fixed_lifecycle.c` | `d822876d1f05e2e7ca07a5b97591f171649c3380909cdb164b7d422c8297457c` | `R8-P1-03` |
| `docs/fixed/review/R8_HANDOFF_20261220.md` | `7104fd3be4ea9c8529bf49eedf226194334009fc0552913246eedccad89272b4` | `R8-P2-04` |
| `docs/fixed/evidence/r7-followup-rms-max-stack-20261219.md` | `18b58bc4bb203001632d5386a362a1bd36487cbc35f5194324ac39dff7de226a` | `R8-P2-04` |

---

## 2. 第一阶段逐项交接（R8 §11 模板）

### 2.1 `R8-P2-01` — MAX/Base 与 MAX/MASK 隔离 2x ABBA 及四变体冻结

- **ID / 状态**：`R8-P2-01` / **CLOSED-CANDIDATE（工程候选通过；D=MAX/MASK 在 MAX 档胜出）**
- **精确源码快照与构建标志**：Phase 1 冻结快照（执行 Phase 2 代码修改前），显式构建四套无 profile 变体（`A-turbo-base`, `B-turbo-mask`, `C-max-base`, `D-max-mask`）及两套独立诊断变体（`diag-max-mask-rms`, `diag-max-mask-prod`）。`C` 与 `D` 唯一标志差异为 `+DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK +DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK`（均 `DECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX`）。
- **源码行号**：`src/fixed/dsp/fixed_prefill.c:9-24, 575-780`；`scripts/build.sh`（无新增逻辑改动）。
- **根因与影响范围**：R8 发现历史 `81.683 ms` 构建基于 `MAX/Base`（不含 RMS MASK），而 `91.217 ms` 基于 `TURBO/MASK`，存在版本组合风险，不可将 `1.238 ms` 直接从 `81.683 ms` 中扣除。
- **变更内容**：冻结 A/B/C/D 完整构建身份，在同输入同工作点下执行 C vs D 2x ABBA（`n=20/arm`）、288/288 张量逐字节比对、独立栈审计、独立诊断 Profile 及 `D` 的 `short`+`long` 正式 decode 采集。
- **测试命令与退出码**：
  - `python3 build/r8-phase1-20261220/run_phase1.py` -> exit `0`（构建 + 2x ABBA + 288/288 EXACT + 独立诊断 + formal decode PASS）
  - `python3 tools/common/summarize.py build/r8-phase1-20261220/decode-max-mask artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz build/r8-phase1-20261220/decode-max-mask-qnn-summary` -> exit `1`（预期：`build=FAIL` 因候选标志偏离正式路线；6/6 数值门禁 + `repeat.short/long` PASS）
- **原始路径与哈希（`RAW`）**：
  - `build/r8-phase1-20261220/abba-max-base-vs-mask.json`（SHA-256 `ea57fa1293d8f33e981fb0fe9aea946e4d455ff6a8b0a84236acf246fbf3e136`）
  - `build/r8-phase1-20261220/decode-max-mask-qnn-summary/verdict.tsv`（SHA-256 `4054a7fb993a988862a20ca94b0922ac30303b31d53b76f32fe179e9f8224261`）
  - `build/r8-phase1-20261220/decode-max-mask-qnn-summary/timing.tsv`（SHA-256 `308ec507921a92a21a3e118b205d373885fcbf107586b52fb8a3aab7c3b74838`）
- **目标代码差异计数（`REPLAY` `readelf -s` 函数符号大小对比）**：
  - `C-max-base` vs `D-max-mask`：函数总数 `187 -> 187`，大小变化 `6` 个函数：`fixed_prefill_rms_part`（`2644->2692`）、`rms_fallback_32`（`264->284`）、`rms_exact_root`（`324->320`）、`fixed_prefill_run`（`4208->4216`）、`fixed_prefill_proj_pipeline_worker`（`348->356`）、`project_soa_blocks_direct_range`（`1552->1560`）。
- **栈审计（`REPLAY`）**：
  - `C-max-base`：Main `5960/8192 B`（余量 `2232 B`），Worker `3304/4096 B`（余量 `792 B`），`linked_image_status=PASS`，`runtime_stack_status=UNVERIFIED`。
  - `D-max-mask`：Main `5960/8192 B`（余量 `2232 B`），Worker **`3240/4096 B`**（余量 `856 B`，较 C 降 64 B），`linked_image_status=PASS`，`runtime_stack_status=UNVERIFIED`。
  - `diag-max-mask-prod`：Main `6520/8192 B`，Worker `3240/4096 B`；`diag-max-mask-rms`：Main `7024/8192 B`，Worker `3240/4096 B`；所有 `--strict-external` 均返回 exit `2`（未知外部符号）。
- **同工作点 ABBA 原始样本（`RAW`，n=20/arm，288/288 张量 EXACT）**：
  - T512 `C (MAX/Base)`：`[83.195052, 82.605833, 79.517917, 81.562031, 82.470260, 81.704114, 82.272240, 81.719115, 82.426197, 81.924739, 82.695573, 82.078594, 82.353385, 82.653437, 81.000677, 79.958125, 81.192448, 80.823333, 81.408437, 81.552917]` -> min `79.518`, **p50 `81.822`**, p95 `82.696`, max `83.195 ms`
  - T512 `D (MAX/MASK)`：`[82.394010, 81.513697, 81.094374, 80.812083, 80.821719, 79.537083, 80.254115, 81.405886, 80.867031, 80.040052, 81.042135, 79.699063, 80.357709, 80.042916, 81.228437, 79.700937, 81.750677, 81.446563, 80.992709, 80.602083]` -> min `79.537`, **p50 `80.844`**, p95 `81.751`, max `82.394 ms`（**`-0.978 ms / -1.195%`**，`B<A 323/400`）
  - T1 `C (MAX/Base)`：`[6.378959, 6.395416, 6.150990, 6.351875, 7.163333, 6.604427, 6.422969, 6.364479, 6.607708, 6.492813, 6.421614, 6.535417, 6.589583, 7.191927, 6.734375, 5.709323, 6.199739, 6.597916, 6.256927, 6.609896]` -> p50 `6.458`, p95 `7.163`, max `7.192 ms`
  - T1 `D (MAX/MASK)`：`[6.847864, 7.192917, 6.352864, 6.508125, 6.747344, 6.224948, 6.135417, 6.484635, 6.772188, 7.209583, 6.183281, 6.039270, 6.389375, 6.719166, 6.806771, 6.645052, 6.822344, 6.950261, 6.726979, 7.166510]` -> p50 `6.723`, p95 `7.193`, max `7.210 ms`（`+0.265 ms`, `142/400`）
  - 独立诊断 Profile（`diag-max-mask-prod`，独立字段 p50，不相加）：`PREP 10.384`, `PROJECT 22.118`, `QKV_BIAS_WORK 21.447`, `ROPE_WORK 0.623`, `PROJ_WEIGHT_COPY 9.655`, `PROJ_ACT_PACK 3.389`, `PROJ_HMX_MM 4.728`, `PROJ_READBACK 1.562`, `PROJ_MERGE 1.607`, `SWIGLU 12.040`, `QK_WORK 7.150`, `SOFTMAX_WORK 6.443`, `AV_WORK 3.803`, `COMMIT 2.772 ms`；`diag-max-mask-rms` 确认 `1024/1024` 行命中 `exact_roots`，`empty_helpers=0`，`inspected_lanes == fallback_lanes`（`23777` RMS1 / `18635` RMS2）。
- **剩余阻塞**：正式发布仍受 `R8-P1-01/02/03` 阻塞；`D` 进一步由 Phase 2 的 `win-max` 迭代超越。
- **回退方式**：不启用 `RMS_SPLIT_FALLBACK` / `RMS_MASK_FALLBACK` 构建开关即可精确回退至 `C-max-base`。

---

### 2.2 `R8-P2-04` — TSan 状态冲突修正、P95 统计口径统一与原始证据补齐

- **ID / 状态**：`R8-P2-04` / **CLOSED（文档冲突已修正，P95 全量独立复算，Clang 9 Host TSan 已在本轮原始复跑通过）**
- **精确源码快照与构建标志**：`docs/fixed/review/R8_HANDOFF_20261220.md`、`docs/fixed/evidence/r7-followup-rms-max-stack-20261219.md`；TSan 入口 `bash tests/fixed/integration/test_fixed_tsan.sh`（Clang 9 `-fsanitize=thread`，Host 分支，HMX/HAP 为 test double）。
- **源码行号**：`docs/fixed/review/R8_HANDOFF_20261220.md` §4 item 4；`docs/fixed/evidence/r7-followup-rms-max-stack-20261219.md` §二 MAX 表格与 TSan 说明。
- **根因与影响范围**：此前 `R8_HANDOFF_20261220.md` 仍记录 TSan 因 GCC `libtsan_preinit.o` 为 NOT RUN，与 `r7-followup-tsan-20261219.md` 的 Clang 9 PASS 冲突；且 `r7-followup-rms-max-stack-20261219.md` §二将 MAX 组 `max`（`95.082 / 83.122 / 7.638 / 8.800`）误列为 `p95`。
- **变更内容**：
  1. 独立从 `build/r7-followup-20261219/` 原始 `steps.tsv` 复算全部 4 组 R8 实验 nearest-rank P95（`build/r8-phase1-20261220/r8-recomputed-p95.json`），与 `SM8550_W8A16_CODE_REVIEW_R8.md §2` 小数点后 6 位完全一致。
  2. 修正 `r7-followup-rms-max-stack-20261219.md` §二 MAX 组 P95 为 `94.581 / 82.966 / 7.491 / 6.775 ms`（保留历史归档压缩包不可变，显式标注 `R8-P2-04` 修正说明与 nearest-rank 方法）。
  3. 统一两份文档 TSan 口径：**Clang 9 Host TSan PASS（Host-only，HMX/HAP 为 test double，非 QuRT/HMX 硬件证明）；GCC 9 直接链接 BLOCKED（缺 `libtsan_preinit.o`）**。
  4. 本轮在最终代码上重新执行完整 `test_fixed_tsan.sh` 与 `test_fixed_tsan_entry.py` 并保留原始日志。
- **测试命令与退出码（`REPLAY`）**：
  - `TSAN_OUT=build/r8-final-gates-20261220/tsan-final bash tests/fixed/integration/test_fixed_tsan.sh` -> exit `0`（PASS：positive race、mutex control、pipeline 128/256/512、4 组 lifecycle）
  - `python3 -m unittest tests.fixed.unit.test_fixed_tsan_entry` -> exit `0`（5/5 PASS）
  - `python3 tools/common/check_repository.py` -> exit `0`（PASS）
  - `python3 -m unittest tests.common.test_build_contract tests.common.test_repository_layout tests.common.unit.test_stack_audit tests.common.unit.test_verify_bundle` -> exit `0`（70/70 PASS）
- **原始路径与哈希（`RAW`）**：
  - `build/r8-phase1-20261220/r8-recomputed-p95.json`（SHA-256 `c407f27c5b67585c93b26b68066859ed5397c0bbda60484f1889166ea275017e`）
  - `build/r8-final-gates-20261220/tsan-final.log`（SHA-256 `9e0177d91df497508ed66fc04931df09aa72915cc51b375da405e4c53450f6f9`）
  - `build/r8-final-gates-20261220/tsan-final/exit-status.txt`（内容 `0`，SHA-256 `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`）
- **目标代码差异计数 / 栈审计 / ABBA**：`N/A`（文档、统计复算与 Host TSan 验证）。
- **剩余阻塞**：Host Clang 9 TSan 不等同于真机 QuRT/HMX 并发证明；真机多线程硬件竞争仍需由 `R8-P1-03` 覆盖。
- **回退方式**：`git checkout -- docs/fixed/review/R8_HANDOFF_20261220.md docs/fixed/evidence/r7-followup-rms-max-stack-20261219.md`。

---

### 2.3 `R8-P1-01` — 正式发布配置门禁、数值验证与 Dynamic 路线隔离

- **ID / 状态**：`R8-P1-01` / **BLOCKED（生产发布门禁继续诚实保持 BLOCKED；候选工程数值门禁与 Dynamic 隔离均 PASS）**
- **精确源码快照与构建标志**：最终候选工作区 `win-max`（`MAX + MASK + QKVO_VTCM + ACT_PARALLEL`）及默认 `dynamic_a16_v1` 构建 `build/r8-final-gates-20261220/dynamic-after`。
- **源码行号**：`tools/common/summarize.py` 与 `contracts/fixed/qnn_aligned_acceptance.json` **未做任何修改**（严禁放宽数值阈值或正式构建门禁）。
- **根因与影响范围**：`summarize.py` 要求正式验收版本使用经授权并提交的干净 `HEAD` 与固定路线默认标志，且需 17 个 QNN HTP 节点真实设备张量 dump 才能建立节点级对齐结论。
- **变更内容**：在 `D-max-mask` 与最终 `win-max` 上分别执行完整 `short`+`long` 正式 decode 采集与只读 `summarize.py` 判定；执行最终 `dynamic_a16_v1` 路线隔离验证（对比 `build/r7-followup-20261219/dynamic-before`）。
- **测试命令与退出码（`REPLAY` / `RAW`）**：
  - `python3 tools/common/run_device.py ...`（`win-max` `short`+`long` formal） -> exit `0`（PASS）
  - `python3 tools/common/summarize.py build/r8-final-gates-20261220/decode-win-max artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz build/r8-final-gates-20261220/decode-win-max-qnn-summary` -> exit `1`（正式门禁未放宽）：
    - `collection=PASS`, `bundle=PASS`, `device=PASS`, `inputs=PASS`, `environment=PASS`, `repeat.short=PASS (reps=6 identical bytes)`, `repeat.long=PASS (reps=6 identical bytes)`
    - 6/6 数值门禁 **PASS**（0 行超限，且与 `D-max-mask` 及历史 `mask` 逐数字完全一致）：
      - `short.hidden_out`: `relative_l2=0.00497226`, `median=0.000470331`, `max_abs=0.0138912`, `rows=0`（限值 `<=0.01 / <=0.001 / <=0.03`）
      - `short.k_out`: `relative_l2=0.000130202`, `median=8.4009e-05`, `max_abs=0.00083907`, `rows=0`（限值 `<=0.0005 / <=0.002`）
      - `short.v_out`: `relative_l2=0.000217757`, `median=7.88399e-05`, `max_abs=0.000407807`, `rows=0`（限值 `<=0.0005 / <=0.002`）
      - `long.hidden_out`: `relative_l2=0.00153943`, `median=0.000429486`, `max_abs=0.0044474`, `rows=0`
      - `long.k_out`: `relative_l2=9.08274e-05`, `median=5.28446e-05`, `max_abs=0.000960928`, `rows=0`
      - `long.v_out`: `relative_l2=0.000195677`, `median=5.31943e-05`, `max_abs=0.000340762`, `rows=0`
    - `build=FAIL (build flags differ from the route)` -> `acceptance=FAIL`
    - `decode-win-max` 耗时（`timing.tsv`，`reps=5`）：`short p50=3194.666 ms`（`min 3159.655 / max 3203.042`），`long p50=2252.897 ms`（`min 2207.571 / max 2325.047`）。
  - Dynamic 路线隔离（`build/r8-final-gates-20261220/dynamic-isolation.json`）：**PASS**，`114/114` 函数归一化反汇编逐条指令一致，`9/9` ALLOC ELF section 大小与类型完全一致（`before_skel_sha256=d8ef4be6...`, `after_skel_sha256=bc8c2257...`，二进制 SHA 差异仅来自构建路径/非分配元数据段）。
- **原始路径与哈希（`RAW`）**：
  - `build/r8-final-gates-20261220/decode-win-max-qnn-summary/verdict.tsv`（SHA-256 `4054a7fb993a988862a20ca94b0922ac30303b31d53b76f32fe179e9f8224261`）
  - `build/r8-final-gates-20261220/decode-win-max-qnn-summary/timing.tsv`（SHA-256 `1a28885786ef3739dc16dd91cba9e7c6fa96acbdda8a14c1c56dfe741617371f`）
  - `build/r8-final-gates-20261220/dynamic-isolation.json`（SHA-256 `9274d1cf8434379b9b05ee2a5d46ec5bb286637e3c2913e4c01262bee5956178`）
- **剩余阻塞（生产发布必需）**：
  1. 需经授权将最终选定候选配置合入正式路线、建立干净发布 commit 并重新构建与全量复测。
  2. 缺少 17 个 QNN HTP 内部节点真实设备张量 dump 与节点编码映射 manifest（`UNVERIFIED`；严禁宣称 QNN bit-exact）。
- **回退方式**：所有新宏均为显式 opt-in，未修改默认路线与 `summarize.py` 门禁。

---

### 2.4 `R8-P1-02` — 栈安全门禁审计

- **ID / 状态**：`R8-P1-02` / **BLOCKED（静态 linked-image 子合计全部 PASS 且 `win-max` 主栈下降 128 B，但包含外部 libc/libm/HAP 调用帧的真实运行时栈高水位在 unsigned PD 下仍为 `UNVERIFIED / BLOCKED`）**
- **精确源码快照与构建标志**：覆盖所有 11 个目标构建（含 `C-max-base`, `D-max-mask`, `cand-exact-once`, `cand-qkvo-vtcm`, `cand-qkvo-actpar`, `win-turbo`, `win-max` 及各诊断构建），项目预算严格维持 **Main `8192 B` / Worker `4096 B`**（绝不放宽）。
- **源码行号**：`tools/common/stack_audit.py` 未修改；`src/fixed/dsp/fixed_prefill_hmx.c` + `fixed_prefill.c` 的 `PROJ_ACT_PARALLEL` 重构意外将主线程最深静态栈从 `5960 B` 降至 **`5832 B`**（余量由 `2232 B` 增至 `2360 B`）。
- **栈审计汇总（`REPLAY`，`tools/common/stack_audit.py`）**：

| 变体 | Main 静态子合计 / 8192 B | Main 静态余量 | Main 最深调用链终端外部符号 | Worker 静态子合计 / 4096 B | Worker 静态余量 | Worker 最深调用链终端外部符号 | `--strict-external` | `runtime_stack_status` |
|---|---:|---:|---|---:|---:|---|---|---|
| `A-turbo-base` / `C-max-base` | `5960` | `2232` | `av_backend -> hexkl_micro_hmx_rm_to_wh_i8 -> _HAP_debug_v2 -> vsnprintf` | `3304` | `792` | `fixed_prefill_rms_part -> fixed_rmsnorm -> sqrt` | exit `2` | `UNVERIFIED` |
| `B-turbo-mask` / `D-max-mask` / `cand-exact-once` / `cand-qkvo-vtcm` | `5960` | `2232` | 同上 | `3240` | `856` | `fixed_prefill_rope_part -> rope_rows -> rope_rows_hvx -> rope_mul_hvx_32 -> node_code -> floor` | exit `2` | `UNVERIFIED` |
| `cand-qkvo-actpar` / `win-turbo` / **`win-max`** | **`5832`** | **`2360`** | `fixed_prefill_hmx_qk_score_pipelined -> hmx_qk_impl -> qk_backend -> hexkl_micro_hmx_rm_to_wh_i8 -> _HAP_debug_v2 -> vsnprintf` | **`3240`** | **`856`** | 同上（RoPE -> `floor`） | exit `2` | `UNVERIFIED` |
| `diag-max-mask-prod`（仅诊断） | `6520` | `1672` | `av_backend -> ... -> vsnprintf` | `3240` | `856` | 同上 | exit `2` | `UNVERIFIED` |
| `diag-max-mask-rms`（仅诊断） | `7024` | `1168` | `av_backend -> ... -> vsnprintf` | `3240` | `856` | 同上 | exit `2` | `UNVERIFIED` |

- **运行时栈观测（`RAW`）**：`clocks-winning.json` 报告 `qurt_thread_attr_get` `attr_rc=0`, `attr_stack_size=16384`（仅为配置栈容量，非实际运行高水位，不构成放宽 `8192/4096 B` 预算的依据）；unsigned PD 下 `qurt_thread_context_get_stack_*` 仍返回 `-1`（`BLOCKED`）。
- **剩余阻塞**：需 SDK 支持的每线程运行时栈高水位测量或经验证的外部符号（`vsnprintf`/`sqrt`/`floor`/`HAP_*`/`qurt_*`）栈上界证明，方可解除生产栈安全门禁；严禁通过写活栈或访问未公开地址绕过。
- **回退方式**：无栈预算更改；代码回退同 `R8-P2-05`。

---

### 2.5 `R8-P1-03` — Session 恢复、Owner 绑定清理与 Close/Release 语义

- **ID / 状态**：`R8-P1-03` / **PARTIAL（源码缺陷关闭、Host/V73 sim 生命周期测试全 PASS；真机多 Session 并发/负向 HAP 压测仍待生产前补齐）**
- **精确源码快照与构建标志**：`src/fixed/rpc/service_fixed.c`, `src/fixed/host/fixed_call.h`, `tests/fixed/integration/test_fixed_lifecycle.c`。
- **源码行号**：
  - `src/fixed/rpc/service_fixed.c:286-294`
  - `src/fixed/host/fixed_call.h:22-41, 72-73`
- **根因与影响范围**：
  1. `qcs_decoder_block_load` 在设置 `s->owner_thread` / `s->owner_bound = 1` 后，若 `fixed_block_create` 失败（未持有 `s->block` 且无活跃或清理失败的 `vote_state`），此前未清除 `owner_bound`，导致空 session 被永久锁死在失败线程。
  2. `decoder_block_fixed_close_call` 未提供可重试 release 且区分 `release_rc`/`release_status`/`close_rc` 歧义的客户端恢复接口；`decoder_block_fixed_batch_call` 未在头文件显式声明未知传输结果（`*transport != 0`）下的远程状态未知与 poison/reopen/reload 契约。
- **变更内容**：
  1. `service_fixed.c:287-294`：加载失败且 `!s->block` 且 `vote_state == VOTE_NONE` 时显式清零 `s->owner_bound = 0; s->owner_thread = 0;`；若存在未清理的 `block` 或 `vote_state != VOTE_NONE`，仍保留 owner 绑定确保清理安全。
  2. `fixed_call.h:22-41`：新增 `decoder_block_fixed_close_retry_call(handle, max_attempts, &release_rc, &release_status, &close_rc)`，对可重试 release 失败保持句柄存活并显式分离 release 与 raw close 状态；在 `fixed_call.h:72-73` 明确文档化 unknown-transport poison/reopen/reload 契约。
  3. 扩展 `tests/fixed/integration/test_fixed_lifecycle.c` 覆盖 failed-load 后跨线程 reload 与 `close_retry_call` 恢复场景。
- **测试命令与退出码（`REPLAY`）**：
  - `bash tests/fixed/integration/test_fixed_lifecycle.sh` -> exit `0`（4/4 PASS）
  - `bash tests/fixed/integration/test_fixed_service.sh` -> exit `0`（Host + V73 sim PASS）
  - `python3 -m unittest tests/fixed/probes/rpc_lifecycle/test_probe.py` -> exit `0`（23/23 PASS）
- **目标代码差异计数**：`qcs_decoder_block_load` 符号大小 `496 -> 532 B`（`+36 B`）。
- **剩余阻塞（生产发布前）**：真机独立多 loaded session 电源仲裁、负向 HAP 路径（SDK 支持或 mock 注入）、进程异常退出与反复 release 真机压测仍需补齐。
- **回退方式**：回退 `service_fixed.c:287-294`、`fixed_call.h:22-41,72-73` 与对应单测即可。

---

### 2.6 `R8-P2-03` — Host Staging Alias / 重叠缓冲区防护契约

- **ID / 状态**：`R8-P2-03` / **CLOSED-CANDIDATE（已实现溢出安全区间重叠校验并通过回归单测）**
- **精确源码快照与构建标志**：`src/fixed/host/fixed_call.h`, `tests/fixed/integration/test_fixed_read_kv_call.c`。
- **源码行号**：`src/fixed/host/fixed_call.h:43-48, 58, 86-88`。
- **根因与影响范围**：此前 `decoder_block_fixed_read_kv_call` 与 `decoder_block_fixed_batch_call` 隐式假设调用方 `key`/`value` 及 `stage`/`output`/`input` 互不重叠；若复用 API 时调用方传入 `stage == output`，`memset(stage, 0xff, output_bytes)` 会在 RPC 前破坏调用方输出。
- **变更内容**：新增溢出安全辅助函数 `decoder_block_ranges_overlap`，在 `read_kv_call`（拒绝 `key`/`value` 重叠，返回 `AEE_EBADPARM`）及 `batch_call`（在 `memset(stage, 0xff, ...)` 前拒绝 `stage`/`output`/`input` 任意重叠，返回 `0`）中强制校验，保留完整事务提交拷贝语义（不移除 staging）。扩展 `test_fixed_read_kv_call.c` 覆盖所有 alias / partial overlap 边界。
- **测试命令与退出码（`REPLAY`）**：
  - `gcc -std=c11 -O1 -g -Wall -Wextra -Werror -Isrc/common -Isrc/fixed/host -Ibuild/r8-phase2-sustained-20261220/win-max -isystem /mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0/incs -isystem /mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0/incs/stddef tests/fixed/integration/test_fixed_read_kv_call.c -o build/r8-final-gates-20261220/test_fixed_read_kv_call && ./build/r8-final-gates-20261220/test_fixed_read_kv_call` -> exit `0`（`FIXED_READ_KV_TRANSACTION PASS`）
- **目标代码差异计数 / 栈审计 / ABBA**：Host 头文件改动，DSP 目标二进制零变化（`N/A`）。
- **剩余阻塞**：无。
- **回退方式**：回退 `src/fixed/host/fixed_call.h:43-48,58,86-88` 与 `test_fixed_read_kv_call.c`。

---

## 3. 第二阶段逐项交接（R8 §11 模板）

### 3.1 `R8-P2-02` — RMS Exact Root Once 隔离实验

- **ID / 状态**：`R8-P2-02` / **DEFER / DO NOT PROMOTE（隔离实现与实测完成，未观察到收益，保留 `RMS_HVX_SUM`；独立 opt-in 宏与 V73 仿真测试予以保留）**
- **精确源码快照与构建标志**：新增显式 opt-in 宏 `DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE`（`scripts/build.sh` `--t512-rms-exact-root-once`），编译期强制与 `DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM` 互斥，且要求 `RMS_SPLIT_FALLBACK + RMS_MASK_FALLBACK + RMS_OPT + RMS_DYNAMIC_GUARD + RMS_HVX`。
- **源码行号**：`src/fixed/dsp/fixed_prefill.c:9-24, 616-617`；`scripts/build.sh`；`tests/common/test_build_contract.py`；`tests/fixed/unit/test_rms_cold_counts.c`。
- **根因与假设**：R8 诊断表明模型分布下 1024/1024 行均触发懒求 `rms_exact_root`，假设去掉前置 HVX 整数平方和并每行直接求一次 binary64 精确根可省去重复归约，同时完全保留独立 Scalar Oracle、Dynamic Guard 与 Mask Fallback。
- **变更内容**：在 `fixed_prefill.c:616-617` 增加 `#elif defined(DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE)` 分支直接调用 `rms_exact_root(r, x)`，其余归一化、guard 与 mask fallback 保持逐位一致；未修改任何阈值或误差预算。
- **测试命令与退出码（`REPLAY` / `RAW`）**：
  - V73 模拟器全套（`build/r8-phase2-rms-20261220/run_rms_exact_once.py`）：**7/7 PASS**（`counts-0/1`, `guard-0/1`, `domain-0/1` 全部 PASS，R6 `mutation` 故意变异检测捕获 `actual=58631 expected=58632` PASS）。
  - 同工作点真机 2x ABBA（`MAX/MASK+HVX_SUM` vs `MAX/MASK+EXACT_ROOT_ONCE`）：exit `0`，360/360 张量 EXACT。
- **原始路径与哈希（`RAW`）**：
  - `build/r8-phase2-rms-20261220/abba-rms-exact-once.json`（SHA-256 `87b31bacbd73665e70981d51035e044f0340ad2f1a0377ed655f714a7acaa1fd`）
- **目标代码差异计数（`REPLAY` `readelf -s`）**：
  - `D-max-mask` vs `cand-exact-once`：`187 -> 187` 函数，4 个符号大小变化，其中 `fixed_prefill_rms_part` 缩减 `608 B`（`2692 -> 2084 B`）。
- **栈审计（`REPLAY`）**：Main `5960/8192 B`，Worker `3240/4096 B`（与 `D-max-mask` 持平），`linked_image_status=PASS`，`runtime_stack_status=UNVERIFIED`。
- **同工作点 ABBA 原始样本（`RAW`，n=20/arm，360/360 EXACT）**：
  - T512 `A (MAX/MASK+SUM)`：`[81.228802, 81.414479, 81.418958, 77.563281, 80.993541, 78.558490, 79.582864, 79.849687, 80.350834, 80.543334, 81.374844, 80.373021, 80.599688, 79.533646, 80.758021, 82.306406, 81.312292, 81.010677, 81.477761, 80.343490]` -> min `77.563`, **p50 `80.679`**, p95 `81.478`, max `82.306 ms`
  - T512 `B (EXACT_ROOT_ONCE)`：`[79.444166, 80.427552, 81.316719, 80.981771, 80.903906, 81.101614, 80.642239, 80.884010, 80.958020, 80.694584, 81.010834, 79.625886, 80.462135, 80.826041, 80.653125, 81.450989, 80.865365, 80.921875, 80.320156, 80.461719]` -> min `79.444`, **p50 `80.846`**, p95 `81.317`, max `81.451 ms`（**`+0.167 ms / +0.207%`**，`B<A 199/400`）
  - T1 `A`：`p50 6.424` (`min 5.931 / p95 6.922 / max 7.168`) vs `B`：`p50 6.467` (`min 6.129 / p95 7.369 / max 7.559`, `+0.043 ms`, `174/400`)
  - 独立诊断（`diag-exact-once`）：`exact_roots=512/512`, `whole_rows=0`, `fallback_lanes=23777/18635`, `worker_sum_ms=21.728/20.868 ms`, `PREP p50=10.068 ms`。结论：1478.4 MHz Q6 下 14 次迭代 HVX 整数平方和仅约 0.1–0.2 ms wall，无法抵消前置标量 binary64 归约的缓存/流水线顺序扰动，且 `HVX_SUM` 对全安全行保留了 `exact_roots=0` 快路径，故**不晋级**。
- **剩余阻塞**：无；继续保留默认 `RMS_HVX_SUM`。
- **回退方式**：默认不开启 `--t512-rms-exact-root-once` 即完全走原路径。

---

### 3.2 `R8-P2-05` — Projection Weight Copy 与 HMX Producer 数据流优化

- **ID / 状态**：`R8-P2-05` / **CLOSED-CANDIDATE（5A `PROJ_QKVO_VTCM` 与 5C `PROJ_ACT_PARALLEL` 双双 RETAIN；5B `PROJ_WEIGHT_PINGPONG` 实测回退已 REJECT & REVERT；合计 T512 p50 较 `MAX/MASK` 下降 `~6.9–7.1 ms` 至 `73.751 ms` ABBA / `73.645 ms` sustained）**
- **硬约束遵守**：完整保留 `COPY4`、`CHUNK256`、`FFN_GROUP=4` 及 4-worker 流水线；未重复实施 `GROUP8`、`CHUNK512`、`full l2fetch`、单线程 `tile fusion` 等历史淘汰方案；SDK 6.6.0.0 核实结论（`OBSERVED / BLOCKED`）：`docs/software/ipc/rpc.html` 明确 unsigned PD 不支持 UBWCDMA，且 SDK 未提供公开 User DMA 描述符头文件（`qurt_user_dma.h` 仅声明 `qurt_user_dma_dmsyncht`），因此未编造未公开 DMA 接口。
- **精确源码快照与构建标志**（均显式 opt-in）：
  - **5A（RETAIN）**：`-DDECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM`（`scripts/build.sh` `--t512-proj-qkvo-vtcm`）
  - **5C（RETAIN）**：`-DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL`（`scripts/build.sh` `--t512-proj-act-parallel`，依赖 `PROJ_PIPELINE + PARALLEL_ROWS`）
  - **5B（REJECTED & REVERTED）**：`DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_PINGPONG` 已从全部源码、构建脚本与测试中干净移除，仅保留 `build/r8-phase2-proj-20261220/abba-qkvo-pingpong.json` 原始证物。
- **源码行号**：
  - 5A：`src/fixed/dsp/fixed_prefill_hmx.c:80-82, 103-113, 1003-1008, 1213-1223`（`plan_hmx_vtcm` 与 `fixed_prefill_hmx_create` 将静态 packed `Q/K/V/O` 权重 `1,835,008 B = 1.75 MiB` 一次性驻留于 VTCM，总 VTCM 占用 `4,499,456 B = 4.29 MiB / 8 MiB`，每次 T512 消除 `14.68 MB` 即 `35.95%` 的权重 DDR->VTCM 拷贝、`512/1176` tiles，零 L2 污染、零额外同步）。
  - 5C：`src/fixed/dsp/fixed_prefill_hmx.c:813-815, 1047-1076, 1158-1160, 1250-1319, 1348-1354`，`src/fixed/dsp/fixed_prefill.c:1050-1052`，`src/fixed/dsp/fixed_project.c:179-183`，`src/fixed/dsp/fixed_project.h`，`src/fixed/dsp/fixed_prefill_hmx.h`，`src/fixed/dsp/fixed_prefill_kernels.h`（在 `fixed_pool_bg_begin` 之前利用全部 4 个空闲 worker 并行执行 `load_activation_rows`：`FFN_GROUP=4` 写入 4 个互不相交的 64-row VTCM 槽位，64-row 投影按 4×16 行对齐切片写入互不相交区域；零额外 VTCM，不抢占 requant worker，且 `rows % (4 * WORKERS) != 0` 自动安全退回串行 `load_activation`）。
- **测试命令与退出码（`REPLAY` / `RAW`）**：
  - `bash tests/fixed/unit/test_fixed_prefill.sh` -> exit `0`（PASS）
  - `bash tests/fixed/unit/test_fixed_prefill_pipeline.sh {128,256,512}` -> exit `0`（Host + QuRT V73 模拟器并发与故障注入矩阵全部 PASS）
  - `python3 -m unittest tests.common.test_build_contract` -> exit `0`（PASS）
  - 3 组真机 2x ABBA（5A、5B、5C）均完成 324/324 张量 EXACT 验证。
- **原始路径与哈希（`RAW`）**：
  - 5A：`build/r8-phase2-proj-20261220/abba-qkvo-vtcm.json`（SHA-256 `a7bcbb32333bd112e82917a596c710198f2a92a1d3e050938bc3a2b9bcbe5297`）
  - 5B（淘汰）：`build/r8-phase2-proj-20261220/abba-qkvo-pingpong.json`（SHA-256 `9c85fc72726840b11f75282ef1720b942dd662413353a66305ae98e55456bd1a`）
  - 5C：`build/r8-phase2-proj-20261220/abba-qkvo-actpar.json`（SHA-256 `b5624eba0d90358d26cd84fbe411319355ea8d48fdc0c363c0aec1c328655fdf`）
- **目标代码差异计数（`REPLAY` `readelf -s`）**：
  - `D-max-mask` vs `cand-qkvo-vtcm`（5A）：`187 -> 188` 函数，8 个符号大小变化（新增 `plan_hmx_vtcm` 196 B；更新 `fixed_prefill_hmx_create`, `fixed_prefill_hmx_project_blocks`, `fixed_prefill_hmx_project_blocks_stream` 等）。
  - `cand-qkvo-vtcm` vs `cand-qkvo-actpar`（5C）：`188 -> 191` 函数，15 个符号大小变化（`load_activation` 替换为 `load_activation_rows` 400 B，新增 `fixed_prefill_hmx_act_pack_part` 148 B、`fixed_prefill_hmx_pack_activation_parallel` 332 B，更新 `project`, `run_part`, `fixed_prefill_run` `4216->3356 B` 等）。
- **栈审计（`REPLAY`）**：
  - 5A `cand-qkvo-vtcm`：Main `5960/8192 B`，Worker `3240/4096 B`（`linked_image_status=PASS`, `runtime_stack_status=UNVERIFIED`）。
  - 5C `cand-qkvo-actpar` / `win-max`：Main **`5832/8192 B`**（余量 `2360 B`，较 D 降 128 B），Worker **`3240/4096 B`**（余量 `856 B`），`linked_image_status=PASS`，`runtime_stack_status=UNVERIFIED`。
- **同工作点 ABBA 原始样本（`RAW`，n=20/arm，324/324 EXACT）**：
  - **5A (`MAX/MASK` vs `+PROJ_QKVO_VTCM`) — RETAIN**：
    - T512 `A`：`[81.709479, 79.751094, 80.588854, 80.752604, 80.487969, 81.129167, 79.623489, 80.688177, 80.811354, 79.525677, 78.978125, 80.002969, 80.839844, 79.205990, 81.011562, 78.796198, 80.741354, 80.730157, 80.876146, 80.657708]` -> min `78.796`, **p50 `80.673`**, p95 `81.129`, max `81.709 ms`
    - T512 `B`：`[74.571875, 76.382969, 76.248386, 73.807709, 76.794427, 77.331875, 76.349739, 76.986458, 76.903073, 76.009740, 75.795313, 75.381875, 75.852291, 76.092761, 76.768177, 77.895260, 77.282761, 77.229322, 76.751875, 76.193646]` -> min `73.808`, **p50 `76.366`**, p95 `77.332`, max `77.895 ms`（**`-4.307 ms / -5.338%`**, **`B<A 400/400`** 零重叠）
    - T1：`A p50 6.380 (max 11.044)` -> `B p50 6.626 (max 7.534)`（`+0.246 ms`, `132/400`）
    - Producer 独立阶段 Profile（`diag-qkvo-vtcm`）：`PROJ_WEIGHT_COPY 9.655 -> 6.367 ms`，`QKV_BIAS_WORK 21.447 -> 18.027 ms`，`PROJECT 22.118 -> 18.805 ms`，`ROPE_WORK 0.744 ms`。
  - **5B (`5A` vs `+PROJ_WEIGHT_PINGPONG`) — REJECT & REVERT**：
    - T512 `A`：`[77.924167, 77.185573, 76.867760, 76.880365, 76.324583, 77.076407, 77.078438, 76.745729, 76.134792, 76.438385, 78.767968, 77.038750, 76.652448, 77.351250, 75.611875, 78.089843, 77.192865, 76.434375, 76.634948, 73.168750]` -> p50 `76.874 ms`
    - T512 `B`：`[88.544218, 88.308802, 88.088594, 88.293802, 88.286511, 89.673906, 88.546094, 89.888073, 87.518229, 88.089271, 88.529739, 88.256927, 89.024479, 89.012761, 88.523906, 89.739218, 89.286302, 89.094583, 89.202188, 87.973542]` -> p50 **`88.537 ms`**（**`+11.663 ms / +15.17%`**, `0/400`）
    - 根因定位（独立诊断）：虽将 `PROJ_WEIGHT_COPY` 压至 `0.574 ms`、`QKV_BIAS_WORK` 压至 `11.223 ms`，但抢占 1/3 后台 requant worker 且引发 HVX context 争用，导致 `ROPE_WORK` join 尾延迟由 `0.744 ms` 暴涨至 `19.278 ms`。结论：必须保留全部 3 个后台 requant worker，代码已干净回退。
  - **5C (`5A` vs `5A+PROJ_ACT_PARALLEL`) — RETAIN**：
    - T512 `A`：`[76.337500, 76.501927, 76.585208, 77.090677, 76.644948, 76.446823, 74.714323, 75.992552, 76.070572, 76.522448, 78.350052, 76.720416, 76.788125, 76.208958, 74.439739, 77.174688, 77.262604, 76.865000, 76.192343, 76.492344]` -> min `74.440`, **p50 `76.512`**, p95 `77.263`, max `78.350 ms`
    - T512 `B`：`[73.662761, 73.903594, 70.737031, 73.722865, 73.943281, 75.530833, 71.447136, 74.082240, 73.846407, 73.726198, 72.569115, 74.757552, 74.178125, 73.775938, 73.602500, 73.125365, 73.310938, 70.822917, 74.705677, 74.301198]` -> min `70.737`, **p50 `73.751`**, p95 `74.758`, max `75.531 ms`（**`-2.761 ms / -3.609%`**, **`B<A 395/400`**）
    - T1 `A`：`[6.512500, 6.556771, 6.565209, 6.330157, 6.649219, 6.143021, 6.846042, 6.879271, 6.363803, 6.350521, 6.651927, 6.482656, 6.226407, 6.730677, 6.116354, 6.750156, 6.624167, 6.982812, 6.396094, 6.345520]` -> p50 `6.535`
    - T1 `B`：`[6.609062, 6.435625, 6.206459, 6.283698, 6.335729, 6.570521, 6.185521, 7.014896, 6.412708, 6.571614, 7.127500, 6.939375, 6.865469, 6.218854, 6.327240, 6.399427, 6.324114, 6.090052, 6.721615, 6.746719]` -> p50 `6.424`（`-0.110 ms`, `213/400`）
    - Producer 独立阶段 Profile（`clocks-winning.json` `clock-win-max-run`）：`PROJ_ACT_PACK 3.327 -> 0.917 ms`（**3.63x**），`PROJ_WEIGHT_COPY 6.307 ms`，`PROJ_HMX_MM 4.653 ms`，`PROJ_READBACK 1.564 ms`，`PROJ_MERGE 1.620 ms`，`QKV_BIAS_WORK 15.553 ms`，`PROJECT 16.321 ms`，`ROPE_WORK 0.734 ms`，`PREP 10.159 ms`，`SWIGLU 11.885 ms`。
- **剩余阻塞**：FFN `GATE/UP/DOWN` 权重（`~13.07 MiB`）超过剩余 VTCM 容量，无公开 User DMA 情况下仍需 `PROJ_WEIGHT_COPY ~6.31 ms`；后续 70 ms 研发预算需另立独立假设（如 `R8-P2-06` SwiGLU `11.885 ms` / QK / Softmax / AV）。
- **回退方式**：不传 `--t512-proj-qkvo-vtcm` / `--t512-proj-act-parallel` 即精确回退。

---

### 3.3 持续运行温度、功耗、实际频率（`sysMonApp` + `pcycles/qtimer`）与 T1 尾延迟测试

- **ID / 状态**：Phase 2 Sustained Characterization / **PASS（温度、频率、持续稳定性与 T1 尾延迟已建立原始基线；独立 CDSP 动态功耗与 HMX 核频标为 `UNVERIFIED / BLOCKED`）**
- **实验协议**：在 `win-turbo`（TURBO 胜出）与 `win-max`（MAX 胜出）上各连续运行 10 个 formal burst（每 burst 1 warmup + 5 measured，单臂 `n=50` T512 + `n=50` T1，臂间冷却 30 s；全部 **720/720 张量 EXACT**），每个 burst 采样 `thermal_zone`（NSP0–3、DDR、CPUSS、PM8550）与 `power_supply`（battery/usb）；单独运行 `sysMonApp` + `RUNTIME_DIAGNOSTICS` 窗口采集实际时钟与带宽。
- **原始路径与哈希（`RAW`）**：
  - `build/r8-phase2-sustained-20261220/sustained-win-turbo.json`（SHA-256 `983794aa8530b2871fa0c230a1bcc1c244d85cd8149ac96607ebf6e04b751385`）
  - `build/r8-phase2-sustained-20261220/sustained-win-max.json`（SHA-256 `be4092b24bbb9d315be130a0f750d510700f0711db07356277d784183ab3e045`）
  - `build/r8-phase2-sustained-20261220/clocks-winning.json`（SHA-256 `6a6932d148bdaa92ec5fad4bcf08d8be00956b9550905287c51bf416bdf48d32`）

| 指标（`RAW`） | `win-turbo`（TURBO+MASK+QKVO+ACTPAR） | `win-max`（MAX+MASK+QKVO+ACTPAR） |
|---|---|---|
| T512 延迟（n=50，nearest-rank） | min `79.590` / **p50 `82.078`** / p90 `83.322` / p95 `83.632` / p99 `84.750` / max `84.750 ms` | min `71.477` / **p50 `73.645`** / p90 `74.742` / p95 `75.243` / p99 `75.502` / max `75.502 ms` |
| T1 延迟与尾延迟（n=50，nearest-rank） | min `6.443` / **p50 `7.147`** / p90 `7.407` / p95 `7.464` / p99 `7.783` / max `7.783 ms` | min `5.850` / **p50 `6.684`** / p90 `7.041` / p95 `7.274` / p99 `10.856` / max `10.856 ms` |
| T1 异常尾点（`> 1.2x p50`） | `0` 个 | `1` 个（`burst 6, rep 4: 10.855937 ms`，伴随 `batt_current_uA` 跌落至 `2929 uA`） |
| 持续漂移（Burst 0 -> Burst 9 T512 p50） | `-0.996 ms`（无热降频退化） | `-1.051 ms`（无热降频退化） |
| 温度（NSP max / DDR） | NSP `33.7 -> peak 34.8 °C`；DDR `33.7 -> peak 35.2 °C` | NSP `34.4 -> peak 35.2 °C`；DDR `33.7 -> peak 35.2 °C` |
| `sysMon` QDSP6 实测频率 / `pcycles/qtimer` | `1401.6 MHz`（min/mean/max 一致，393 samples）；`pcycles/qtimer = 1401.600 MHz` | `1478.4 MHz`（min/mean/max 一致，353 samples）；`pcycles/qtimer = 1478.400 MHz` |
| `sysMon` Measured BIMC | mean `2440.37 MHz`（min `547.35` / max `3194.89 MHz`） | `4237.29 MHz`（min/mean/max 一致） |
| `sysMon` AXI 带宽（RD / WR mean） | `1107.51 / 885.18 MB/s`（max `3655.97 / 2841.29`） | `1232.01 / 983.40 MB/s`（max `4376.64 / 3230.19`） |
| `sysMon` Thermal Q6 Throttle / DCVS | `0.0 MHz` / `dcvs=0` | `0.0 MHz` / `dcvs=0` |
| HMX 核频查询（`hmx_rc`） | `-3`（**UNVERIFIED**；不得宣称全系统锁频） | `-3`（**UNVERIFIED**；不得宣称全系统锁频） |
| 功耗遥测（USB 连接开发板） | `battery/power_now` 恒定 `82,820,758 uW`（静态寄存器读数），`current_now` 波动 `6.96–34.79 mA`；**独立 CDSP 动态功耗 UNVERIFIED / BLOCKED** | `battery/power_now` 恒定 `82,820,758 uW`（静态寄存器读数），`current_now` 波动 `2.93–45.05 mA`；**独立 CDSP 动态功耗 UNVERIFIED / BLOCKED** |

- **设备清理状态**：`/data/local/tmp/sysMonApp_r8` 与 `/sdcard/sysmon_cdsp.bin` 已清理，未修改任何设备频率策略或权限。

---

## 4. 最终回归门禁汇总（所有变更完成后执行）

| 门禁项 | 实际命令 | 退出码 | 结果 | 原始日志 / 证物 |
|---|---|---:|---|---|
| Dynamic 默认构建与隔离验证 | `build/r8-final-gates-20261220/run_final_gates.py` (`dynamic-after` vs `dynamic-before`) | `0` | **PASS**（`114/114` 函数、`9/9` ALLOC 段完全一致） | `build/r8-final-gates-20261220/dynamic-isolation.json` |
| Clang 9 Host TSan | `TSAN_OUT=build/r8-final-gates-20261220/tsan-final bash tests/fixed/integration/test_fixed_tsan.sh` | `0` | **PASS**（Host-only；非 QuRT/HMX 硬件证明） | `build/r8-final-gates-20261220/tsan-final.log` |
| 仓库布局与契约检查 | `python3 tools/common/check_repository.py` | `0` | **PASS** | `build/r8-final-gates-20261220/check-repository.log` |
| Common 单元/契约/栈审计/Bundle 测试 | `python3 -m unittest tests.common.test_build_contract tests.common.test_repository_layout tests.common.unit.test_stack_audit tests.common.unit.test_verify_bundle` | `0` | **PASS**（70/70） | `build/r8-final-gates-20261220/common-unit-tests.log` |
| TSan 入口回归测试 | `python3 -m unittest tests.fixed.unit.test_fixed_tsan_entry` | `0` | **PASS**（5/5） | `build/r8-final-gates-20261220/tsan-entry-tests.log` |
| RPC 生命周期探针测试 | `python3 -m unittest tests/fixed/probes/rpc_lifecycle/test_probe.py` | `0` | **PASS**（23/23） | `build/r8-final-gates-20261220/rpc-lifecycle-tests.log` |
| Fixed 生命周期集成测试 | `bash tests/fixed/integration/test_fixed_lifecycle.sh` | `0` | **PASS**（4/4） | `build/r8-final-gates-20261220/lifecycle-tests.log` |
| Fixed Prefill 单元测试 | `bash tests/fixed/unit/test_fixed_prefill.sh` | `0` | **PASS** | `build/r8-final-gates-20261220/prefill-unit-tests.log` |
| Fixed Prefill Pipeline + V73 Sim 故障矩阵 | `bash tests/fixed/unit/test_fixed_prefill_pipeline.sh {128,256,512}` | `0` | **PASS**（3/3 含 QuRT V73 sim） | 任务日志 `task-361` |
| Host Alias / Overlap 回归测试 | `test_fixed_read_kv_call`（GCC `-Wall -Wextra -Werror`） | `0` | **PASS** | `build/r8-final-gates-20261220/test_fixed_read_kv_call` |
| `win-max` 正式 `short`+`long` Decode 与 QNN 门禁 | `tools/common/summarize.py`（只读） | `1`（预期） | **数值 6/6 PASS / 重复性 PASS / `build=FAIL` -> `acceptance=FAIL`**（门禁未放宽） | `build/r8-final-gates-20261220/decode-win-max-qnn-summary/verdict.tsv` |

---

## 5. 未验证 / 阻塞事项清单（严禁包装为 PASS）

1. **`R8-P1-01`（`BLOCKED`）**：正式路线默认配置与干净发布 commit 尚未经授权晋级；缺少 17 个 QNN HTP 内部节点真实设备张量 dump（`UNVERIFIED`，不宣称 QNN bit-exact）。
2. **`R8-P1-02`（`BLOCKED`）**：unsigned PD 下无法读取主线程/worker 真实运行时栈高水位（`context_stack_rc=-1`），外部库符号栈深未知（`--strict-external` exit 2）。
3. **`R8-P1-03`（`PARTIAL`）**：真机多 loaded session 并发电源仲裁与负向 HAP 错误路径硬件压测尚未完成。
4. **功耗与 HMX 核频（`UNVERIFIED / BLOCKED`）**：USB 连接状态下 `battery/power_now` 为静态读数，独立 CDSP/SoC 动态功耗需外接独立电源轨仪器（如 Monsoon/INA226）测量；`HAP_power_get` HMX 查询返回 `-3`，不宣称全系统锁频。
5. **`R8-P2-06`（`DEFER`）**：SwiGLU（`11.885 ms`）、QK（`7.15 ms`）、Softmax（`6.44 ms`）、AV（`3.80 ms`）与 COMMIT（`2.77 ms`）保留为后续 70 ms 研发预算方向的独立假设池，本轮未做无依据改动。
