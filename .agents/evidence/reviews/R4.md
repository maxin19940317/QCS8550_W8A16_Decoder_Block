# SM8550 W8A16 Decoder — R4 Code Review

- 日期：2026-12-18
- Review 类型：只读源码、构建身份、目标反汇编、原始性能数据及验收证据审查
- 输入：`r4-review-bundle-20261218.tar.gz`
- 输入 SHA-256：`ff3cc6605e3d6e3825f54bcb0bb484b4ce965850b7268164df17cec2152bbd41`
- 归档记录的构建 commit：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`
- Route：`qnn_aligned_fixed_a16_v1`；QCS8550 / SM8550 / Hexagon V73；T512 空 KV prefill + L512/T1 后续调用
- **结论：CHANGES REQUIRED（通用 RoPE 契约存在可复现错误）；正式验收 BLOCKED；性能候选可冻结。**
- 冻结性能口径：RoPE ABBA B 臂合并 p50 **593.016 ms**；独立 final no-profile p50 **594.707 ms**。两者不是同一组样本，不能混称。

## 0. Agent Execution Contract

先读仓库 `AGENTS.md`、`sm8550-npu-development` 路由和共享编码规范、验收清单；主 Skill 为 `npu-code-reviewer`，执行修复时按任务加载 quantization/HVX/performance/HMX/VTCM 专业 Skill。本文按源码证据、数学契约、实际构建、性能数据、验收门禁组织；当前 Review 未改动生产源码。

- **OBSERVED / VERIFIED-ARCHIVE**：归档中实际存在且已读取/重算的记录；记录自身不是重新执行的真机实验。
- **VERIFIED-STATIC**：上传源码直接支持的结论；如果源码哈希不同，不自动归因到已经测量的二进制。
- **REPRO-HOST**：本轮实际编译、运行的 Host 最小复现；不等价于 HVX 真机验证。
- **REPORTED**：归档文档声称的测试结果，未取得对应原始数据或未重新执行。
- **DERIVED / HYPOTHESIS**：算术推导或待隔离测试的性能假设；不得包装为实测。
- **UNKNOWN / BLOCKED / NOT RUN / UNVERIFIED**：缺失材料、不可执行或未验证；不得当作 PASS。

先核实 Finding 是否仍适用于当前 checkout。任何优化不得擅自改变 Scalar Oracle、固定图的各量化边界、舍入、饱和、输入格式、alias 或失败原子性；不能用放宽精度门禁换性能。不得将 Dynamic route 的结果代替 Fixed route；默认路径变更必须单独批准及验证。禁止未经授权修改设备频率、权限或提交/推送。本文的 P1 是修复或正式验收前置条件；P2 是隔离实验 backlog，不要求一次性完成全部改造。保留原候选及其归档，不覆盖历史日志。

## 1. 归档审计与实际 Variant

### 1.1 归档覆盖

实际解包得到 212 个文件，包含 AGENTS、9 个核心 DSP C/H、Host memory trace 头文件、build.sh、5 个测试/探针源文件、6 个性能证据报告、R2/R3 Review、3 套构建身份/反汇编/符号/栈审计，以及 8 次 run（其中 RoPE ABBA 4 次 + 独立 profile 1 次、最终 no-profile/profile/memtrace 各 1 次）。

实际执行 `sha256sum -c artifacts/manifest.sha256`：206 条登记路径均未在此精简归档根目录中找到。该 manifest 是原仓库 artifacts 资产登记表，不是本次 review bundle 的逐文件 manifest；不能据此判定原仓库文件损坏，也不能宣称归档全部哈希通过。输入文件的记录哈希可以做交叉绑定，原始输入和输出字节不在本包内。

三套 `builds/{noprofile,profile,memtrace}/build-identity.txt` 与 `runs/593ms_{...}/build-identity.txt` 分别逐字节一致。实际逐条验证 identity 中可访问文件：

| 构建 | SHA 一致 | SHA 不一致 | 本包缺失 |
|---|---:|---:|---:|
| noprofile | 11 | 1 | 25 |
| profile | 11 | 1 | 25 |
| memtrace | 12 | 1 | 25 |

一致的项目包括本包的其他核心 DSP 源码/头文件、build.sh、对应 disassembly/symbols；memtrace 额外包含 memory trace 头文件。旧会话提供的 `fixed_profile.h` SHA 为 `25133f1f00f0905cfbdece81d009c79fa21e0f8d34c9904e54ce629b023cc997`，与本次三份 identity 中的记录相符，因此本轮可沿用其 Profile 字段语义，但不计入上表本包覆盖数。

8 次 run 中 `inputs.sha256` 和 `device-inputs.sha256` 均逐字节一致；记录的权重、T512 constants、short/next input 四个 hash 在全部运行中一致，并均可按 digest 在原仓库 artifacts manifest 找到。设备 serial hash 一致。Host/DSP ELF、实际 weights/hidden/constants、最终输出 Tensor 和独立 Oracle 字节不在本包内；只能确认记录一致，不能重新计算这些缺失文件的 digest。

### 1.2 实际生效宏（noprofile）

记录的 `-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize`，SDK 6.6.0.0 / HexKL beta.2。以下以 `DECODER_BLOCK_FIXED_T512_` 为共同前缀：

```
AV_PREFIX AV_BLOCK_LUT AV_PANEL AV_ZP0 AV_EPILOGUE_HVX
PROJ_PRECOMPUTE PROJ_INTEGER PROJ_CACHED PROJ_BLOCKS32 PROJ_HVX
QK_INTEGER QK_BLOCK_LUT SCORE_LUT QK_SCORE_FUSE
ROPE_MAP ROPE_COS_INTEGER ROPE_SIN_INTEGER ROPE_ADD_INTEGER ROPE_HVX
SWIGLU_INTEGER SWIGLU_PARALLEL PARALLEL_ROWS INPUT_HVX INPUT_PARALLEL
FFN_GROUP=4 RMS_HVX ADD_HVX
```

另有 `DECODER_BLOCK_QNN_ALIGNED_FIXED_A16`、`DECODER_BLOCK_FIXED_T512`、`FIXED_THREADS`、`FIXED_PREFILL_SOFTMAX`。没有 `RMS_HVX_SUM`、`KV_PANELS`、`FIXED_HMX_PROJ`、`PROJ_DIRECT`。因此不可将这些未启用实验分支的性能或 correctness 归入 593 ms 候选。最终独立 no-profile/profile/memtrace 是不同采集版本，不能把 Profile wall 当无 Profile 结果。目标反汇编 `fixed_prefill_run` 处实际调用 `fixed_prefill_hmx_qk_score`（noprofile `0xa5ec -> 0xf0d4`），`rope_rows` 调用 `rope_rows_hvx`（`0xbf2c -> 0xcca0`），支持宏路径确实被编入；不代表所有动态 fast path 都已命中。

## 2. R3 Findings 对齐矩阵

| R3 ID | R4 审查状态 | 证据及后续 |
|---|---|---|
| P1-01 构建证据 | PARTIAL | 三套 identity/disassembly 及 steps 已补充；仍有 1 个源码 hash 不一致，原始 Tensor/ELF 缺失。见 R4-P1-01。 |
| P1-02 RMS Guard | PARTIAL | `fixed_prefill.c:460-462` 新增 `abs(product)+abs(bias_f)<131072`，旧反例应进入 fallback；有专门测试源码，未取得目标执行日志和完整误差证明。见 R4-P1-03。 |
| P1-03 正式验收 | BLOCKED | final/ABBA steps 均返回成功且提交长度 512/513，静态栈审计已补齐；完整 short/long decode、锁频与 QNN Dump 仍缺。 |
| P2-01 RoPE HVX | 性能已核实；通用契约 FAIL | 实际 sign 建表与向量乘法/加法已实现；ABBA 26.04% 整块下降；发现非均匀 sign 的标量回退错误。见 R4-P1-02。 |
| P2-02 AV Epilogue | REPORTED + VERIFIED-STATIC | AV profile 17.610 ms，归档报告 ABBA 9.55% 减少；新 HMX 源码未与构建 hash 完全绑定，须补齐 target 节点差分。 |
| P2-03 QK/Score Fusion | REPORTED + VERIFIED-ARCHIVE | SCALE_MASK_WORK 为 0，归档报告 ABBA 7.77% 减少；QK raw dump 分支仍独立；QK 缓存契约须明确。 |
| P2-04 Attention Workspace/GQA | OPEN | 运行期 malloc/free、QK 临时清零与 stage copy 仍在；KV_PANELS 未启用。 |
| P2-05 ADD/Input/SwiGLU | PARTIAL | ADD HVX 增加 out.offset 范围检查；Input 和 SwiGLU 基本未变，仍是主要热点。 |
| R2-P2-01 Projection lane fallback | DEFER | R3 报告 22/202752，0.010851%；本包有探针/测试源码，无该完整原始报告；不因缺报告主动重构。 |
| R2-P2-03 Residency ablation | OPEN / 非阻塞 | BLOCKS32/Residency 未单独拆解；需要 attribution 时再补。 |

## 3. 性能复算（不把独立 p50 相加）

### 3.1 RoPE ABBA，VERIFIED-ARCHIVE

从 `runs/rope_hvx_abba/{a1,b1,b2,a2}/prefill/raw/steps.tsv` 过滤 `rep>=1, L=0,T=512`，以 `(end_ns-start_ns)/1e6` 计算 wall ms。每组 5 次：A1+A2 为 control 的 10 次，B1+B2 为 candidate 的 10 次；不跨 arm 混合。A1/A2 identity 相同；B1/B2 identity 相同；A/B source_commit 及所有源文件 hash 记录相同，DSP flags 差异仅 `ROPE_HVX`，编译输出及反汇编 hash 不同。

| arm | min ms | p50 ms | max ms |
|---|---:|---:|---:|
| A1 | 801.638 | 802.671 | 812.564 |
| B1 | 582.661 | 592.949 | 598.043 |
| B2 | 589.289 | 593.084 | 599.164 |
| A2 | 785.477 | 795.008 | 807.548 |
| A 合并 | 785.477 | 801.815 | 812.564 |
| B 合并 | 582.661 | 593.016 | 599.164 |

净减少 208.799 ms，26.041%，加速约 1.352x。所有 B 样本快于所有 A 样本。原报告中 A/B identity digest 与包内实际文件匹配。

### 3.2 前两轮 ABBA，REPORTED samples + DERIVED

以下原始样本来自 `docs/fixed/evidence/` 的表格（各 arm 10 次），本包没有 QK/AV 原始 run 目录，不能视为原始 TSV 复核：

| 开关 | A p50 ms | B p50 ms | 减少 |
|---|---:|---:|---:|
| QK_SCORE_FUSE | 968.050 | 892.848 | 7.768% |
| AV_EPILOGUE_HVX | 887.9225 | 803.1505 | 9.547% |
| ROPE_HVX | 801.8153 | 593.0162 | 26.041% |

历史 R2 1645.857 -> R3 974.078 -> R4 593.016：相对历史数据约 2.775x、减少 63.97%；相对 R3 约 1.643x、减少 39.12%。历史基线计时边界、版本和设备电源状态未完全统一，不能将其当作单项优化隔离证据。当前所有 ABBA 报告注明未锁频且无客户端投档，状态 ADVISORY。

### 3.3 Final 593 ms stack 独立运行，VERIFIED-ARCHIVE

| run | T512 min/p50/max ms | L512/T1 min/p50/max ms |
|---|---|---|
| 593ms_noprofile | 591.163 / 594.707 / 597.604 | 16.430 / 19.925 / 20.109 |
| 593ms_profile | 589.554 / 603.012 / 608.152 | 17.948 / 20.037 / 20.108 |
| 593ms_memtrace | 594.407 / 596.581 / 600.412 | 16.382 / 19.928 / 20.072 |
| rope_hvx_abba/b_profile | 596.257 / 602.012 / 603.387 | 19.832 / 20.035 / 20.169 |

每个 run 的 12 条 steps（含 rep0）均 `transport=0,status=0,ok=1,backend=2,workers=4` 且 T512/T1 的 length 512/513。全包 8 个 run 共 96 条 steps 成功状态。成功状态不等于逐码值验证，也不能由一次 L512/T1 代替 short/long decode 完整验收或证明单 token HMX 投影已启用。不要据此报告完整模型 token/s。

### 3.4 最新独立 Profile，单位 19.2 MHz ticks -> ms

来源 `runs/593ms_profile/prefill/raw/profile.tsv`，rep1–5，L=0。字段名称沿用现有 ABI；对应解释依据 identity 匹配的上一轮 fixed_profile.h。每项独立 p50：

| Exclusive wall lap | P50 ms | Nested diagnostic | P50 ms |
|---|---:|---|---:|
| PREP (RMS1+2) | 70.201 | QKV_BIAS_WORK (projection HMX wrapper) | 62.839 |
| PROJECT | 130.042 | ROPE_WORK (projection requant) | 67.000 |
| BIAS_ROPE (RoPE) | 19.521 | ROPE_SWAP_WORK (QK HMX API) | 0.318 |
| KV_CONVERT | 2.868 | ROPE_SIGN_MUL_WORK (QK readback API) | 1.644 |
| ATTENTION (QKV bias) | 1.408 | ROPE_COS_MUL_WORK (QK code-domain) | 64.352 |
| MIDDLE | 80.331 | INPUT_CHECK | 3.085 |
| SWIGLU | 93.312 | INPUT_ENCODE | 60.408 |
| COMMIT | 12.871 | RESIDUAL1_WORK | 7.912 |
| QK_WORK | 146.927 | RESIDUAL2_WORK | 8.866 |
| SCALE_MASK_WORK | 0.000 | AV_PACK_WORK | 7.496 |
| SOFTMAX_WORK | 25.451 | AV_HMX_WORK | 0.248 |
| AV_WORK | 17.610 | AV_READBACK_WORK | 0.416 |
| | | AV_REQUANT_WORK | 7.910 |

每轮先对 12 个互斥 lap 原始 ticks 求和、再求中位数，DSP lap 联合 p50 = **598.138 ms**；Host wall p50 = 603.012 ms。不要用两者独立中位数差作为准确 RPC latency。QK 内每轮扣除三个已记录子字段后再求 p50 = **80.628 ms**（仅为未归类 wall 残量，不等于纯 DMA/packing，可能含隐式等待）。QK+PROJECT+SWIGLU+INPUT_ENCODE 每轮相加后的 p50 = **431.727 ms**；四者计时互不重复，说明优化重心已经转移。

禁止根据 QK/HMX 或 AV/HMX API 时间直接推断 HMX active cycles、TOPS 或硬件利用率。当前 QNN OP_TRACE 时间单位/对照边界尚未完成统一，不能直接给出 QNN 的真实速度倍数。

## 4. P1 Findings（优先修复/验收）

### R4-P1-01 — 构建身份仍存在单个源码 hash 不匹配

**状态：OPEN / VERIFIED-STATIC & ARCHIVE。**

实际 `src/fixed/dsp/fixed_prefill_hmx.c` SHA-256：

```
532fe76ddb1b493e4b6292d7e036190173f329ff5de024537a3bd0d691735ae2
```

三份 `builds/*/build-identity.txt` 中均登记为：

```
ccee328eaae830aed176f6c1db2393bf5283aa8a16e1b976a0933ecf5fe4ea53
```

影响：性能记录、目标反汇编可作为原测量候选的证据，但不能无条件绑定到本次 HMX C 文件；QK Fusion、AV Epilogue、HMX Residency 的静态审查和测量必须分层。不能从同一个 commit 字符串推断工作树完全一致。其余已取得的源文件和目标反汇编/符号 digest 一致。R3 中的三个不匹配已不再出现，但产生了新的 HMX 不一致。

**执行要求：**找出旧构建准确 HMX 源文件或提供 dirty diff；补齐真正的 review bundle manifest，逐文件覆盖当前归档（manifest 自身除外）、明确外部资产 digest 映射。若当前 HMX 文件有额外修复，按新的 identity 重新构建并执行精度及 no-profile A/B。不得直接更改旧 identity 的 hash 以“对齐”新源码。保留两套证据。

**验收：**所有提供的源码、反汇编、测试材料和对应构建可绑定；缺失依赖明确列出；原始 ELF/输入/输出及 reference 可按 manifest 取得，或单独标记 unavailable；同一构建对应实际测试记录。原仓库 manifest 不应冒充 bundle manifest。

### R4-P1-02 — RoPE real-sign LUT 与 scalar fallback 的语义不一致

**状态：OPEN / REPRO-HOST（本轮确认的功能错误，非当前固定模型已观察到的错误）。**

源码：`src/fixed/dsp/fixed_prefill_kernels.c:599-643, 828-865`；`src/fixed/dsp/fixed_prefill.c:272-283`；`src/fixed/dsp/fixed_prefill_kernels.h:122-128`。

新建表 `fixed_prefill_rope_map_signs(input,swap,signed,sign[0],sign[32],map)` 将两个任意有限的 sign 值烘焙到两个 LUT half。HVX eligibility 检查每半 32 个 sign 一致。如果不一致，正确地回到 scalar `rope_output_code()`；但该函数仍按旧 LUT 契约处理 `sign[i] == ±1.0f`，直接使用真实 sign LUT 的对应半区，而不检查该表是否按 ±1 构建。因此在混合符号/非均匀 sign 时，精确 fallback 反而读取错误表项。即使 sign 均匀，公开 mapped API 也不能仅凭 `map != NULL` 判断 LUT provenance 与当前 sign 匹配。原先 `fixed_prefill_rope_map()` 产生的 ±1 表和新 `fixed_prefill_rope_map_signs()` 的真实 sign 表没有类型上的区分。

本轮 Host 最小复现（当前实际 C 源码，非模拟数学）：

- `x=42768`，全部编码 scale=1、offset=-32768；cos=32768（实值0），sin=32769（实值1）。
- 前半 sign=-0.5、后半 sign=+0.5，单独把 lane 1 设置 -1，lane 33 设置 +1。
- real-sign LUT 用 sign[0]/sign[32] 构建。调用 no-map scalar oracle 和 mapped 路径对照。

```
lane=1 sign=-1 exact=22768 mapped=27768
lane=33 sign=1 exact=42768 mapped=37768
mismatch=2
```

触发条件是合法非均匀 sign + real-sign LUT（例如非固定模型参数、未来兼容模型、HVX eligibility 失败或非 HVX 构建）。当前报告中的固定模型两半分别是 ±0.9999847412109375，均匀且均不等于 ±1，故该反例**不能证明当前 593 ms 实际输入出现 mismatch**。但 API 契约宣称支持任意有限 sign，且显式存在 generic fallback，必须修复。此处 P1 优先级基于可触发数值错误，不是测得性能回归。

**推荐最小修复：**使 LUT 携带真实 sign、编码及生命周期契约（例如 `struct fixed_rope_map_desc`），对每 lane/half 验证匹配，只有匹配才 lookup；否则执行原精确 swap/sign 表达式。或保留旧 ±1 LUT 专供 scalar API，真实 sign LUT 仅允许在验证通过的 HVX 专用入口使用，generic fallback 显式使用 no-map exact 路径。不要把真实 sign 强行近似成 ±1，也不要因为一个 sign 不一致而继续读错表。内部固定模型专用入口可在 Create 时验证每半均匀及不可变，并拒绝不支持的参数或选择真正的通用路径。保留 exact Oracle 与旧公开 API 的既有语义。

**验收：**本反例的 mismatch 由 2 变 0；覆盖旧 ±1 LUT、新任意 sign LUT、混合 sign、HVX 不可用、参数超出 HVX guard、stats/mutation 路径、in-place row-major、禁止 head-major alias；比较全域 swap/sign LUT 65536 码及 64 维 RoPE 输出，覆盖每半边界 0/31/32/63。真机验证固定模型所有 Q/K RoPE code，完整图输出不变。仅在本轮受影响代码修复，不重写已获显著收益的 HVX 主路径。

### R4-P1-03 — RMS_HVX Guard 增强是正确方向，但仍需证明适用域

**状态：PARTIAL / VERIFIED-STATIC，未发现新增固定模型实测错误。**

`fixed_prefill.c:367-487` 当前将 row_scale、gamma、bias-code 转成 float；QF32/SF 向量计算近似结果，检查 0.125..0.875 fractional、有效码值区间，以及 `abs(product)+abs(b)<131072`。异常 lane 使用原 FP64 表达式。`RMS_HVX_SUM` 未在当前构建启用，所以当前 fallback 的 root 来自原 FP64 reduction。新 magnitude guard 能排除 R3 的大数抵消反例（两项绝对值远超 131072）；归档 `tests/fixed/unit/test_rms_hvx_guard.c` 也包含该反例和零/最大码、边界、ADD offset 测试。测试源不等同于实际测试日志；Host 未定义 __HVX__ 时执行的是 scalar fallback，不能证明向量 guard。

建议提供正式的误差界，而不是反复调整 magic number：在正常有限 IEEE binary32、每次转换/乘加满足明确的相对误差 `u`、无异常下溢/溢出、原 FP64 oracle 可用的前提下，近似 `P=centered*row_scale*gamma_f` 有两次参数转换和两次乘法误差，`B=bias_f` 有参数转换误差，最后一加再计一次舍入；以绝对幅值 `|P|+|B|` 构造误差界，另计 FP64 oracle 的求值误差、guard 自身误差及估计值与真实值之间的界转换。例如若每步采用标准 binary32 RNE 的 `u=2^-24`，仅量级估算 `5*u*131072≈0.0391 <0.125`，说明新 guard 有望获得充足裕度，但不是对 V73 QF32、subnormal、FTZ、转换行为和所有输入的证明。应以 SDK/PRM、实际目标反汇编和边界测试确认具体误差模型。

**必须执行：**明确 gamma/bias/scale/row_scale 及中间值有限性、正常数范围、非有限/异常输入策略、alias（当前内部 x/y 不同；fallback 在写回后仍读 x，不能无条件承诺原地支持）。如果不能建立完整误差界，应限制专用快路径适用域，域外直接 exact。记录 accepted/false_accept/necessary_fallback/guard_reject，测试极值、取消、近整数边界、舍入转换、subnormal/overflow。不得仅凭当前输入零 mismatch 缩窄 guard。

**SUM 变体单独处理：**`fixed_prefill.c:395-429,477-480` 整数 square sum 之后再乘 scale_sq 的 root 不保证与原逐项 FP64 求和 bit-exact。此分支 fallback 仍使用变换后的 root，而非旧 FP64 root；如果将来启用，需证明 root 误差被纳入 guard，且异常 lane 精确回退使用原 root（或已证明等价的 root）。旧报告的独立 ABBA 1234.811 -> 1229.806 ms（0.405%）收益小、范围重叠，不应为此牺牲严格数值语义。保持 DEFER。

### R4-P1-04 — 正式精度、栈和设备验收尚不完整

**状态：BLOCKED。**

三个 evidence 报告分别声称 30 次调用 / 180 张最终 hidden/K/V 输出逐字节一致、build-contract 42/42、Dynamic 114 函数规范化反汇编一致；这些为 REPORTED，原始 output/ref bytes、比对日志、构建契约测试日志未在本包。各次 runner 的 console、steps、pull 日志证明命令成功和长度提交，不证明码值正确。R3 P1-03 不能仅凭性能候选成功而关闭。`test_fixed_prefill_hmx_real.c` 为模拟器测试源，不能作为真机 HMX 测试替代。

归档静态 stack audit：

| build | 主链 bytes/8192 | 剩余 | worker bytes/4096 | 剩余 |
|---|---:|---:|---:|---:|
| noprofile | 6024 | 2168 | 3160 | 936 |
| profile | 6248 | 1944 | 3160 | 936 |
| memtrace | 7192 | 1000 | 3160 | 936 |

主链包含 AV backend + HexKL pack + `_HAP_debug_v2 -> vsnprintf@plt (external)`；worker 包含 RoPE + `floor@plt (external)`。报告的已计数栈在预算内，但外部函数栈、实际调用链/中断上下文及高水位未验证。memtrace 主链只剩 1000 B，worker 936 B；不得在此基础上无测量增加大规模栈数组。优先低栈指针接口/预分配 scratch。需要同 identity 的 stack-audit 生成脚本/输出、实际峰值水位（若平台支持）及目标压力测试。

**验收门禁：**
1. 对齐 P1-01 并在当前源版本实际执行完整构建矩阵（候选、control、profile、memtrace、dump、测试/变异；保留 default/dynamic 隔离）。
2. 运行全部适用 fixed kernel/HMX unit scripts、real simulator、stats 测试及新增 R4 反例，归档命令、退出状态、输入 hash。补齐 R2 中缺失 `hidden_short.f32` 的整脚本。
3. 独立 CPU oracle 对比 17 个可 dump 节点及完整 hidden/K/V；QK raw dump vs fused score 单独比较合法 causal 区域，禁止掩盖错误。保存输出 bytes 或可独立核验的 per-file digest+差分报告及相应 oracle provenance。
4. short decode、long decode、T512+next decode、重复调用/错误注入与事务性失败（输出不提交、KV length 不前进）；新候选未启用 FIXED_HMX_PROJ，应明确实际单 token backend。保留 HMX_PROJ 与 BLOCKS32 不兼容组合的编译期拒绝。
5. 真实 QNN 节点 dump 对照；没有 QNN Dump，不得宣称 QNN Bit-exact。无真实 QNN 时间边界/单位时不做速度倍数结论。
6. 同设备同电源/频率策略的独立 no-profile Benchmark；未经授权不要主动锁频，先记录实际可用频率/投档/热状态，无法锁频则维持 ADVISORY。保留固定 baseline 与 ABBA 原始样本，不放宽阈值。

## 5. P2 性能及架构 Findings

### R4-P2-01 — QK 仍为最大热点：先拆归因，再优化 QK code-domain 与 GQA 数据流

**优先级：NEXT。** `QK_WORK=146.927 ms`，其中 `ROPE_COS_MUL_WORK=64.352 ms`（实际为 QK code-domain，不是 RoPE）；每轮减去三个已计时子字段的残量 p50 80.628 ms。`fixed_prefill_hmx.c:1237-1310,1509-1676,1876-1919`：readback 通过 HVX 合并 Blocks32，但仍向栈写 32 个 lanes 并逐 lane 查 32768-entry LUT，miss 走 guarded integer/double；Q 行抽取/row sum、K packing、VTCM copy、stage 清零、有效前缀 copy 尚未充分分解。

QK/Score Fusion 正确地保留了原 `score_table[raw_code]` 中的量化节点，不可直接将原 QK、scale、mask 变成一个未经验证的浮点表达式。建议分三组独立实验：

- QK attribution：记录 qrows extraction/sum、K panel rebuild、VTCM load、submit/complete/readback、code LUT hit/miss、stage init/copy 的批量 wall 与数据量，校准与独立 QK_WORK 的关系；不要按 HMX API 时间假设硬件已完成。
- QK epilogue：利用已验证的 Q40 vector arithmetic，向量化 raw QK requant+guard，比较 `score_table[code]` 或 composite block LUT；先统计 LUT 命中率、block 值域、cache/gather 代价。若支持合适的硬件 gather，须核实 SDK、地址空间、对齐和 DMA/依赖；不假设任意大小 LUT 能单指令查表。可比较 exact composite LUT、分段小 LUT、scalar lookup+vector arithmetic、按 output tile 组织。不要用 AV 的概率上界证明 QK 的范围。
- QK cache contract：`qk_cache_codes()` 使用 `(multiplier,out.offset,score_table pointer)` 作 key（1237-1255），同一地址表内容改变将使用旧 cache。当前 `fixed_prefill_create()` 建表后通常不变（固定路径合理），公开 `fixed_prefill_hmx_qk_score()` 却没有说明 immutable lifetime。文档明确表不可变且与 owner/encoding 绑定；通用可变表需 generation ID 或显式失效。添加同地址更新 table 的测试，或定义并测试拒绝/失效契约。不得通过每次扫描整个 LUT 来无条件解决缓存正确性。

验收：各 tile causal prefixes 全量对照、QK dump 保持原码域、LUT hit/miss 与边界一致、stage poisoning/mutation 生效；每次只加一个因素，report raw QK 和 score 输出、完整 no-profile P50、workspace 与 stack。可先设探索预算 QK 90–110 ms，不是承诺性能；以新实测调整。

### R4-P2-02 — SwiGLU 仍然是“HVX 访存 + Scalar 计算”

**优先级：NEXT；明确源码性能缺口。** `fixed_prefill_kernels.c:1009-1078`：`fixed_prefill_swiglu_hvx()` 把 gate/up vector 写到 stack，逐 lane 执行 `table[gate]`、`swiglu_code()` 和 guarded Q32 multiply，再向量 store。此次 `SWIGLU=93.312 ms`，处理 2,490,368 个输出，约 37.47 ns/element 的摊销 wall。`SWIGLU_PARALLEL` 仅让 row worker 并行，未改变计算主体。

复用已经在 RoPE 使用的 guarded Q32 乘法思想：保留 65536-entry 精确 SiLU LUT；第一阶段可以只让 LUT gather 标量，后续乘法/guard/round/pack 真正向量化。单独测 `lut only` / `mul only` / `full swiglu` 与 fallback，判断 lookup 还是算术占主导。进一步研究有证据支持的 LUT layout、cache residence 或 gather，不静默使用近似 SiLU。不要在栈上复制多个 128-byte buffer 导致 worker 越预算。

验收：Q32 signed product 范围、正负半值、`multiplier==0`、`1<<32`、saturation、64 lane tail、alias；gate LUT 全 65536 码验证，随机 up 全范围，逐码值及 graph regression；独立 ABBA。初步预算 40–60 ms（待 probe）；若无法证明向量化收益，保留当前路径。

### R4-P2-03 — Input Encode 的逐元素 Double Division 已被目标反汇编证实

**优先级：NEXT；高确定性、低结构耦合。** `fixed_kernels.c:56-83` 原始编码契约：

```
low = (float)(offset*scale)
span = (float)high - low
code = clamp(floor(65535.0*((double)input-(double)low)/(double)span+0.5))
```

noprofile `builds/noprofile/disassembly.txt` 的 `fixed_input_encode_finite` 地址 0x5830：

```
586c: memw(...)
5870: convert_sf2df
5874: dfsub
5888: ... dfmpylh
588c: call __hexagon_divdf3@plt
58a0: call floor@plt
58cc: ... jump 0x586c
```

这是实际目标循环内的每元素软件 division 与 floor 调用证据，不再是经验假设。`INPUT_HVX` 仅加速 finite check（约 3.085 ms）；实际 encode 60.408 ms / 458,752 元素约 131.68 ns/element。`INPUT_PARALLEL` 不能从根本上消除这些调用。对于模型完整多层图若存在每层 float→fixed 再反复量化，应另查真实 ABI/图连接，不要假设本单 block 的输入开销可直接从模型每层删除。

建议：单独实现 guarded reciprocal candidate，预计算 `65535.0/span`（或在相同数学表达式下选择更安全的求值顺序），保留 low/span 的原 float 计算；证明 `+0.5` 舍入边界与原 FP64 一致，只有可证明 lane 用快速路径，临界 lane 用原表达式。逐步增加 HVX 浮点或定点路径，明确输入范围、FTZ、NaN/Inf 拒绝和“先全量验证再写入”失败语义。不许用普通 `input/scale-offset` 偷换原 range mapping。利用已经通过的 RMS guard 方法，不照抄未经验证的常数。

验收：float bit-pattern test（含 ±0、subnormal、最大有限、超出范围饱和、NaN/Inf、low/high、`nextafterf` 量化边界）、原输入 mapping 变异应被捕获、完整编码数组与 reference 逐码值一致；反汇编验证热循环不再普遍调用 divdf3；记录 fallback 率、encode 和完整 wall。建议先设 15–25 ms 探索预算。

### R4-P2-04 — Attention Workspace 仍有热路径动态分配；数据复用尚未完成

**优先级：NEXT（先修内存生命周期，再与 QK epilogue 联动）。** `fixed_prefill_hmx.c:1515-1526,1675,1706-1725,1856,1890-1919,2098-2134`：QK 每 tile 分配 stage + matrix + packed_temp + qrows；AV 每 tile 分配 stage + matrix + packed（非 panel 另分配 activation；pe.offset 非零时另分配 prefix）。按 active AV_PANEL/ZP0、合法固定模型 offset=0 且不启用 KV_PANELS 推导，8 tile 的正常路径通常 QK 32 次 + AV 24 次 = **56 次动态分配**，未含其他路径或内部库；不是实测 allocator 计数。

QK stage = 14*64*512*2 = 917,504 B = 896 KiB，8 次清零累计 7 MiB。合法 causal score 元素 14*512*513/2=1,838,592，对应 3.50684 MiB payload，正常有效前缀 stage→output copy 涉及约 7.014 MiB logical read/write。`fixed_prefill.c:202` 即使融合已启用仍分配 `p->qk` 896 KiB；常规 fused 非 QK dump 路径不再使用此完整中间张量，可条件化分配，但必须同步 destroy/test create step/错误注入计数。`qk` buffer 与用于失败原子性的 HMX stage 是不同区域，不要混为一个可删 buffer。

MEMORY_TRACE 192 行：每轮 8 tile × 4 stage，六轮相同记录逻辑 bytes：

| stage | Activation write MiB | Weight write MiB | Readback MiB | 合计 MiB |
|---|---:|---:|---:|---:|
| QK | 0.875 | 1.96875 | 15.75 | 18.59375 |
| AV | 3.9375 | 1.96875 | 3.5 | 9.40625 |
| total | 4.8125 | 3.9375 | 19.25 | 28.0 |

score/softmax 的三个计数字段为零，不代表其没有访存；这是 trace 指定接口的逻辑数据量（VTCM 等），不是全部 DDR traffic。QK readback 从 tile0 448 KiB 增至 tile7 3584 KiB，AV 固定 448 KiB。融合没有改变 HMX 调用量，memory trace 数据与 R3 同类统计一致。QK stage p50 随 tile 从 8.163 到 29.084 ms，具备清晰历史长度依赖，尚不能区分计算和 copy/wait。

方案：按最大固定 shape 预分配 QK/AV 共用 scratch arena、保证 128/2048 B 对齐；基于实际串行/异步最后访问完成规划复用。普通 fused path 不需要整块清零时，只初始化实际消费者使用的范围，保留 QK dump 全量尾部契约和 mutation。只在明确内部 scratch 失败不暴露给调用者时移除 stage copy，最终 KV/hidden commit 必须继续原子。再尝试 KV_PANELS 增量 packing + GQA group resident panel（7 query heads），统计重复 pack/copy，不能假定现有 KV_PANELS 已有收益或实际 VTCM 可容纳。VTCM FFN_GROUP=4 仍基于最大 K；按 operator 生命周期优化列为后续。

验收：steady-state execute 分配计数 0（可预知 workspace），生命周期/容量/对齐证明，Create 失败逆序释放、每 tile 失败不提交、正常/Poison/Dump/非 panel 分支回归，性能和峰值 workspace 独立 ABBA。允许暂保 stage 以维护公开失败语义。

### R4-P2-05 — Projection 后续 Tile-level Epilogue：当前仍有 67 ms 后处理

`PROJECT=130.042 ms`，nested HMX wrapper 62.839、requant 67.000。新 Blocks32/SoA 已产生明显收益，不需要继续追逐 0.010851% 的整组 fallback。当前完整 Blocks32 Buffer 仍写后读，U16 stage 后再 copy。每 T512 6,488,064 output codes；INT32 intermediate 24.75 MiB payload，写读 49.5 MiB，stage copy 24.75 MiB logical traffic。这些均为源码推导，不等于物理 DDR traffic。`fixed_prefill_soa.h` 主体仍基于整个输出矩阵行列，HMX readback 的天然 tile 是 64×32，直接在 tile 内用 SoA epilogue 写入内部输出是合理的下一层优化。

建议先独立分析 67 ms 中 vector arithmetic / guard / stage copy / worker dispatch 与 62.839 ms 中 load / pack / weight copy / HMX complete / readback。建立 tile-level 指针与 stride 契约，复用既有 Q40/AV 实现的数学 primitive，避免重复代码但注意内联和 stack spill。不要把 fusion 和 DMA pipeline 一次合入；不要为了复用代码启用不兼容的旧 PROJ_DIRECT。当前低 Fallback 比率应继续作为 DEFER，不新增复杂逐 lane 修复。若新数据集显示拒绝率增加，先统计真实成本再重开。

验收：原始 Scalar Oracle 与 Blocks32/SoA/tile 输出逐码值一致，FFN group 1/4/8 支持/拒绝行为、residency 生命周期及错误语义保持；A/B independently measured；heap/VTCM/stack 数据。HMX raw math 与 QNN trace 没有统一时间单位之前不宣称硬件已饱和。

### R4-P2-06 — RMS 剩余 70 ms 优先处理 guard/fallback，不立即启用 SUM

原补充报告 `RMS_HVX_SUM` 仅 0.405% 整块收益，profile PREP 70.512 -> 62.384 ms，报告估算 ~28% lane FP64 fallback（该数字不是本轮 final guard 的实测）。当前 PREP=70.201 ms。先测新增 magnitude guard 后的实际 lane 率及 exact fallback ticks，证明 domain-aware error bound，尝试更紧的、可证明的 per-lane margin 或额外的精确向量/整数路径。不得把之前 RMS probe 4.391% fallback 当作当前 HVX guard 的拒绝率。SUM root 的 oracle 问题先解决再实验；不为低收益引入未证明的舍入变化。

### R4-P3-01 — 建立一致的 Profile 命名和版本描述

`ROPE_WORK` 实为 Projection requant；`ROPE_COS_MUL_WORK` 实为 QK code-domain；`ATTENTION` 实为 QKV bias；`BIAS_ROPE` 实为 RoPE。继续沿用旧字段名存在误读风险。不要直接破坏现有响应 ABI，可在 profile TSV 输出旁加 schema/version/parent/clock frequency/variant metadata，自动生成可读别名，兼容历史解析。独立 p50 与 per-rep joined p50 均明确，绝不加和 p50。编译 flags/commit/dirty hash/measure scope 必须随每份结果存档。

## 6. 数值专项：已经成立的优化与待验证边界

### 6.1 RoPE 真实 sign 是本轮重要工程发现

归档 `t512-rope-hvx-abba-20261218.md` 记录 sign 解码为 ±0.9999847412109375，不是 ±1；旧判定因此失去命中。源代码支持这种失效机制；实际 constants 文件不在包内，精确 sign 数值为 REPORTED。保留此发现进入 NPU Skill Library：先验证模型实际编码常量，不假设图算子名等价于理想数学常数。真实 sign LUT 精确复用 swap/signed 节点，禁止约等 sign。

### 6.2 ADD / RoPE Add 右移 2 位的进位拆分

`fixed_kernels.c:180-229` 与 `fixed_prefill_kernels.c:758-789,853-864` 使用 `pa,pb` 乘积拆分为 `4*(pa>>2)+(pa&3)`。对算术右移成立：

```
H=(pa>>2)+(pb>>2)+(((pa&3)+(pb&3))>>2) = floor((pa+pb)/4)
q=(H + (1<<(shift-3)))>>(shift-2), shift>=3
  = floor((pa+pb+2^(shift-1))/2^shift)
```

在 0<=input codes<=65535、offset[-65535,0]、multipliers<=32768 下，每个乘积绝对值 <=65535*32768=2147450880，INT32 可表示；拆分后两个高位和绝对值约 <=1.074e9，加上最大 `1<<27` 仍在 INT32。Output offset guard 避免取负 INT32_MIN。数学变换与原舍入在支持域成立，尚需目标 lane mapping、alias、尾部、非法输入以及 generic scalar 回退范围测试；不要推广到任意 scale/offset。现有 `fixed_add()` 通用接口为 void，period=0/非有限/极端 scale 没有安全通用契约，不在当前固定模型触发；若对外开放需加验证 wrapper 或明确 precondition，不能以向量分支 guard 证明所有 scalar fallback 安全。

### 6.3 AV Epilogue 特化与 QK Fusion

`fixed_prefill_hmx.c:1369-1448` pe.offset=0、ve.offset[-255,0]、probability_sum<=65536、合法 multiplier/out.offset，并向量检查 shift/add overflow 后再 Q40 Requant，异常 lane fallback。该约束下 centered accumulation 界 `65536*255=16711680` 远小于 INT32；但必须确保 panel 的 probability_sum 与实际 codes 一致，公共输入契约不能信任任意外部 metadata，保留通用 fallback。当前代码的向量溢出检查仍在，未凭假设移除。QK 复合 LUT 使用相同原 raw-code 量化契约，禁止合并非等价舍入。以上为对本包 HMX 源码的静态结论，须先关闭 P1-01 才能绑定对应测量版本。

## 7. R4 最小复现（本轮实际执行）

在解包根目录执行，当前 Host gcc，非目标 Hexagon。`fixed_profile.h` 来自上一轮附件，与本次 build identity digest 完全一致；无 PROFILE 时仅使用禁用计时的宏。没有伪造 HVX 或调用模拟的向量实现。

保存如下 `r4_rope_mixed_sign.c`：

```c
#include "fixed_prefill_kernels.h"
#include <stdio.h>
#include <stdint.h>
static uint16_t map[131072];
int main(void) {
    struct fixed_encoding enc = {1., -32768}, trig = {1., -32768};
    struct fixed_rope_encodings e = {
        enc, enc, enc, trig, trig, enc, enc, enc, FIXED_ROPE_ROW_MAJOR
    };
    uint16_t x[64], c[64], s[64], a[64], b[64]; float sign[64];
    for (int i=0; i<64; ++i) {
        x[i]=42768; c[i]=32768; s[i]=32769;
        sign[i]=i<32 ? -.5f : .5f;
    }
    sign[1]=-1.f; sign[33]=1.f;
    if (fixed_prefill_rope_map_signs(enc,enc,enc,sign[0],sign[32],map)) return 2;
    if (fixed_prefill_rope_rows(x,1,1,c,s,sign,&e,a) ||
        fixed_prefill_rope_rows_mapped(x,1,1,c,s,sign,&e,map,b)) return 3;
    int n=0;
    for (int i=0;i<64;++i) if(a[i]!=b[i]) {
        printf("lane=%d sign=%g exact=%u mapped=%u\n",i,sign[i],a[i],b[i]); ++n;
    }
    printf("mismatch=%d\n",n);
    return 0; /* diagnostic probe; regression gate MUST return nonzero if mismatch */
}
```

实际编译命令（在本次容器使用 `/tmp/r4-rope-test.c`，`/mnt/data` 为上轮 profile header 所在目录；Agent 在完整仓库改用本地当前 header）：

```bash
gcc -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections \
  -I src/fixed/dsp -I /mnt/data \
  -DDECODER_BLOCK_FIXED_T512_ROPE_MAP \
  -DDECODER_BLOCK_FIXED_T512_ROPE_HVX \
  -DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER \
  -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER \
  -DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER \
  /tmp/r4-rope-test.c src/fixed/dsp/fixed_prefill_kernels.c \
  -Wl,--gc-sections -lm -o /tmp/r4-rope-test
/tmp/r4-rope-test
```

输出：`lane=1 sign=-1 exact=22768 mapped=27768`、`lane=33 sign=1 exact=42768 mapped=37768`、`mismatch=2`。诊断程序退出 0 意味着复现程序正常完成，不意味着精度测试 PASS。修复后加入回归，mismatch 非零即失败。

## 8. 后续实验顺序（Agent Execution Backlog）

采用小步版本，不要求一次合入多个优化；冻结 593.016 ABBA 与 594.707 独立 no-profile 的具体原始样本。以下为优先级而非承诺未来性能。

| ID | Owner Skill | Action | Definition of Done |
|---|---|---|---|
| R4-P1-01 | npu-code-reviewer / performance | 补齐 HMX 源码身份与 bundle manifest | source/ELF/disassembly/inputs/results identity 可追溯 |
| R4-P1-02 | quantization / hvx | 修复 real-sign map/fallback 契约 | Host 2→0 mismatch；目标 mixed signs 与固定 Q/K 逐码值通过 |
| R4-P1-03 | quantization / hvx | RMS 误差上界及适用域 | 证明 guard、目标反例、false accept=0（测试范围）；SUM 单独隔离 |
| R4-P1-04 | reviewer / performance | 正式验收证据 | 完整 oracle/dump/构建矩阵/short+long decode/stack/时钟状态；无未说明缺口 |
| R4-P2-01a | performance / hmx | QK attribution probe | 将 80.628 ms 未归类残量进一步分解，统计 LUT miss |
| R4-P2-03 | quantization / hvx | Input Encode guarded reciprocal / vector | bit-exact、实际 hot-loop divdf3 消除、no-profile ABBA |
| R4-P2-02 | hvx / quantization | SwiGLU LUT 与 Q32 compute 隔离、真正向量化 | 码值一致、fallback/stack 与 latency 有证据 |
| R4-P2-01b | hvx / hmx | QK epilogue / exact score LUT | causal code/dump/score 等价、QK 与完整 wall 改善 |
| R4-P2-04 | vtcm / hmx | scratch 预分配，生命周期/packing reuse | steady-state alloc 0、峰值容量/错误注入/ABBA |
| R4-P2-05 | hmx / hvx | Projection tile epilogue | 无冗余 full blocks/stage 或有明确保留理由；完整回归 |
| R4-P2-06 | quantization / hvx | RMS guard 成本优化 | 不缩窄未证明 margin、重新统计 fallback，独立 ABBA |
| DEFER | reviewer | Projection whole-vector fallback；RMS_HVX_SUM；无证据的全局 DMA 重构 | 只有实测收益或新 correctness 证据才重开 |

性能任务可与 P1 独立开展，但 P1 未关闭前不得晋级生产默认。每次 A/B 只改变明确的一项因素；宏依赖必要时注明组合开关。按 A1/B1/B2/A2 顺序，rep0 预热，至少 rep1–5，保留原始 ns/ticks；profile/diagnostic 版本独立，不把 instrumentation 开销当生产耗时。报告 no-profile P50/min/max（以及样本数足够时 P95）和完整精度；如果区间重叠且收益小，不宣称显著加速。优先使用 QK 归因、Input Encode、SwiGLU 三条线快速定位，不等待复杂 VTCM 全局重构。

## 9. Gate Matrix / 本轮实际工作

| 验收项 | 状态 | 证据 |
|---|---|---|
| 解包与归档可读 | PASS | 212 files；实际读取 |
| 原仓库 artifacts manifest 全量校验 | BLOCKED | 206 路径在精简包中缺失，不是内容校验失败的证明 |
| 构建 identity 与实际归档源文件 | FAIL | fixed_prefill_hmx.c 一处不一致；其他已提供身份文件匹配 |
| no-profile/profile/memtrace identity 绑定 | PASS（记录） | 三套 builds 与 runs identity 逐字节相同 |
| 输入/设备 digest 记录一致性 | PASS（记录） | 8 runs；原始输入和 ELF bytes 未取得 |
| RoPE ABBA / 独立 final p50 复算 | PASS（记录） | steps.tsv 原始样本 |
| QK/AV ABBA 复算 | PASS（报告样本） | 原始 run 文件未取得，REPORTED |
| R4 Mixed-sign RoPE Host 测试 | FAIL | 本轮 gcc 实测 mismatch=2 |
| RMS magnitude guard / ADD offset 静态检查 | PARTIAL | 有新增边界测试源码；真机运行与误差证明未验证 |
| QK/AV epilogue 静态契约 | PARTIAL | 本包源码；HMX hash 不一致 |
| Full target rebuild / unit scripts | NOT RUN | 无完整仓库/SDK/目标设备 |
| 最终 Oracle 输出逐码值 | REPORTED / UNVERIFIED | 报告声称 180 tensors，缺原始 bytes/比较记录 |
| QNN Dump / bit-exact | UNVERIFIED | 缺真实 QNN tensors |
| 短/长 decode 正式验收 | BLOCKED | 已记录 T512 后 L512/T1，非完整覆盖 |
| 栈预算静态审计 | PASS（已记录帧） | 6024/6248/7192 主链，3160 worker；external 栈未计 |
| 动态高水位 / 锁频验收 | NOT RUN | 归档未提供 |
| 生产合入 | CHANGES REQUIRED / BLOCKED | 见 P1 |

本轮实际运行：归档列表与解包、SHA-256 校验、identity/输入记录比较、Python CSV/TSV 原始数据复算、目标反汇编文本检查、Host mixed-sign 最小复现。未实际执行 SM8550、QNN、完整项目构建、其他归档测试源码；未修改任何生产文件。不要将本轮静态建议、性能预算或报告中的 REPORTED 结果写成新执行的测试。

## 10. Agent Handoff（每完成一个 Finding 更新）

```yaml
finding_id: R4-P1-02
status: OPEN
scope:
  route: qnn_aligned_fixed_a16_v1
  variant: exact candidate flags
  source_commit: REQUIRED
  dirty_diff_sha256: REQUIRED_OR_CLEAN
  build_identity_sha256: REQUIRED
  elf_sha256: REQUIRED_FOR_DEVICE
change:
  hypothesis: REQUIRED
  files_and_lines: REQUIRED
  numeric_contract: REQUIRED
  preconditions_and_fallback: REQUIRED
  alias_failure_semantics: REQUIRED
validation:
  oracle_source_sha256: REQUIRED
  commands_and_exit_codes: REQUIRED
  host_tests: NOT_RUN
  target_tests: NOT_RUN
  graph_and_decode_regression: NOT_RUN
  qnn_dump: UNVERIFIED
  max_code_error: null
  mismatches: null
performance:
  baseline_run: REQUIRED_IF_PERF
  candidate_run: REQUIRED_IF_PERF
  raw_steps_path: REQUIRED_IF_PERF
  sample_count: null
  p50_ms: null
  min_ms: null
  max_ms: null
  clock_power_thermal_state: REQUIRED_IF_PERF
  fallback_counts: null
  peak_workspace_bytes: null
  stack_audit_and_external_limits: REQUIRED
limitations: REQUIRED
next_action: REQUIRED
```

最终研发方向：R4 已成功将 RoPE/AV/Score 从瓶颈降为次要路径。下一阶段以 **QK 归因与 Epilogue、SwiGLU 真正向量化、Input Encode 去逐元素软件除法** 为主线，逐步清理 workspace 与 Projection tile 数据流。在严格量化契约的证明和可复现的验收基础上追求下一阶段性能，而不是不断新增未经验证的宏。
