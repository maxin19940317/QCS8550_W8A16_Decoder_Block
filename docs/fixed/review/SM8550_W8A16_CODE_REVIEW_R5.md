# SM8550 W8A16 Decoder — R5 Code Review

- 日期：2026-12-18
- 审查类型：只读；源代码、编译身份、原始性能记录、反汇编、数值及生命周期契约
- 输入：`r5-review-bundle-20261218.tar.gz`
- 输入 SHA-256：`5a8458692eeecea1b824a051f09a59b6d7206ad61ce2c945985c087ec14adf87`
- 路线：`qnn_aligned_fixed_a16_v1`；QCS8550 / kalama，Hexagon V73，T512 prefill (L=0) + next (L=512,T=1)
- **结论：PERFORMANCE CANDIDATE PASS (ADVISORY)；PRODUCTION PROMOTION BLOCKED。** 未发现已证实的当前固定模型输出错误，但通用 API 契约、失败注入及正式精度证据仍需闭环。
- 冻结基线：NO_STAGE + col-outer，ABBA B pooled p50 **399.301771 ms**；独立 profile host wall p50 **398.136614 ms**。不要混用两组结果。

## 0. Agent Execution Contract

先读 `AGENTS.md`、`.agents/skills/sm8550-npu-development/SKILL.md` 和共享规范；Review 主 Skill 为 `npu-code-reviewer`，实现按任务路由给 HVX/HMX/quantization/VTCM/performance Skill。本文不是重构授权。先冻结 R5 候选并确认当前 checkout 的 Finding，再逐项执行。

- `VERIFIED-ARCHIVE`：本次读取并复算的归档记录，不表示重新真机执行。
- `VERIFIED-STATIC`：当前源码和（可绑定的）反汇编支持的事实。
- `REPRO-HOST`：本次实际执行的 Host 测试，不代表 HVX 真机结果。
- `DERIVED`：数学/容量/逻辑流量推导，不是硬件 PMU 或实测带宽。
- `REPORTED`：证据报告中的结论，尚缺对应原始证据或本次未重跑。
- `HYPOTHESIS`：必须经隔离实验验证的性能或实现假设。
- `PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`：验收状态。不得把 REPORTED 当作 VERIFIED，也不得将候选性能 PASS 当作生产 PASS。

硬性要求：不改变 Scalar Oracle、固定图量化边界、舍入、饱和、输入格式、别名规则、失败原子性；不修改精度门禁来通过测试；不静默改变 Dynamic route；未经批准不得修改设备权限/频率或提交/推送。不要重新引入已经被实测淘汰的单线程 Tile Fusion。每次优化只改变可解释的一个机制；若宏绑定多个变化，报告组合收益，不虚构单项归因。

## 1. 归档与构建证据审计

本包解出 177 个文件，包括 11 个 DSP C/H、Host memory trace 头文件、build.sh、AGENTS、manifest、6 个测试/探针源文件、R2–R4 Review、11 个 evidence 文档、3 套 build identity/disassembly/symbols/stack-audit，以及 ABBA 4 次、独立 profile 1 次、memtrace 1 次的原始 steps。注意这是精简包，不能替代完整仓库/设备产物。

实际按 identity 记录的 SHA-256 核对可访问文件，路径按仓库相对路径定位，disassembly/symbols 按构建目录定位：

| 构建 | 一致 | 不一致 | 本包缺失 |
|---|---:|---:|---:|
| builds/noprofile | 13 | 0 | 24 |
| builds/profile | 13 | 0 | 24 |
| builds/memtrace | 14 | 0 | 24 |

三个 build identity 与对应 run 的 identity 逐字节一致。A1/A2 identity 相同，B1/B2 identity 相同。A/B 的 source commit、源文件及 SDK/HexKL hash 记录一致，DSP flags 差异只有 `-DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE`；Host/DSP ELF 与生成的反汇编/符号 hash 不同（预期）。

| 记录 | SHA-256 |
|---|---|
| A identity | `37589511fb525ea352238b1f81c7a3669c034ef6bf96aaef4feea34b93485db1` |
| B identity | `faeead687578fb0af515758554684287762c550ebbe7e34f77d3e96bbe39c207` |
| profile identity | `d98be877a8deb60562535c5c158fd950040f00f850a69fe643368ad67dd3d324` |
| memtrace identity | `7b840f35dfd1003b7e4dd4e16192fe527fe4bab4eee6eaaa3cdb89051391c46a` |
| 独立 profile.tsv | `33ee7a752b5caaf6ba66b3459c4ea4cdd434c72c1768238e120d36ccc66574f3` |

上一轮会话文件 `fixed_block.c/h`、`fixed_project.c/h`、`fixed_attention.c/h`、`fixed_prefill_softmax.c/h` 的实际 SHA 均与本轮 identity 匹配，因此本文可引用这些文件审查调用链。它们不计入上述包内一致数。特别是 `fixed_project.c` hash `8e6d5654ccbeafefdda1534270084ff5c233e8340c4a03543ac37fcf548ae36b`，`fixed_block.c` hash `e8c4f69da0fbebd9701eb0e1f119fccd582ebe90718566423f05a9d8ac453b4a`，`fixed_prefill_softmax.c` hash `cd5fcd60085750c17ab4633414a47ae769eda8e9e23ec940bb2464ccc0d3e703`。

六个 run 的 `inputs.sha256` 与各自 `device-inputs.sha256` 相同；四个数据文件（fixed_weights.bin、fixed_t512.bin、hidden_short.f32、hidden_next.f32）的记录 digest 在所有 run 中相同，且在 213 条资产 manifest 中可找到。Host/DSP ELF digest 因 variant 不同而变化，所以不能简单比较整个 inputs.sha256 文本来判断输入是否相同。设备 serial hash 与 transport 记录一致。runner 的 transport 1 指 ADB transport，steps.tsv 的 transport=0 是调用状态字段，不混用。

原始数据文件、ELF、独立 CPU 参考及设备最终输出 Tensor 不在包内，无法重新 hash 或逐字节对照。报告引用的 `source/t512-proj-nostage-colouter-abba-20261218.tar.gz` digest `905022fe90223045a599e5fc701ce905c4056b72f8d4080ce1c56c9aa9135459` 与 manifest 登记一致，但该嵌套归档本体不在包内。manifest 是仓库资产登记表，不是 review bundle 逐文件清单。不能宣称整个 manifest 已验真。现有证据足以确认性能记录和已包含源码的绑定，但不足以证明完整可复现构建及所有输出的独立精度验证。

## 2. 候选 Variant 冻结

SDK 6.6.0.0、HexKL 1.0 beta.2；DSP `-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize`。实际 build identity 的 fixed T512 宏（省略 `DECODER_BLOCK_FIXED_T512_` 前缀）：

```text
AV_PREFIX AV_BLOCK_LUT AV_PANEL AV_ZP0 AV_EPILOGUE_HVX KV_PANELS
PROJ_PRECOMPUTE PROJ_INTEGER PROJ_CACHED PROJ_BLOCKS32 PROJ_HVX PROJ_NO_STAGE
QK_INTEGER QK_BLOCK_LUT SCORE_LUT QK_SCORE_FUSE QK_WORKSPACE_OPT
SWIGLU_INTEGER SWIGLU_HVX SWIGLU_PARALLEL
ROPE_MAP ROPE_COS_INTEGER ROPE_SIN_INTEGER ROPE_ADD_INTEGER ROPE_HVX
PARALLEL_ROWS INPUT_HVX INPUT_ENCODE_HVX INPUT_PARALLEL
FFN_GROUP=4 RMS_HVX ADD_HVX
```

另外 `DECODER_BLOCK_QNN_ALIGNED_FIXED_A16`、`DECODER_BLOCK_FIXED_T512`、`FIXED_THREADS`、`FIXED_PREFILL_SOFTMAX`。`PROJ_TILE_FUSE`、`PROJ_DIRECT`、`FIXED_HMX_PROJ`、`RMS_HVX_SUM`、`SOFTMAX_DIRECT_LOOKUP` 未启用。不要把这些分支归入 399ms 候选。Profile 及 MEMORY_TRACE 是独立构建，不用于 no-profile 最终结论。

## 3. 原始性能复算

过滤 `rep=1..5,L=0,T=512`，以 `(end_ns-start_ns)/1e6` 得 wall ms；对 A1+A2、B1+B2 分别合并原始样本再取中位数。`runs/proj_nostage_abba/{a1,b1,b2,a2}/prefill/raw/steps.tsv`。

| arm | n | min | p50 | max |
|---|---:|---:|---:|---:|
| A1 | 5 | 406.258281 | 417.021302 | 418.955417 |
| B1 | 5 | 395.685261 | 397.817135 | 398.896354 |
| B2 | 5 | 399.707187 | 401.080521 | 403.580521 |
| A2 | 5 | 411.130886 | 415.730729 | 418.812604 |
| A pooled | 10 | 406.258281 | 415.743802 | 418.955417 |
| B pooled | 10 | 395.685261 | 399.301771 | 403.580521 |

节省 16.4420315 ms (3.954847%)，1.041177x；全部 B 样本严格低于全部 A 样本，最小跨组间隙 2.677760 ms。400ms 是 p50 里程碑，不能写成所有样本均 <400ms 或正式 SLA。未锁频、无客户端投档，保留 ADVISORY。此次宏同时改变去 stage 与 col-outer，ABBA 只能归因组合收益，不能拆出各自收益。

相对历史 R4 593.016ms：-193.714ms / -32.666% / 1.485x；相对 R2 1645.857ms：-1246.555ms / -75.739% / 4.122x。这是历轮候选比较，不是同一条件的因果分解。单个 block 的 T512 不得宣称完整模型 token/s。

ABBA 及独立 profile 5 个 run 各有 6 个 rep，每 rep 两个调用（prefill + next）；原始 steps 共 60 条成功调用记录（含预热），其中 30 组 prefill/next 序列，与报告的 180 张 hidden/K/V 最终输出计数相符。原始字节不在包内，因此 byte-exact 为 REPORTED，而调用状态与提交长度成功为 VERIFIED-ARCHIVE。A pooled next p50=19.653750ms，B pooled next p50=19.496745ms，仅适用于 L=512 的后续调用；不能代替 short/long decode 正式验收。

### 3.1 独立 Profile

`runs/proj_nostage_abba/b_profile/prefill/raw/{steps.tsv,profile.tsv}`：host wall min/p50/max=396.296458/398.136614/399.443542ms。QTimer 19.2MHz，rep1–5 独立 p50。`fixed_profile.h:1–14` 定义字段层次。

| Exclusive stage | p50 ms | Nested field (p50 ms) |
|---|---:|---|
| PROJECT | 114.802 | QKV_BIAS_WORK(HMX相关) 63.635；ROPE_WORK(Projection requant) 51.025 |
| PREP (RMS) | 70.651 | 未提供 reduce/normalize/fallback 子项 |
| QK_WORK | 54.530 | ROPE_SWAP_WORK(API) 0.294；ROPE_SIGN_MUL_WORK(readback API) 1.619；ROPE_COS_MUL_WORK(code-domain) 35.737 |
| SWIGLU | 40.057 | 无独立 LUT / multiply / fallback 分项 |
| MIDDLE | 39.487 | INPUT_CHECK 3.108；INPUT_ENCODE 19.397；RESIDUAL1 8.302；RESIDUAL2 8.682 |
| SOFTMAX_WORK | 24.763 | 含 AV panel packing |
| BIAS_ROPE | 19.650 | RoPE（不要与 ROPE_WORK 混淆） |
| AV_WORK | 13.986 | PACK 4.198；HMX API 0.224；READBACK API 0.374；REQUANT 7.967 |
| COMMIT | 12.920 | 最终 stage/外层 cache commit |
| KV_CONVERT | 2.891 | |
| ATTENTION (QKV bias) | 1.563 | |
| SCALE_MASK_WORK | 0.000 | 已融合 |

每一 rep 按互斥字段相加，再对总数取 p50，得到 DSP exclusive lap p50=395.165938ms；不要相加独立 p50。QK 同轮扣除三个 nested 字段后 p50=16.850885ms，属于未拆解的 wall 余量，不能直接归为 HMX busy 或 DDR stall。HMX API tick、readback API tick 与硬件 PMU active cycles 不等价。

### 3.2 历史隔离实验（REPORTED）

本包 `docs/fixed/evidence/` 中记录：Input Encode 594.199→551.639ms；SwiGLU 551.548→499.195ms；KV_PANELS 报告约505.7→486.1ms；QK_WORKSPACE_OPT 484.787→416.570ms；单线程 TILE_FUSE 410.889→417.738ms (+6.849ms)。这些前序实验原始 run 未在本包中，按 REPORTED 保留，不进行重复归因。RMS_HVX_SUM 1234.811→1229.806ms（历史 -0.405%，样本范围重叠），PREP 70.512→62.384ms，当前未启用；不能把整数 reduction 直接视为主要热点或已经证明有显著整体收益。

## 4. R4 对齐矩阵

| R4 ID | R5 状态 | 依据 |
|---|---|---|
| P1-01 source identity | PASS（已提供文件）/ PARTIAL（完整证据） | 包内 0 mismatch，仍缺 ELF、资产、部分原始证据 |
| P1-02 RoPE sign map | VERIFIED-STATIC + REPRO-HOST PASS | `fixed_prefill_kernels.c:631–651,841–917`，LUT 按 map_sign_low/high 绑定；本次运行 `test_r4_rope_mixed_sign.c` 成功 |
| P1-03 RMS Guard | PARTIAL | magnitude guard 已存在，反例被排除；无完整 qf32 误差证明/实际回退计数 |
| P1-04 正式验收 | BLOCKED | 180 张最终输出 byte-exact、42/42、114 函数一致为报告结论；原始张量、测试日志、short/long、锁频、QNN dump 仍缺 |
| P2-01 QK | PARTIAL / candidate | 54.530ms；融合 LUT 和 workspace 已实现，仍有标量查表和复制 |
| P2-02 SwiGLU | candidate | 40.057ms，Q32 HVX 乘法已实现 |
| P2-03 Input Encode | candidate | 19.397ms，guarded reciprocal 已实现 |
| P2-04 Workspace/GQA | PARTIAL | KV_PANELS + QK workspace 已用；AV 动态分配仍有 |
| P2-05 Projection fusion | REJECTED (single-thread) / PASS (NO_STAGE ABBA) | 保留 4-worker 的改造有实测收益 |
| P2-06 RMS | OPEN | 70.651ms；不要无证据收紧 0.125 guard |
| R2-P2-01 whole-vector | DEFER | R3 22/202752 为历史报告，不自动套给 NO_STAGE；新直写计数存在缺口 |

## 5. P1 Findings — 晋级前门禁

### R5-P1-01 — NO_STAGE 失败原子性与 QK 直写 API 契约需要明确/测试

**状态：VERIFIED-STATIC（当前内层直写结构合理；生产失败路径 NOT RUN）。未发现当前固定形状正常调用的确定错误。**

源码 `fixed_prefill_soa.h:141–231`：新 direct helper 明确 non-transactional；在某个 tile 的 exact fallback 返回错误之前，已经可能写入其他列或行。旧 `project_soa_blocks` 保留 staging API。`fixed_prefill.c:335–355,566–610` 中直写仅用于私有 `p` 的输出数组，`fixed_pool_prefill_rows` 完成后才返回。

匹配 SHA 的 `fixed_project.c:98–135,349–374` 证明：4 个 worker 按连续行区间划分；主线程 part0 + 3 helper；等待全部 done 后检查 status，栈上 work/context 不会在正常返回前失效，HMX sum 也不会被下一次投影覆盖。行宽为 128/896/4864，均为 64 个 U16 的倍数；各 worker 输出范围互不重叠。当前调用不需要额外 global barrier。

`fixed_prefill.c:975–1011` 在任一 tile 失败后先结束 attention panel scope，再返回；只有成功时复制 all_hidden/key/value 到外层 stage。匹配 SHA 的 `fixed_block.c:906–948` 在 prefill 成功前不写最终输出和 b->length；后续 cache commit 代码没有错误返回分支。因此当前结构具备外层失败原子性的静态依据，**不能因为私有 Buffer 被部分写入就判为外部输出损坏**。

仍有另一个 API 边界：`fixed_prefill_hmx.c:2122–2176,2187–2195` 的 QK_WORKSPACE_OPT 将 `fixed_prefill_hmx_qk_score`（header 102–107 对外声明）从 stage 后提交改成直接写 score。当前调用者 `fixed_prefill.c:769–773` 传私有 `p->score`，安全依赖外层 commit；若其他调用者把它当失败不修改输出的 API，行为会变。`qk_cache_codes` 1446–1466 只以 table 指针 + multiplier + offset 识别缓存；同地址改写 table 会使 LUT hit 用旧内容，miss 用新内容。当前 score_table 在 create 时构建后不变（prefill.c:304–311），所以这是通用 API 契约风险，不是已复现当前模型误差。

**执行要求**：明确 internal direct vs public transactional QK API；若保留 public direct 则文档显式声明非事务性及 table 65536 entries、不可变生命周期、exclusive ownership，或者通过 generation/invalidation 实现可变表支持。不改变 hot path 原有数值。确认所有调用点、输入所有权及重复调用/错误重试语义。

**验收**：对早/中/晚 worker 故障、exact fallback 失败、QK pack/readback 失败进行 real/simulator fault injection；外层输出 sentinel、KV contents 与 length 不变，全部 worker 完成，重试结果等于干净 session。Fake pipeline 的 stage_gate 测试不能代替真实 direct kernel 失败注入。测试 pointer 复用、不同 score_table 内容、causal poison、dump 路径。明确外层 API 是否允许 alias/reentrant session；禁止并行访问同一 prefill context。

### R5-P1-02 — RMS 与 Input 的 qf32 Guard 误差上界仍未闭环

**状态：PARTIAL；没有证实 399ms 模型的真实差异。**

RMS `fixed_prefill.c:288–301,434–485`：gamma/bias 预转 float，row_scale 转 float；qf32 估计后检查 fractional (0.125,0.875)、estimate (0.125,65534.875)、abs(product)+abs(bias_f)<131072。旧 R3 大数抵消反例被 magnitude guard 排除，但通过该条件并不自动证明任意合法参数误差 <0.125。`tests/fixed/unit/test_rms_hvx_guard.c` 有针对旧反例、极值、ADD offset 的测试源码，本次未执行真实 HVX。

Input `fixed_kernels.c:76–134` 类似，保持原 low/span（float）和 Scalar Double Oracle，用 `(x-low)*inv_span+0.5` 的 qf32 估计与 magnitude guard，逐 lane 回退。这是新共享数值契约，不能仅由最终 180 张输出通过推断所有输入正确。

**执行要求**：针对实际 V73 qf32 转换、舍入、subnormal/FTZ、NaN/Inf、saturation 语义建立误差传播证明；若只支持固定模型参数域，在 prepare 阶段显式验证并绑定范围（input scale、root、row_scale、gamma、bias、output scale、offset）；不满足则使用原 oracle。验证 guard 所用 magnitude 自身的舍入误差，特别是 bias 缩放抵消、reciprocal 转换、逐步 qf32 操作、float→integer 行为。不要直接把 IEEE binary32 的 u=2^-24 假定为 Hexagon qf32 指令保证，须有 SDK/PRM 和实测支持。

**验收**：独立目标代码逐码值对照，覆盖真实模型各层 encoding、边界、极小/极大合法值、饱和、正负 gamma、抵消、half/integer 边界；统计 accept/reject、false_accept、necessary/conservative fallback、fallback ticks；false_accept=0，并提供可审查的误差上界。有限样本零差异不等同数学证明。未完成前保留现有 conservative guard，不准凭统计缩小裕量。

注意 RMS_HVX_SUM 未启用。其整数 square sum 数学上等价，但 FP64 原始逐元素求和/scale 乘法顺序已改变；`fixed_prefill.c:400–426,482–485` 的 fallback 复用新 root，未必恢复原 Oracle root。未来若启用，须证明 root 差异被误差界覆盖，或失败 lane 的 exact 路径重算原 root（可每行最多一次）。不能用当前候选的结果证明该实验分支精度。

### R5-P1-03 — 正式验收、栈与原始输出身份闭环

**状态：BLOCKED / REPORTED。**

归档 `builds/*/stack-audit.txt` 可核实静态报告：

| variant | main used / budget | main remaining | worker used / budget | worker remaining |
|---|---:|---:|---:|---:|
| no-profile | 6304/8192 | 1888 B | 3248/4096 | 848 B |
| profile | 6768/8192 | 1424 B | 3248/4096 | 848 B |
| memtrace | 7712/8192 | **480 B** | 3248/4096 | 848 B |

静态 chain 末端存在 external `vsnprintf@plt` / `floor@plt`，不表示所有外部调用栈帧均已算入。memtrace 主链余量仅 5.86%，任何新局部数组、vector spill、诊断计数都应重新审计。不要简单增栈来掩盖压力；必要时将大 workspace 移出栈并明确线程 ownership。真机 canary/high-water 或 SDK 支持的实际栈检查需补齐。

报告声称 180 张最终输出逐字节一致、common.test_build_contract 42/42、dynamic 114 normalized functions 一致；本包无输出/Oracle 原始 bytes、对比逐文件 digest、完整测试输出及 dynamic 两份反汇编。现阶段只能报告 REPORTED，不能重新认证 PASS。next step 成功不能覆盖 short/long decode、异常、cache 连续性和 QNN 节点级对比。

**验收**：冻结 source+flags+工具版本+ELF+inputs 的全套 identity；归档 device outputs、独立 CPU oracle、每张比较记录/sha256，且节点 dump（至少 RMS1/RMS2、Q/K/V、QK/probs、AV、SwiGLU product、down、hidden/K/V）核对明确编码及布局；QNN dump 与独立 CPU oracle 分别报告。完整运行 short/long/next、异常/因果变异、真实 HMX/HVX、构建契约、dynamic diff、stack 测试。锁频/有效频率/热状态/客户端投档采集需要设备所有者明确授权，无授权继续 ADVISORY。所有 P1 关闭并经过用户同意后才晋级默认。

## 6. P2 Findings — 独立实验与维护 Backlog

### R5-P2-01 — NO_STAGE 实际仍分配 2.375 MiB，非并行宏允许静默无效

**VERIFIED-STATIC。** `fixed_prefill.c:65,169–171,215–219,603–625`：project_stage 字段、分配、释放仍只受 PROJ_DIRECT 控制；NO_STAGE 的 worker 不使用它，但 create 仍为 `FFN_ROWS*FFN` 分配。当前 FFN_GROUP=4，256×4864×2=2,490,368 B=2.375 MiB。NO_STAGE 消除的是 6,488,064×2×2=24.75 MiB 逻辑 stage copy 读写，不是减少 24.75MiB 常驻内存；当前 2.375MiB 也尚未释放。

`scripts/build.sh:119,197–198` NO_STAGE 未要求 PARALLEL_ROWS；`fixed_prefill.c:340–342` 直写只在 parallel worker 分支，`611–625` 非并行仍用 staged SoA。构建允许一个名义 NO_STAGE 但实际仍 stage 的组合，影响 benchmark identity；不表示当前 4-worker 候选失效。

**任务**：明确 NO_STAGE 必须 PARALLEL_ROWS（并在 C 侧防护，或实现并测试 serial direct）；与 TILE_FUSE 互斥；保留公开 transactional API。选择在当前专用 variant 中移除 stage 的分配/释放/字段/工作描述依赖，或保留明确按需的诊断 fallback。同步 `FIXED_PREFILL_CREATE_STEPS` 和 allocation failure 注入。可附带检查 `p->qk` raw QK buffer 896 KiB 在 fused non-dump 路径是否确实完全无引用；单独变更以保留 dump 支持。

**验收**：build contract 正负组合（NO_STAGE+/-PARALLEL_ROWS、TILE_FUSE、DUMP、FAKE 等）；分配记录和 create fail-each-step 逆序释放；4-worker 正确性和 no-profile ABBA。报告 RAM workspace 实际峰值，不将逻辑流量算成容量。优先作为小范围工程修复，不期待大 wall 提升。

### R5-P2-02 — 新 direct 路径 Fallback 统计覆盖回归

**VERIFIED-STATIC。** `fixed_prefill_soa.h:115–132` 原 staged helper 记录 vector good/bad；新 direct `218–225` 无对应 `fixed_prefill_project_stats_record_vector`。若直接调用该 helper 的诊断版，正常向量不会记录，fallback 的 scalar counters 却可能增加，分母无效。生产 parallel 宏本来与全局 `FIXED_PREFILL_PROJECT_STATS` 互斥 (`fixed_prefill_kernels.c:43–47`)，所以不能简单把该全局宏打开给所有 worker。

**任务**：单线程 target probe 调用 direct helper 本身，或新增 per-worker 私有计数/汇总；覆盖 all-good、one-bad、all-bad、unaligned。保持诊断版与性能版分离，验证 6,488,064 codes/202,752 vectors 的分母（仅真实全量形状且全部使用 vector path 才成立）。历史 R3 22/202752（0.010851%）不是 R5 新路径的实测值；在无新证据前不做 lane-level projection 重构。可提取共享 Q40 vector helper 避免 staged/direct 数值逻辑长期漂移，但先用差分测试保护，不要无目的重构。

### R5-P2-03 — Projection 最大热点：col-outer 仍有栈回读，研究小分块而非串行 Tile Fusion

**VERIFIED-STATIC + HYPOTHESIS。** 当前 PROJECT 114.802ms，其中 requant 51.025ms、HMX wrapper 63.635ms。`fixed_prefill_soa.h:181–187` 将 correction/m0/m1/m2/valid 外提至 col loop，减少源数组重复 load。每个 FFN operator 的 SoA 大小 4864×5×4=95 KiB，全部 7 projection 合计247.5 KiB。不能说全量参数都在寄存器内驻留。

真实 `builds/noprofile/disassembly.txt` 的 `fixed_prefill_requant_part` 起始 0x9388；0x9614–0x9650 读取 SoA 并写入 stack 向量槽（如 0x9620 `vmem(r29+#0x3) = v30`、0x9628 `vmem(r29+#0x4) = v0`、0x9644/0x9648）；row inner loop 0x9654..0x9834 在 0x9668/0x9674/0x9698/0x96b0 重新从这些槽加载向量。说明 compiler register allocation 产生 spill/reload。0x9814 pack 后 0x9820/0x9824 predicate store、0x9834 row backedge，也表明 64-byte 输出块不是单条无条件完整 128B store。不能用源码外提断言寄存器/L1 traffic 已消除；也不能直接把这些指令量当 stall cycles。

**实验 A**：在同一 direct 版本比较 row-outer、col-outer、small row-block（如 4/8/16 行）与 64-output tile（先独立测编译压力）。保持相同 worker 数和数学契约。观察 4/8/16 行的访问局部性、stack spill/load、64B→128B store 组织是否值得。不得预设某布局必快；当前 row stride FFN partial=19,456B，codes=9,728B；不同 K/N 对 cache locality 影响不同。按 q/k/v/o/gate/up/down 分别记录，以实际 operator shape 选择策略。比较 no-stage row-outer vs col-outer 隔离组合收益。

**实验 B**：HMX wrapper 63.635ms 按 activation packing、weight staging、clear、K-loop、readback/merge、completion 分解。不要把 63.635ms 当 HMX busy。先测 K/N tile、GQA/FFN group、VTCM 预算，再考虑异步 HMX producer + 4-worker HVX consumer 的 ring/ping-pong。原单线程 TILE_FUSE 410.889→417.738ms 已拒绝；不再复现同一路线。流水线必须定义每个 partial tile 所有权、completion、backpressure、error drain/join、DMA/cache 语义，证明 worker 不读取被覆盖的 HMX 输出，最终 commit 仅在全部完成后发生。

**验收**：所有输出逐码值对照，fallback 计数等价，target disassembly/stack、独立 microbench + ABBA。若收益小于实际波动或栈空间不足，保留当前 baseline，不晋级。

### R5-P2-04 — RMS 70.651ms：先解决 Guard/Fallback 成本，不优先重复 reduction 实验

**VERIFIED-ARCHIVE + HYPOTHESIS。** RMS_HVX_SUM 历史实验报告 reduction 仅减少约8ms，整体收益 -0.405%，且未启用在当前构建；该旧报告称约28% lane 回退，当前实际 ratio 未重新采集。现有 fractional guard 直接拒绝区间两侧（理论均匀分布下约25%，非实际数据），还拒绝饱和 lane。内层每个失败 lane 调用精确 Double normalize + division + floor。若将主路径完全向量化，fallback 成本可能主导。

**任务**：复用 P1-02 误差证明，统计 reject reason（boundary/magnitude/nonfinite/saturation），区分 necessary 与 conservative fallback；每行/通道计算有证明的绝对误差 bound，而非直接把 0.125 改成 0.01。对于确定落在 clamp 区间之外的值，只有当整个误差区间都映射同一饱和值才直接输出；边界不确定时回退。候选 `root` 与 Scalar Oracle 一致前不得采用新 reduction。尝试在可靠误差域内以定点/向量 normalize 缩小 fallback，保持 floor。

**验收**：数学证明、目标边界/随机/真实 dump 差分、计数/时间隔离；记录 RMS1/RMS2 分别的 reduction/root/output/fallback。不要假定 RMS 可全部消除；设定实验目标如 PREP 减半，仅作为预算而非承诺。

### R5-P2-05 — QK 54.530ms：查表仍标量，可研究更直接的数据域映射

`fixed_prefill_hmx.c:1477–1549` 的 qk_readback_lut 已做整向量范围检查，随后将 32 indices 写至栈并 scalar gather，4-lane 展开；QK code-domain p50 35.737ms。当前所有 lanes（包括 masked tail）参与整向量判定，可能使可见部分进入慢分支，正确性上仅写 count 个可见元素。`qk_backend:1814–1819` 还逐行复制 Q head、标量求 Q row sum。

**任务**：先补真实 block min/max、LUT hit/miss、whole-vector hit、尾部影响、QK pack/sum/copy/wait wall，避免从 API tick 推断 HMX 利用率。对于当前 qk multiplier+score_table 的复合映射，分析单调性、平台区间、分段整数或更小的精确 LUT；只有经完整有效 block-domain 验证的映射可以替代查表，不允许跳过两个量化节点。QK 可能适合 head-major Q layout + HVX row sum/packing 合并，必须核对 RoPE layout、GQA h/7、raw dump、causal 可见长度。避免为了 QK 的单项 microbench 破坏其他算子。

**验收**：逐块范围外 fallback，所有 causal 长度 1..512（特别 31/32/33、63/64/65），mask poison、QK raw dump 与融合 score 的独立 oracle；确认 table 版本/缓存契约（P1-01），完整 no-profile ABBA。旧 QK trace 时间不能作为物理 busy 基准。

### R5-P2-06 — SwiGLU + Softmax：剩余标量 LUT/packing

`fixed_prefill_kernels.c:1050–1080` 已使用真正 Q32 HVX multiply，但 `1072` 仍执行每 64 lane 的 scalar table lookup（完整 65536 U16 entries=128KiB）。每个 T512 block 有 2,490,368 SwiGLU 元素。当前 40.057ms，不应再称为上一版伪向量化。`rope_mul_hvx_32` 共用（697–765），保护 Q32 舍入与异常 lane fallback。首先测 LUT gather、Q32 算术、fallback 的分别成本。若研究压缩/分段 LUT，需对 65536 个 gate code 全表逐码验证，不能在 strict path 用近似 SiLU。

哈希匹配的 `fixed_prefill_softmax.c:60–95,144–168` 显示最大值和 normalize 已向量化，但 exp lookup/sum 以及 AV panel packing 是 scalar；`SOFTMAX_DIRECT_LOOKUP` 已有实现、当前未启用。可先单独 ABBA 评估全表 zero-tail 与 range check 去除的 tradeoff（128KiB LUT footprint vs branch），再研究 pack 与 probability normalization/sum 融合；保留 causal zero padding、布局与 probability sum。现有 probability 算法的舍入精确性不可更改，不直接套普通 softmax。对于当前 `FIRST_WEIGHT=32768`、每个 p=floor(65536*w/sum) 后饱和，合法表 `0<=w<=32768`、sum>0 时有 sum(P)<=65536，可作为 AV ZP0 位宽证明的前置条件；外部任意 panel 不自动满足，必须验证生成器/接口契约。

### R5-P2-07 — AV 运行期分配、Commit 和输入残余热点

`fixed_prefill_hmx.c:1952–1962,2102,2355–2391` AV matrix/packed/stage 仍 malloc/free，AV_PANEL 已避免 activation 临时分配，ZP0 已避免 prefix。当前 AV 13.986ms，非主要热点；可先移到 create workspace，保留外部 staging 和事务性 API。COMMIT 12.920ms 含 `fixed_prefill_run` 私有 all_*→stage 复制和 `fixed_block_run:924–947` 的 public KV/hidden 写入、stateful encoding 下的 K/V 窄化、K sum。不能简单删除 cache 转码，因为 prefill 和 stateful encoding 可能不同。先分解 commit wall，只有证明 encoding/布局兼容且失败原子性仍成立才做共享缓冲/直接 commit。Input Encode 已 19.397ms，不再是旧的60ms；当前优先统计 guard/fallback，避免与 PREP 合并计时。

## 7. MEMORY_TRACE：逻辑搬运与工作集

`runs/399ms_memtrace/prefill/raw/memory-stages.tsv` 实际 192 数据行（6 rep × 8 tiles × 4 stages，含表头共193行）。rep1 汇总如下，单位 MiB（2^20）。这些计数来自指定 packing/copy/readback 代码，不是 PMU/实际 DDR traffic 或峰值 VTCM。

| Stage | activation_write | weight_write | readback | total |
|---|---:|---:|---:|---:|
| QK | 0.875 | 1.96875 | 15.75 | 18.59375 |
| AV | 3.9375 | 1.96875 | 3.5 | 9.40625 |
| Score / Softmax | 0 | 0 | 0 | 0（未记录，不代表无内存访问） |
| total | 4.8125 | 3.9375 | 19.25 | 28.0 |

rep1 stage 时间 QK=54.620208ms，score=0.000313ms，softmax=24.848125ms，AV=13.732135ms。memtrace profile QK/softmax/AV 独立 p50 分别 54.623/24.571/13.824ms，独立采集不混入 no-profile。KV panels 增量 packing 降低重新构建成本，但上述 HMX weight staging/readback 逻辑字节总量仍与 R3 的 28 MiB 相同（计数范围一致时）；不能从运行时改善推断带宽同等下降。Readback 占已统计字节 68.75%，仍需区分 VTCM/HMX 输出传输与 DDR。

## 8. 本轮实际 Host 测试

实际在 x86 Host 使用 gcc -O2 -ffp-contract=off、function/data sections、--gc-sections，未模拟 Hexagon intrinsics。

1. 用本包 `tests/fixed/unit/test_r4_rope_mixed_sign.c` 与 `fixed_prefill_kernels.c` 编译，启用 ROPE_MAP/ROPE_HVX/ROPE_COS_INTEGER/ROPE_SIN_INTEGER/ROPE_ADD_INTEGER（无 __HVX__），运行输出 `R4_ROPE_MIXED_SIGN PASS`。包含混合 sign、uniform real sign in-place、旧 ±1 LUT API。R4 旧反例已闭环 Host scalar path；target HVX 未重跑。
2. 自建 Host direct-vs-staged 测试：R=64,N=128，64 轮，共 524,288 codes；交替 aligned/unaligned partial，随机 int32 partial、合法 correction、Q40 multiplier。启用 PROJ_PRECOMPUTE/INTEGER/CACHED/BLOCKS32/HVX/NO_STAGE（无 __HVX__），编译并运行结果 `HOST direct vs staged PASS: 524288 codes (scalar, alternating aligned/unaligned)`。此测试只验证新 direct 的 Host scalar 路径与旧 staged scalar 一致，不是独立数学 oracle、更不是 col-outer HVX 路径验证。已提供的真机报告为独立层级证据。未执行全项目构建、设备故障注入、QNN dump 对照。

复现命令（在归档根目录，D=src/fixed/dsp）：

```sh
D=src/fixed/dsp
cc -O2 -ffp-contract=off -ffunction-sections -fdata-sections -I"$D" \
  -DDECODER_BLOCK_FIXED_T512_ROPE_MAP -DDECODER_BLOCK_FIXED_T512_ROPE_HVX \
  -DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER \
  -DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER tests/fixed/unit/test_r4_rope_mixed_sign.c \
  "$D/fixed_prefill_kernels.c" -Wl,--gc-sections -lm -o /tmp/r5_rope
/tmp/r5_rope
```

Direct 测试源码见附录 A。执行时定义 `DECODER_BLOCK_FIXED_T512_PROJ_{PRECOMPUTE,INTEGER,CACHED,BLOCKS32,HVX,NO_STAGE}` 六个宏，链接同一 `fixed_prefill_kernels.c`，其余编译参数同上。实际目标路径及错误分支必须另用 SDK 和真机测试。

## 9. 下一阶段研发预算：从 400ms 向 300ms 探索（非承诺）

不要将各独立 p50 相加来预测整体 p50。以当前 wall 399.302ms 和各阶段独立中位数作为工程敏感度参考：300ms 需进一步节省约99.302ms。当前最大两项 PROJECT/RMS 的独立 p50 分别114.802/70.651ms；继续只优化 RoPE/AV 小热点不足以达到目标。一个用于决定实验优先级、不是预测的预算例子：Projection -35ms、RMS -35ms、QK -15ms、SwiGLU/Softmax/其他 -15ms，总预算约100ms。必须逐步用真实 ABBA 替换假设；若不能做到，不得修改精度门禁。

推荐执行顺序：

1. 冻结 399ms、补齐 P1-01/02/03 的正式证据；修复 P2-01 构建契约及实际 stage 分配，补齐 P2-02 direct path 诊断统计。
2. 并行两条独立研发线：Projection 局部 blocking/stack traffic + HMX wrapper 分解；RMS Guard 证明及 fallback 成本优化。各自使用相同 R5 基线，完成各自 ABBA 后再合并。
3. QK LUT/packing 与 Softmax/SwiGLU lookup 的隔离实验。先看当前 lane/row 统计，后改变布局/算法。
4. 若 HMX/SoA 并行 overlap 确有收益，设计 producer-consumer tile pipeline；不重新采用 single-thread TILE_FUSE。再考虑 AV workspace、commit、跨算子融合。

## 10. Execution Backlog / Definition of Done

| ID | Priority | 主 Skill | Gate / Deliverable |
|---|---|---|---|
| R5-P1-01 | P1 | npu-code-reviewer + hmx-kernel-engineer | API 生命周期与真实失败注入；输出、KV、length sentinel 与 retry |
| R5-P1-02 | P1 | quantization-engineer + hvx-kernel-engineer | qf32 误差证明、合法参数域、target oracle 差分、false_accept=0 |
| R5-P1-03 | P1 | npu-performance-engineer + reviewer | 原始输出/Oracle/identity、正式 decode/stack/CI、QNN dump 与设备条件 |
| R5-P2-01 | P2 | vtcm-memory-planner + reviewer | 2.375MiB 实际分配、宏白名单、fail allocation、raw QK workspace 审查 |
| R5-P2-02 | P2 | hvx-kernel-engineer | direct path counters 与 target injection，诊断版独立 |
| R5-P2-03 | P2 | hmx/hvx/performance | 保留并行，block-size/spill/packing 隔离 ABBA；拒绝重复单线程方案 |
| R5-P2-04 | P2 | quantization/hvx | RMS guard/fallback profile 与严格优化 |
| R5-P2-05 | P2 | hmx/hvx | QK 精确 LUT/packing/causal，QK 节点回归 |
| R5-P2-06 | P2 | hvx/quantization | SwiGLU/Softmax 精确 LUT/pack 隔离实验 |
| R5-P2-07 | P2 | vtcm/performance | AV workspace/commit 分解与失败原子性 |

每个性能 patch：单独 variant、同一 device/input/weights/route、相同温控/频率条件（未锁频标记 ADVISORY）、同等 warmup/reps 的 A1/B1/B2/A2，保留原始 steps/profile。归档源码哈希、构建 flags、ELF hash、disassembly、栈审计；记录每个 rep 成功状态和真实输出。性能回退或收益不显著时保持原 candidate，不因减少逻辑 bytes 而强制晋级。P2 不要求全部完成才保留 candidate；P1 及用户批准是晋级默认前的必要条件。

### Agent Handoff Template

```text
Finding ID / Status:
Evidence type (VERIFIED-STATIC / VERIFIED-ARCHIVE / REPRO-HOST / REPORTED / HYPOTHESIS):
Current commit / per-source SHA / route / flags / ELF hashes:
Problem / hypothesis / actual source evidence:
Numerical contract / input bounds / alias / lifetime:
Change summary and files:
Host test commands and results:
Hexagon compile and target test commands / raw result paths:
Exact oracle/node/QNN comparisons (independently identified):
ABBA A/B raw steps paths, min/p50/max, repeats, power/thermal condition:
Profile fields and nesting (no double count):
Memory capacity / logical traffic / stack budget / high-water:
Rollback variant and decision (retain / reject / promote):
Blocked / unverified / remaining risks:
```

## 11. 本轮审查边界

未修改生产源码；未重新执行 Hexagon SDK 或真机测试。通过归档哈希/原始性能数据、静态源代码、已绑定反汇编及两项 Host 测试形成结论。归档报告中的 180 张输出、42/42、114 函数一致性仍是 REPORTED，待原始证据补齐。不能宣称 QNN Bit-exact、全模型性能或 HMX/HVX 利用率。当前冻结 399.302ms 是有原始 ABBA 支持的性能候选。用户报告的 400ms 目标为 p50，已达成；未来 300ms 只是研发探索。

## 附录 A：本次 Host direct-vs-staged 最小测试

保存为 `/tmp/r5_direct.c`，如第8节命令所述编译。该测试有意不启用 `__HVX__`。

```c
#include "fixed_prefill_soa.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define N 128
#define R 64
static int32_t p[N*R+1] __attribute__((aligned(128)));
static int32_t mem[N*5] __attribute__((aligned(128)));
static uint16_t a[N*R],b[N*R],stage[N*R];
static struct fixed_prefill_project_channel ch[N];
int main(void) {
 struct project_soa soa; struct fixed_encoding out={1.0,-32768}; unsigned s=123; size_t total=0;
 for(int trial=0;trial<64;trial++){
  for(int j=0;j<N;j++){s=s*1664525u+1013904223u; ch[j].blocks=(int32_t)(s%100001)-50000; ch[j].integer_multiplier=(1ULL<<32)+(s%1000000); ch[j].multiplier=(double)ch[j].integer_multiplier/0x1p40;}
  for(int j=0;j<N*R+1;j++){s=s*1664525u+1013904223u;p[j]=(int32_t)(s%320000001)-160000000;}
  if(project_soa_prepare(ch,N,mem,N*5,&soa)||project_soa_blocks(p+(trial&1),R,N,out,ch,&soa,stage,N*R,a)||project_soa_blocks_direct(p+(trial&1),R,N,out,ch,&soa,b)||memcmp(a,b,sizeof a))return 1;
  total+=N*R;
 }
 printf("HOST direct vs staged PASS: %zu codes (scalar, alternating aligned/unaligned)\n",total);
 return 0;
}
```
