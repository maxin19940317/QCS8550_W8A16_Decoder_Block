# SM8550 W8A16 单层 Decoder Block · R16 Code Review

2026-12-23　|　QCS8550 / SM8550 · Hexagon v73　|　只读审查

**代码合入 CHANGES REQUIRED，生产发布 BLOCKED。** 保留 QK 四行打包、Softmax 四行调度与写回、输入检查去重及 KV 向量化这三组性能候选。建议把原生 qf32 作为单独的数值契约验收，保留可构建的严格参考路径。未发现可由本包确认的生产 P0。以下有 6 项 P1、4 项 P2。未修改工程、设备配置、阈值或正式台账。

## 1. 决策依据

- **RAW + REPLAY**　最终 MAX 组 T512 完整 RPC P50 为 **34.8515365 ms**，P95 为 **35.396979 ms**，同次 T1 P50 为 **6.4240885 ms**。TURBO 的单次运行包含 5 个有效重复，T512 P50 为 **38.361719 ms**。范围仅限单层，不折算整模型吞吐。
- **STATIC + MODEL**　fixed T512 编译会自动加入原生数值分支。发现负整数取整偏差、T1 复用新编码、AV 改变舍入顺序。已用工程标量函数和 Host 模型构造差异样例。需要在 v73 上验证这些样例，不能把模型输出当作芯片实测。
- **REPORTED**　归档声称三组改动对 ef01dca 的 36/36 一致。未提供原始张量、逐项哈希与比较明细。跨 fp64 与原生路径的差异不能用这项声明消除。R15 的 59.952 ms 与本轮 34.852 ms 算术上相差约 41.87%，其中包括更换数值路径。
- **验收边界**　交接文档将源码一致性、数值契约、动态路线反汇编及静态栈列为 PASS。此次只有部分源码匹配及时间数据可独立确认，完整验收仍缺证据。没有 R15 独立评审和各历史提交对象。上轮问题以 R14 可追溯条目及 R16 包内记录为准。

## 2. 原始时间复算

按每份 steps.tsv 的时间戳确认两轮 A1 B1 B2 A2 / A3 B3 B4 A4 顺序，检查无区间交叠。逐条验证 phase、rep、L/T、transport、status、magic、backend、workers、length、ok 和起止时间。24 份 ABBA 文件共 288 行，另有 TURBO 与标准诊断各 12 行，合计 26 份、312 行。排除每轮 rep0 后，MAX 每臂 20 次 T512 和 20 次 T1。P95 采用 nearest rank。时间单位均为 ms。

| MAX 对照组 | T512 P50 A → B | P95 A → B | 变化 | B 快于 A 的跨样本比较 | T1 P50 A → B | 同次两步耗时和 P50 A → B |
|---|---|---|---:|---:|---|---|
| QK 四行打包 | 41.209349 → 37.777266 | 41.754 → 38.235 | −8.33% | 399/400 | 6.448 → 6.577 | 47.669 → 44.322 |
| Softmax 四行 | 37.484036 → 36.107448 | 38.224 → 36.576 | −3.67% | 362/400 | 6.499 → 6.369 | 44.031 → 42.472 |
| Input + KV | 35.857006 → 34.851537 | 36.855 → 35.397 | −2.80% | 357/400 | 6.538 → 6.424 | 42.491 → 41.372 |

两步和按同文件同 rep 先加后取中位数，排除 RPC 间隔。400 次比较共享样本，不能当成 400 次独立实验或置信水平。QK 组 T1 上升 0.128542 ms（1.99%），两步和下降 3.347241 ms。仅凭当前样本不能把 T1 漂移归为噪声或 QK 直接影响。Softmax 同时改了调度、写宽、指数计算交错，Input + KV 同时改了检查、窄化和求和，只支持组合收益。各组增益不可相加。

**TURBO**　记录范围 37.838750–38.666927，T1 P50 6.843802，两步和 P50 45.203907。缺同批 ef01dca TURBO 对照，不能认定为同轮 ABBA 的 −7.836 ms。MAX 的旧值 40.741 同样是历史引用。

**Profile**　依据 fixed_profile.h:6–19、37–41，以 19.2 MHz 和 rep1–5 对每行 12 个互斥项求和后取中位数。ef01dca 标准诊断为 38.113854，配套 Host RPC 为 41.897084。探针诊断为 37.996771。标准 QK_WORK 6.316094，探针 QK_WORK 6.113385。按交接给出的字段别名，探针 Query Pack 3.921667，逐行占比的中位数为 64.15%。标准 PREP 4.151354、PROJECT 10.522187、SOFTMAX_WORK 4.874427、AV_WORK 1.789740、COMMIT 1.436927。不能把探针子项叠加到标准总时长。未见 034f5fb 的分段原始数据。下一次优化应先复测最终候选。

## 3. 阻塞发现

下文源码短文件名均相对 src/fixed/dsp，除非另列路径。Handoff 指 docs/fixed/review/R16_EXECUTION_HANDOFF_20261223.md。构建证据相对 build/r16-review-evidence-20261223。

### R16-P1-01　原生 RMSNorm 对负整数多减 1，通用 1 码误差界缺少依据

**OPEN · STATIC + MODEL · fixed_prefill.c:377–381、463–479、704–755，fixed_kernels.c:399–426**

两个半向量都对 est < 0 的元素做整数转换后减 1。即便估计值已经是精确负整数也会减 1。旧 guard 会筛掉靠近整数的情形，原生路径直接打包。取输出 offset = −32768、输入和输出 scale = 1，整行 896 元素。

| 触发条件 | 工程标量函数 | 原生算式 Host 模型 | 差值 |
|---|---:|---:|---:|
| 输入码全 0，输入 offset 0，ε=1，γ=1，bias=−1 | 32767 | 32766 | −1 |
| 输入码全 1，输入 offset 0，ε=2⁻²⁵，γ=2³⁰，bias=−2³⁰ | 32752 | 32768 | +16 |

第一例的 −1 精确可表示，错误来自负数修正条件。第二例属于允许参数范围内的相消压力测试，行比例转 float 后舍入到 1，乘加相消得到 0。两例均为算子级构造，没有证据表明现有 Qwen 权重触发第二例。修正负整数也无法消除第二类误差。

**修复和验收**　先确认 v73 转换指令的舍入约定。若截零，比较裁剪值与转整数后回转的浮点值，仅在前者较小时减 1。覆盖负整数、两侧相邻值、负零、饱和上下界和两组向量。对相消场景明确参数范围与误差预算，必要时选择性回退。用独立标量逐码对照；在证明前删除无条件“≤1 ULP”的承诺。

### R16-P1-02　T512 原生输入编码也进入同一构建的 T1

**OPEN · STATIC + MODEL · fixed_block.c:772–825，fixed_kernels.c:70–124、227–263，scripts/build.sh:335–369**

run_one 调用 fixed_encode_host_input，传入 hvx=0。该参数只选择有限性检查，随后两条入口都执行 fixed_input_encode_finite。启用 INPUT_NATIVE_QF32 且处于 normal_domain 时，896 个元素全部可进 64 元素循环。旧的区间映射和新式 float 乘加存在不同的舍入边界。

Host 例子取 scale=1、offset=−32768、x=−0.5001f。工程标量输出 32767，binary32 模型得到 32768。该例说明输入差异可能独立于历史 KV 产生。现有 next.hidden_out 的差异不能全部归给 Prefill 误差传播。仅在含默认 T512 栈的 fixed 二进制中讨论这一影响。

**修复和验收**　给 T1 和 T512 独立的编码选择。若两者都允许近似，显式登记两条契约。分别冻结相同的 KV 和相同的输入码，交叉运行严格/原生编码与严格/原生 KV 四种组合，逐级保存输入码、RMS1、next hidden、K 和 V。补半值两侧、BOS、最大有限数、NaN/Inf 和失败重试。

### R16-P1-03　精度路径跟随默认宏切换，节点 DUMP 无法直接验证该候选

**OPEN · STATIC + MODEL · scripts/build.sh:120–123、333–371、445–466，fixed_prefill_hmx.c:235–245、2744–2778，fixed_prefill_kernels.c:803–899、1299–1361，fixed_prefill.c:1483–1498**

普通 fixed T512 自动加入六项原生数值宏及并行 Add，构建身份仍显示 regression_default。T512_DUMP 排除了自动配置，按默认命令直接加 DUMP 将改变热路径。概率节点还会切出 AV panel 分支。仅比较 dump 版与 QNN 无法为实际运行版背书。仓库全局默认仍是 dynamic，二者需区分。

- AV 在 pe.offset=0 时直接把 centered 乘 float 比例再加偏置，跳过原有的分块截断和双重 floor。单个可见键、概率码 65535、中心化 V=1、multiplier=1/16、输出 offset=0，原式 4080，原生算式模型 4096。属于算法改变，不能仅用单精度舍入解释。
- RoPE 保留 by_cos/by_sin 实数范围钳位，未逐节点复现原始中间量化。SWIGLU_NATIVE_INT 分支实际执行 qf32 乘加。RMS 仍有参数域与行级回退。文档应明确各自适用范围。
- Handoff:63–75 报告相对 fp64 的最大绝对码差依次为 Prefill hidden/K/V 2/25/63，Next hidden/K/V 6/1/2。按所列分子分母换算，非一致率约为 4.95%、19.48%、2.43%、65.85%、4.69%、13.28%。原始数据缺失，无法复核 SNR、余弦、最大差或 36/36。建议同时报告反量化后去零点指标和码差分位数，明确 SNR 信号域。

**修复和验收**　拆分 strict 与 native 构建身份，保留显式可回滚的参考配置。调试开关与算法开关正交，在实际写回处旁路采样，对解包后的概率直接校验。比较采样开关前后的编译宏、节点布局和最终输出。由维护者明确每节点允许误差、非有限输入和饱和语义，补齐真实 17 节点数据及最终候选验收。不得通过放宽旧阈值使新路径自动过关。

### R16-P1-04　并行 Commit 使用两个不兼容的结构体，且存在提交前写入

**OPEN · STATIC · fixed_block.c:997–1033、1040–1044、1083–1115，fixed_project.c:537–571**

发送端定义局部 struct fixed_commit_work，接收端将 void 指针转换为独立的 struct fixed_commit_work_view 并解引用。同布局不保证两种 C 结构体类型兼容，优化编译存在有效类型风险。调度前已经 memcpy 到 b->keys 与 b->values。若 dispatch 拒绝，函数返回 RESOURCE 且 length 不推进，但内部缓存字节已变化。正常成功路径的 worker 当前固定返回 0。未在正常设备流程复现调度拒绝、外部输出泄露或已提交 KV 被破坏，切勿升级为已证实生产数据损坏。

**修复和验收**　全程使用同一个文件级结构体。完成所有可能失败的准入检查后再进入不可失败的发布阶段，或在 staging 内完成并行窄化。明确逻辑长度与物理字节的失败契约。注入 dispatch 拒绝、worker 失败、正常重试，对输出哨兵、KV、窄化缓存、列和与 length 做前后摘要对照，并用优化构建验证。

### R16-P1-05　构建、数值和设备验收链不完整

**OPEN · RAW + REPLAY + REPORTED · Handoff:12–17、41–50、78–90，identities/*.build-identity.txt:1–6，scripts/build.sh:460–466**

- 输入 r16-review-bundle-20261223.tar.gz，SHA-256 为 2b38fa5370ab03ad8742a825515331925b6a7d3e7c41832ffc026479eb545487。没有 .git。git-log.txt 与 git-diff-stat.txt 只能核对提交说明与文件统计。
- frozen-source.sha256 共 346 项，原包 27 项匹配，319 项缺失。按同路径哈希从 R14 补核 318 项后可核 345 项。tests/common/test_build_contract.py 未找到匹配版本，不能声称 47/47 独立复跑。归档 .agents 清单 130/130 一致，外部 artifacts 清单 236 项均缺原件。
- MAX 文件标记 034f5fb，source_commit 实为 ad1ee17；TURBO 和 dynamic 为 034f5fb；ef01dca-max 内为 2b8f278。脚本记录当时 HEAD，可能存在提交前工作树。MAX 与 TURBO 的可核文件各 29 项匹配（含历史同哈希 3 项），DSP flags 集合只差 corner。没有依据认定 MAX 跑错版本。旧 ef01dca 对当前快照有 8 项差异，符合版本有变化，旧源码无法复原。
- 每个身份文件均缺 2 个外部依赖和 6 个生成物，含 ELF、stub/skel、反汇编及符号。dynamic 可核 26 项，114 函数回归与静态栈 3776/2184 B 仅有声明。各臂没有独立身份绑定，未附原始张量、设备加载证明、正式 verdict.tsv 或运行高水位。

**修复和验收**　每臂关联快照、dirty diff、实际 flags、工具版本、ELF/输入/输出摘要、命令与退出状态。恢复缺少的测试与各阶段对照物，补动态反汇编、独立设备数值比较、正式 short/long verdict 和完整栈预算。性能日志可独立成立，不能代替数值与发布验收。

### R16-P1-06　AV 原生分支没有验证有符号 32 位行修正的取值范围

**OPEN · STATIC + DERIVED + Host UBSan · fixed_prefill_hmx.c:154–156、2714–2724、2744–2771、3482–3485、3549–3573**

普通 AV 入口求概率码之和，panel 入口直接读取 sums。原生分支将 p_total 转成 int32_t，与 128 + ve.offset 做有符号乘法。该分支检查 pe.offset、乘数及输出 offset，未证明或检查行和、ve.offset 和最终 centered 的范围。令 first=448、row=63，512 个可见概率码均为 65535，pe.offset=ve.offset=0。行和为 33,553,920，乘 128 得 4,294,901,760，超过 INT32_MAX。取 V=128 还能令低高平面的有符号点积均为 0，单独暴露修正项的影响。抽取同一 C 乘法表达式，GCC UBSan 报 signed integer overflow。

这是通用 AV 接口的非归一化边界输入。现有测试 tests/fixed/unit/test_fixed_prefill_attention.c:408–423 已使用 64 个全满概率码，尚未覆盖 512 项。未发现正常 Softmax 生成上述行，也未在 v73 复现整条调用。若放宽到任意概率码，单列最坏中心化值可达 33,553,920 × 255 = 8,556,249,600。

**修复和验收**　先验证 ve.offset 处于 [−255,0]，用 int64_t 建立行和、分平面重建、修正及 centered 的安全界。只让满足条件的行进入窄路径，其余走宽位计算或明确拒绝。不要只把乘法改宽再无条件窄化。对 dense 和 panel 两入口验证 256/257/512 个满码、V 的极值与零点、精确饱和行、伪造或过期行和，检查失败输出与状态。

## 4. 其他发现

| ID / 状态 | 位置与触发条件 | 证据和影响 | 修复与验收 |
|---|---|---|---|
| R16-P2-01 OPEN | fixed_prefill_softmax.c:447–455、473–477、571–577，四行入口收到 row0=SIZE_MAX−3 | MODEL 显示 row0+4 回绕为 0，且四行对齐检查通过。原生分支可能计算错误地址。fixed_project.c:216–226 当前只生成 0..60 的合法行首，未确认生产可达 | 改用 row0 > FIXED_AV_PANEL_ROWS−4。边界取 0、60、61、64、SIZE_MAX−3，非法时确保 panel 和 sums 不变 |
| R16-P2-02 OPEN | .agents/skills/npu-kernel-engineer/scripts/audit_hotloop_asm.py:184–205、243–248 | REPLAY 无法解析的输入与缺失函数得到 PASS、0 个函数、退出 0。嵌套循环同一条栈访问在函数级计 1 次、循环累加计 2 次。空覆盖可能误放行，排序偏向嵌套循环 | 必需函数与可解析 packet 分开判定，空集非零退出。按指令地址统计唯一访问，另列各循环包含计数。添加未命中、部分命中、嵌套与格式变化回归 |
| R16-P2-03 OPEN | README.md:139–155，Handoff:41–57、94–100，audits/034f5fb-hotloop-asm-audit.txt:3–30 | STATIC + REPLAY 表头将历代统一写为 288/288 EXACT，后两行采用不同参考。旧诊断与新候选混用。RoPE 函数 1.98 inst/packet，loop1 为 2.11。RMS 注释称零 spill，审计摘要报主循环 4 次，Softmax 另有循环报 1 次 | 分列版本、参考、原始样本数、测量层级。没有原始反汇编或 PMU 时，栈访存是线索，重同步与缓存行争用保留为假设。分别隔离任务划分、写宽及双路交错 |
| R16-P2-04 OPEN | fixed_block.c:981–997，fixed_prefill.c:1670–1688、1728–1734，tests/fixed/unit/test_fixed_prefill.sh:66–81 | STATIC 同时启用 INPUT_PARALLEL 与 FAKE_PIPELINE，常规无 mutation 时两层都跳过有限性检查，假流水线还忽略 input。因此 input 变体通过不能证明真实路径拒绝坏值 | 在测试构建中补足等效检查或专门链接实际入口。四分区首尾注入 NaN、±Inf，检查 NONFINITE、输出哨兵、KV 和 length，随后无污染重试 |

## 5. 十二项门禁和上轮问题

| 核查项 | 状态 | 本轮证据与负责方向 |
|---|---|---|
| 1 冻结快照 | UNVERIFIED（部分核对） | 27 项现场匹配，历史补核后 345/346。构建负责人补齐各臂绑定 |
| 2 默认隔离 | BLOCKED | fixed 自动注入原生路径，dynamic 身份部分可核，需独立反汇编比较 |
| 3 数值契约 | FAIL / UNVERIFIED | 负整数修正与通用误差声明需修订，设备误差分布待核。量化负责人落实 P1-01/02/03/06 |
| 4 Gather 与向量化 | UNVERIFIED | fixed_prefill_hmx.c:101–121、2967–3075 的 4×128 B 独立 scratch、Gather 和 vdeal 可见。QK 4 行发布前写入，ready_heads 采用 release/acquire。R14-P1-02 生产 32/64、尾部、混合 miss、缓存更新及 mutation 仍缺证据。核查 QK 全 32768、SwiGLU 全 65536 索引和乘前码值 |
| 5 生命周期 | PASS（局部 Host）/ UNVERIFIED（设备） | fixed_prefill_hmx.c:1021–1045、1174–1197 保留解锁和回收失败的所有者。service_fixed.c:226–239 的销毁失败可重试。R14-P1-01 真实四层故障覆盖待补 |
| 6 Join / DMA | UNVERIFIED | fixed_project.c:403–438 在 join 返回两类允许状态后清理。fixed_prefill_hmx.c:984–1025、1547–1560 跟踪 DMA 静默。Host 投影 TSan 通过，不覆盖 QuRT、DM0 或设备可见性 |
| 7 Host 与提交 | BLOCKED | fixed_call.h:139–164、320–357 区分 REJECTED / UNKNOWN / ENGINE_FAULT，fixed_block.c:962–971 保留已提交的成功结果。P1-04 需验证并行提交失败的字节边界 |
| 8 VTCM / 多会话 | NOT RUN | 本包缺当前资源查询与多 PD/多 Session 结果。不能复用 R14 基线或把 4 MiB 当通用页规则 |
| 9 性能统计 | PASS（时间复算） | 312 行调用、两组诊断。完整身份未通过。静态指令密度不等于硬件利用率 |
| 10 Decode / 热稳态 | NOT RUN（连续负载） | R14-P2-02 未关闭。README.md:21 的 short、long 和 T512+next 三场景需分别复测。fixed_block.c:274、773–775 限制当前 Prefill 数据包只有 513 行 RoPE，不能直接追加多步。另备支持对应位置的测试状态。用同源单调时钟 1 Hz 记录温度与时钟 |
| 11 Formal / CLI | BLOCKED / PASS | 缺当前正式 verdict。R14-P2-01 的 profile CLI 三项回归本轮 3/3 通过，关闭该接口问题。无 47 项构建测试的独立复跑依据 |
| 12 发布 | BLOCKED | R14-P1-03/04 仍待正式路线、17 节点真实 dump、外部符号预算和真机栈高水位。保留 main 8192、worker 4096 B 预算 |

## 6. 复跑清单与 R17 顺序

1. **复现**　同目录放置复算包内容，在 R16 解包根目录执行下列命令。脚本只读工程，第二个源码参数可省略。历史材料只按冻结清单哈希匹配，不把旧二进制或测试结果算作本轮结果。

~~~bash
python3 /path/to/r16_review_recompute.py . /path/to/unpacked_R14
bash /path/to/run_r16_probes.sh
python3 -B -m unittest discover -s .agents/tests -v
~~~

2. **Host 实测**　用 R16 原始源码和按冻结清单逐项匹配的历史测试、依赖建立隔离目录，复制当前 .agents 并建立 build 目录，执行下列命令。Python 工具 21/21；CLI 3/3；prefill（含投影 pipeline 的 GCC TSan 子测、mutation、12 个假流水线变体、诊断和链接）、prefill_destroy 三变体、decode_hmx 假后端、host_input 均退出 0。输入域两个 Host 变体各 1412 例。宿主 GCC 14.2 有 libtsan_preinit.o，与交接宿主不同。未跑完整 integration TSan。

~~~bash
python3 -B tests/common/unit/test_profile_tsv.py -v
bash tests/fixed/unit/test_fixed_prefill_destroy.sh
bash tests/fixed/unit/test_fixed_decode_hmx.sh
bash tests/fixed/unit/test_fixed_host_input.sh
bash tests/fixed/unit/test_fixed_prefill.sh
bash tests/fixed/unit/test_fixed_input_domain.sh --host-only
~~~

3. **新增探针**　实际有限性检查及编码封装在 Host 串行四分区上通过 24 组坏值及哨兵、重试测试。Softmax 四行包装的标量回退通过 1792 组、7168 行，覆盖可见长度 1..512、概率重建、尾部和行和。KV 两种修正奇偶各遍历 65536 个码，标量与移位模型一致。没有执行 HVX 指令。复算包中的 AV UBSan 报错是预期的表达式复现。
4. **R17 顺序**　先修 RMS 负整数和 AV 位宽，再分离 T1 数值选择、DUMP 身份与提交类型。冻结最终候选后做目标机指令级差分、故障注入、长短序列、正式门禁、热稳态及实际栈预算。再以新 Profile 决定是否投入 RMS、AV pack 或 RoPE。没有证据保证可达 33 ms。

审查环境未提供 Hexagon SDK、HexKL、qaic、v73 模拟器、adb 及目标板。未执行未验证的归档二进制。原始缺失与测试失败分开记录。
