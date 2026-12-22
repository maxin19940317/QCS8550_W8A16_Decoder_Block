# R7-P1-01 RMS 中间域门禁与回归

主线补充：INPUT 前置域缺口已另行修复，见 `r7-input-domain-20261218.md`。
主线已执行本文两种 centered 的 V73 真机报告版测试；实际报告在
`build/r7-execution-20261218/real-rms-current/`。下文 NOT RUN 描述子任务交付时点；
最终状态以 `r7-execution-20261219.md` 为准。

## 范围、身份与状态

任务标识日期 2026-12-18；实际 WSL 日志已跨至 2026-12-19。直接修改工作区，保留已有 dirty 内容，无提交、无默认 variant 晋级、无 adb 或设备构建。快照为 `build/r7-rms-domain-20261218/snapshot/`，增量以该快照而非 HEAD 为基线。

- OBSERVED：独立 `fixed_rmsnorm`、舍入顺序、数值阈值、lazy exact_root 与 R6 mutation 均未修改。
- DERIVED：下述门禁在任何 RMS 向量乘法之前限定合法域；拒绝整行后执行原 Oracle，不根据已饱和的乘积反推安全性。
- PASS：析构 mock/fake/实际 projector pool busy、重试、join 后释放测试。
- PASS：V73 SIM 两种 centered 的域、原回归、root mutation 与已绑定模型输入对比；SIM 不是设备证据。
- NOT RUN：真机正确性、性能、ABBA、实际栈高水位；由主线程协调。

生产文件 SHA-256（供主线程冻结，其他线程后续修改应重新绑定）：

```text
13ff5d8c7a046481dd0bd1e37ed8594b0043f155a004887227bc6b3be1084599  src/fixed/dsp/fixed_prefill.c
f846fb3764ff7eb2decb6b60c1b50e113eca92621bb8986ac41d946ad324caa1  src/fixed/dsp/fixed_prefill.h
```

## 原数值契约与前置门禁

固定宽度 896，U16 原码，输入/输出 offset 均在 `[-65535,0]`。原 Oracle 逐项 Binary64 平方和、除以 896、加 epsilon、sqrt；每项计算顺序严格为 `input/root*gamma+bias`，再 `floor(value/out.scale-out.offset)`、U16 饱和。prepared 数组必须来自本文件 Create 的转换，且执行期间不可修改；这不是允许调用者传入任意不匹配 prepared 数组的公共数值接口。

保留 R6 的 `in.scale ∈ [2^-500,2^490]` 与有限正 epsilon 检查。新增充分而非必要的域：

| 参数 | 接受范围 |
| --- | --- |
| out.scale | `[2^-128,2^128]` |
| 原 gamma、prepared gamma_f 非零绝对值 | `[2^-32,2^32]` |
| 原 bias 非零绝对值 | `[out.scale*2^-32,out.scale*2^32]` |
| prepared bias_f 非零绝对值 | `[2^-32,2^33]` |
| 每行 row_scale | `[2^-32,2^32]`，有限 |

零允许，非零 gamma/bias 转成零或 subnormal 的情形已由原值下界排除。非 centered 的 prepared bias 包含 `K=-out.offset`，可发生抵消；非零极小残差也拒绝。原 bias 不为零但 `bias/out.scale+K` 恰好舍入到零不等于 bias 被 underflow 丢失，其 Binary64 绝对误差由下述偏置预算覆盖。

所有参数检查在行循环之前；row_scale 检查在广播并执行任何 RMS 向量算术之前。拒绝时调用完整原行 Oracle；没有新增逐元素向量热循环中的 double 检查或除法。扩大此域需要重新推导，不能仅凭模型样本放宽。

## 逐操作合法域证明

令 `C=x+offset`，`s=row_scale`，`g=gamma_f`，`b=bias_f`。`C` 是可精确转成 binary32 的整数，`|C|<=65535<2^16`。以下界已给 qf32 运算及 sf 转换留出大于一倍的指数余量。

| 操作 | 执行前可证明的界 |
| --- | --- |
| 第一次 `C*s` | 非零精确值 `[2^-32,2^48)`；转 sf 后保守 `[2^-33,2^49)` |
| 第二次 `scaled*g` | 非零精确值至少 `2^-65`，绝对值 `<2^81`；含转换后仍 `<2^82` |
| `product+b` | 绝对值 `<2^83`，不可能溢出；抵消允许 |
| `abs(product)+abs(b)` | `<2^83`，不能先溢出再被小系数掩盖 |
| `magnitude*(12q)`、加 floor/hi_floor | `<2^65`，`q=2^-23`；阈值运算 `<2^66` |
| clamped → int32 | 非 centered `[0,65535]`；centered `[-65535,65535]`；减一及加 K 均不溢出 |
| estimate 减整数、小数和阈值谓词 | 操作数有上述有限界，不越过 binary32 上界 |

下界也必须考虑抵消，而不能只看 normal 操作数。非零 product 的 sf 量化格点最细保守为 `2^-89`，非零 b 的格点至少 `2^-55`；两个 sf 的非零差仍至少 `2^-89`，远大于 `FLT_MIN=2^-126`。非零 magnitude 乘 `12q` 最小仍在正规域。谓词中非零差的最细格点保守不小于 `2^-114`。因此非零正常运算不依赖次正规相对误差模型。

Qfloat 的零并不是 IEEE 的零：PRM §5.6 说明零编码为最小量。对精确零/抵消为零，使用绝对误差预算，不能给零套相对误差。保守允许每个零/underflow 结果在 sf 转换后偏差 `<=2*FLT_MIN`，唯一后续放大乘法的因子至多 `2^32`；整个链的绝对影响 `<2^-90`，远小于已有 `2^-12` floor。这里明确依赖 V73 `rnd_sat` 的正常转换/underflow 语义，不把 overflow 饱和也纳入这个小误差界。目标测试包含零、正负抵消和合法域最小乘积。

Binary64 原路径也不会出现被 out.scale 放大的隐藏 underflow：接受行的 `in.scale/root≈s*out.scale` 落在保守 `[2^-161,2^161]`；乘整数与 gamma 后仍远离 double 指数边界，bias 在 `[2^-160,2^160]` 或零。最细 Binary64 抵消格点也远大于 double 次正规域。原始 in.scale 范围使每个非零平方为正常 double，896 项最大和 `<2^1022`；epsilon 加法溢出或非法 root 保留原整行回退。

## 误差模型、centered 与负整数

保留 R6 的整数平方和 `<2^42`、原顺序根与整数根相对差 `<=2^-42` 证明；保留原阈值 `E=12q*M_hat+2^-12`、`E_hi=E+2^-6`、`E<0.25`，没有为测试放松阈值。

R6 的正常 qf32/IEEE 操作误差预算只在上述合法域内使用：两次乘法、加法、参数转换、root 差、fractional/阈值比较均进入预算。Qfloat Von Neumann 舍入和 sf 转换需合并计数，不等同 IEEE RNE。这里的 **DERIVED** 结论依赖 R6 正常域保守预算 `10q*M`，12q 的系数覆盖 magnitude 本身的舍入；新增的零/underflow 残差远低于绝对 floor。SDK PRM 用 `rnd_sat` 描述指令，并未提供所有实现细节的机器可检验证明，故不将样本零失配声称为所有 ISA 状态的形式化证明。

centered 不能仅用实数 `floor(z+K)=floor(z)+K`：必须计入原 double `z+K` 的舍入。接受 lane 有 `E<0.25`，因此 `M_hat<2^18`，`|z+K|<2^19`，原 offset 加法误差最多保守 `2^-34`。非 centered prepared bias 的 double 加法/除法在 `|bias/out.scale|<=2^32` 下绝对舍入预算保守 `2^-19`。这些与 underflow 残差合计仍远低于既有 `2^-12`；两端饱和阈值的向量舍入由原 `2^-6` 预算覆盖。

centered 代码对负 estimate 使用 `trunc-1`。精确负整数会暂时得到小一的候选码，但此时 fractional 为 1，严格 interior 条件拒绝并用原 Oracle；不能把这个候选码直接接受。高/低深饱和候选在最终 U16 clamp 后相同。测试包含负整数及相邻 double、K 抵消、双侧饱和和两种 centered flag。

SDK 依据：`6.6.0.0/docs/pdf/80-N2040-54_AB_Hexagon_V73_HVX_Programmers_Reference_Manual.pdf`，§5.6（页 29）、sf×sf→qf32（页 154）、qf32→sf（页 262）；PDF SHA-256 `d153dc5be149fd90518438a10142bb9828a782ebd7f9551ff20ddba92a435297`。使用本地既有 `build/r6-rms-proof-20261218/v73-hvx-prm.txt` 查阅；当前环境缺少 pdftotext/fitz，未伪称本次重新抽取全文。

## INPUT_DYNAMIC_GUARD 审查与协调

OBSERVED：实际实现位于未授权修改的 `src/fixed/dsp/fixed_kernels.c:78` 起，不在 prefill input dispatcher。当前仅验证 inv_span 正规、low 正规或零，并在运算后拒绝 subnormal 输入；没有前置证明 `x-low`、`abs(x)+abs(low)`、与 inv_span 相乘及幅值误差计算不溢出。后置 `E<0.25` 不是通用合法域证明。

UNVERIFIED：这不证明输入编码发生实际误码，也不能用 RMS 反例代替输入编码反例。现有 Host/V73 回归 PASS 不能关闭这个证明缺口。建议主线程单独修改该文件：range 级限制 low/inv_span 的指数范围，向量加载后在第一次减法前以位模式限制每 lane x 的绝对范围；非法 lane 用安全值参与向量运算并强制 exact fallback。随后推导差、幅值和乘法上下界、零/underflow 绝对预算，补极端 range 测试。不建议简单增加后置 isfinite。

交付时该修复已由主线程分配给独立 input/LUT 任务；其源码与结果不纳入本次 RMS 冻结证据。

## 析构补充范围

根据主线程追加授权，`fixed_prefill_destroy` 改为 int：NULL 返回 0；projector destroy 非零时立即 -1，不解锁 HMX、不释放任何 buffer；成功全部释放后返回 0。`fixed_prefill_busy` 在真实分支转发 projector busy，fake 分支返回 0。该 preflight 不是并发锁，要求外部串行化；父 block 需先检查两个 pool，主线程负责。

直接测试包括 mock 两次 busy 拒绝、fake 分支、实际 `fixed_projector_create → bg_begin → destroy(-1) → join → destroy(0)`。Host 实际 pool 无 `FIXED_THREADS`，join 同步执行 worker；不是 QuRT 并发证据。HMX unlock/destroy 以 stub 观察先后与次数，buffer 使用现有分配追踪检查反序和零泄漏。

PASS：实际 pool 版本另以 ASan/UBSan 和 leak detection 运行，日志 `destroy-sanitized-build.log` / `destroy-sanitized.log`，结果 `PREFILL_DESTROY_BUSY_UNIT PASS`。实际命令（换行仅用于阅读）：

```bash
gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -DFIXED_PREFILL_TEST_HOOKS -DFIXED_PREFILL_SOFTMAX -DFIXED_PREFILL_DESTROY_LIVE_POOL \
  -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS \
  -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER \
  -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32 \
  -DDECODER_BLOCK_FIXED_T512_PROJ_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE \
  -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE \
  -ffunction-sections -fdata-sections -Isrc/common -Isrc/fixed/dsp \
  tests/fixed/unit/test_fixed_prefill_destroy.c src/fixed/dsp/fixed_project.c \
  src/fixed/dsp/fixed_attention.c src/fixed/dsp/fixed_kernels.c \
  src/fixed/dsp/fixed_prefill_kernels.c src/fixed/dsp/fixed_prefill_softmax.c \
  -Wl,--gc-sections -lm -pthread -o build/r7-rms-domain-20261218/destroy/live-sanitized
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  build/r7-rms-domain-20261218/destroy/live-sanitized
```

## 实际命令与产物

以下命令均经 `wsl -d Ubuntu-20.04 -- bash -lc` 在仓库根执行：

```bash
RMS_TEST_OUT=$PWD/build/r7-rms-domain-20261218/sim-final RMS_TEST_CORPUS=$PWD/build/task-8b-device-sidecar/input bash tests/fixed/unit/test_fixed_rms_hvx_sum.sh > build/r7-rms-domain-20261218/rms-suite-final.log 2>&1
bash tests/fixed/unit/test_fixed_prefill_destroy.sh > build/r7-rms-domain-20261218/destroy.log 2>&1
bash tests/fixed/unit/test_fixed_input_dynamic_guard.sh > build/r7-rms-domain-20261218/input-suite.log 2>&1
bash tests/fixed/unit/test_fixed_rmsnorm_exact.sh > build/r7-rms-domain-20261218/corpus.log 2>&1
bash -x tests/fixed/unit/test_fixed_rmsnorm_exact.sh > build/r7-rms-domain-20261218/corpus-prerequisites.log 2>&1
```

目标编译器 SDK 6.6.0.0 / tools 19.0.07，`-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -ffp-contract=off -fno-fast-math`，完整 flags 与链接/仿真命令在测试脚本。显式启用 RMS_HVX、RMS_HVX_SUM、RMS_DYNAMIC_GUARD、RMS_OPT，分别开/关 RMS_CENTERED；FAKE_PIPELINE 只隔离非 RMS 管线，不替代实际 HVX RMS。仿真器 `hexagon-sim.exe -mv73na_1`，QuRT runelf + run_main_on_hexagon_sim 加载共享库。

首次新增域测试 FAIL 是非 centered `bias+K` 极小非零抵消残差的测试预期写错，应拒绝；只修正预期。保留 `rms-suite-attempt1.log` 和 `sim-attempt1/`。第二次所有域用例通过，但运行中编辑脚本造成尾部 shell 解析失败，保留 `rms-suite-attempt2.log` 与 `sim-attempt2/`；最终验收仅使用停止编辑后的完整重跑。

第三次在 corpus 目标编译时发现原测试打印 `%d` 与 V73 的 int32_t（long）不匹配；对打印参数添加 `(int)`，未改计算。失败保留 `rms-suite-attempt3.log` 与 `sim-attempt3/`。

旧 corpus/reference 脚本：**BLOCKED**，`validate_reference_tensors` 报 `manifest-bound source identity mismatch`，未绕过。profile 与 hidden 文件自身哈希已通过；新的 corpus 测试只使用经 manifest 验证的输入与 profile，在目标上重新执行独立 scalar Oracle，不能宣称旧参考或 QNN dump 验收 PASS。

## P2 诊断交接（未实现）

生产源码已稳定；不额外修改共享 context/profile/响应 ABI。建议诊断宏 `FIXED_PREFILL_RMS_DIAGNOSTICS`，独立构建，不计入性能候选。准确注入点与所有权：

1. `fixed_prefill_kernels.h` 的 `fixed_prefill_rms_work` 末尾，仅诊断宏下加每行记录数组指针；声明记录类型可放已授权的 `fixed_prefill.h`，但需处理包含关系，优先由主线程统一选择。每行按 `row` 写独占槽，避免依赖 worker ID，也无需 atomic。
2. `fixed_prefill.c:rms_rows` 分发前准备/清零 TILE 条记录，放 prefill context 的预分配诊断区，不放 worker 大栈；在 `fixed_pool_prefill_rows` 返回（已 join）后聚合到当前 session 的诊断输出。
3. `fixed_prefill_rms_part` 入口参数域拒绝分支记录 `rows_domain_params` 与 `lanes_fallback=896*rows`；row root 检查记录 `rows_root_invalid`；row_scale 检查记录 `rows_domain_scale`。不要将整行 Oracle 重算根计入 lazy exact_root 次数。
4. 两处 OPT safe0/safe1 已生成后统计每行 accepted/fallback lanes；可复用 flags 写回，诊断才做 lane 计数。只有一个最终分类，避免 safe0/safe1 的联合 bad mask 导致双计数。generic 32-lane 分支同理。
5. `!exact_root_ready` 内、调用 `rms_exact_root` 前后采样 ticks，递增 `exact_root_recomputes`（每行至多 1）；generic 分支对应原 sequential loop/sqrt 处同样统计。分别采样整行 Oracle、lane fallback、完整 rms_part 时间。
6. ticks 用 SDK 已验证计时源，字段显式命名 `worker_sum_ticks`、`exact_root_ticks`、`fallback_ticks`；父 `rms_rows` 另测 wall ticks。root/fallback 是 worker 时间子集，禁止相加为 wall 或硬件忙碌率。
7. 需要主线程修改 `fixed_prefill_kernels.h`（context）、`fixed_profile.h` 或独立诊断汇总类型、RPC response/host TSV 输出与版本检查；不要用全局共享计数器。失败调用保留独立 status，不能把未完成行计为 accepted，不能提交正常输出/KV。

验收恒等式：成功调用 `accepted_lanes+fallback_lanes=896*rows`；domain 拒绝行 accepted=0；`exact_root_recomputes<=非整行回退 rows`。同时报告 RMS1/RMS2、centered flag、宏/ELF 哈希及计时源。需追加主线程 target build、链接栈审计、真机 counterexample、完整调用同条件 ABBA；当前无速度提升声明。

稳定源码注入位置：参数域分支 `fixed_prefill.c:439`；row_scale 分支 `:521`；OPT exact_root/fallback `:636`/`:650`；generic exact_root `:720`；分发与 join 后汇总入口 `rms_rows :993`。新增诊断会改变源码身份，需从本文冻结基线单独构建。

## 本任务实际改动文件

```text
src/fixed/dsp/fixed_prefill.c
src/fixed/dsp/fixed_prefill.h
tests/fixed/unit/test_fixed_rms_hvx_sum.sh
tests/fixed/unit/test_fixed_rmsnorm_exact.c
tests/fixed/unit/test_fixed_rms_domain.c                 (新增)
tests/fixed/unit/test_fixed_rms_corpus.c                 (新增)
tests/fixed/unit/test_fixed_prefill_destroy.c            (新增)
tests/fixed/unit/test_fixed_prefill_destroy.sh           (新增)
docs/fixed/evidence/r7-rms-domain-20261218.md             (新增)
```

其余 dirty 文件不是本任务改动。未编辑 `fixed_kernels.c`、共享 RMS work header、build.sh、主线程 RPC/power/block/projector 文件。额外 snapshot 中的 `test_rms_hvx_guard.c` 和 input 脚本仅备份、未修改。

## 可交接的直接 V73 反例产物

生产源码冻结时间 **2026-12-19 00:07:25 +08:00**；后续只改测试和文档。反例产物无需外部输入，包含指定 extreme scale/gamma 案例，并断言 Oracle 首码 31001。

```text
build/r7-rms-domain-20261218/sim-final/rms-domain-0.so
SHA-256 92938b3a2a855cd93177ea371d7ee5bca34add8058a0f190b05432f6cfaf7c78
build/r7-rms-domain-20261218/sim-final/rms-domain-1.so
SHA-256 7c04bced4e09ee63cac1636cf91b117af5d94960eae54a1ea8d9c147cd6783ae
```

0 为非 centered，1 为 centered。同目录 `rms-domain-0.log` / `rms-domain-1.log` 都包含 `RMS_DOMAIN_UNIT PASS cases=47 codes=42112 target_hvx=1`。交给主线程已批准的设备部署流程，在对应目录使用其现有 `run_main_on_hexagon --./rms-domain-0.so` / `--./rms-domain-1.so`；本任务未运行这些设备命令。独立 `.so` 不是整图生产 ELF。

PASS：`rms-domain-1.disassembly.txt` 中存在 `qf32=vmpy(sf,sf)` 与 `sf=qf32` 链，实际反汇编命令：

```bash
/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-llvm-objdump.exe -d //wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/build/r7-rms-domain-20261218/sim-final/rms-domain-1.so
```

`source.sha256`、`final-source/` 绑定本任务源文件；`dependencies-postbuild.sha256` 是测试后读取的依赖/工具哈希，不能替代主线程完整生产构建身份；`compiler-version.txt` 为实际 19.0.07 输出。未验证删除门禁后的旧 qf32 饱和模型是否在 V73 假接受，不声称已复现旧目标误码。

## 最终验证结果与限制

最终完整脚本于 **2026-12-19 00:22 +08:00** 完成，exit 0；日志 `build/r7-rms-domain-20261218/rms-suite-final.log`。

| 项目 | 状态与实际结果 |
| --- | --- |
| 原 RMS Host 回归 | PASS，134 行，120064 码 |
| V73 原 RMS，centered=0/1 | PASS，各 134 行，120064 码 |
| V73 R6 root mutation，centered=0/1 | PASS（mutation 检出），均 `actual=58631 expected=58632` |
| 新域测试 Host，centered=0/1 | PASS，各 47 用例，42112 码；不是 HVX 证据 |
| 新域测试 V73，centered=0/1 | PASS，各 47 用例，42112 码；目标私有参数门禁断言也执行 |
| V73 模型 RMS1 corpus，centered=0/1 | PASS，各 512 行，458752 码，`mismatched=0 max=0` |
| 原 input guard Host + V73 | PASS，98304 码，low=22271 high=22552；不关闭合法域证明缺口 |
| 析构 mock/fake/实际 pool | PASS，三种分支；实际 pool ASan/UBSan + leak detection PASS |
| 旧 reference/历史设备 mutation 对比脚本 | BLOCKED，manifest-bound source identity mismatch |
| 真机/ABBA/完整图/真实栈高水位 | NOT RUN，本任务禁止设备调用，由主线程负责 |
| QNN bit-exact/模型质量 | UNVERIFIED，当前只对独立 scalar Oracle 比较 |

无逐 lane accepted/fallback 计数插桩，故报告的是测试域最终逐码值零失配，不伪造实际快路径命中率。P2 计数、性能和工作线程 ticks 由主线程后续独立快照实现；本次不宣称无性能回退。过于保守的参数域可能增加整行 fallback，需真机诊断/ABBA 决定是否值得扩大，扩大前必须重新证明。

模型输入与额外产物：

```text
build/r7-rms-domain-20261218/sim-final/rms-corpus-0.so
SHA-256 58684551af6911187c0d8bee552158e771bd53c15b73eb8c267ee69875d99810
build/r7-rms-domain-20261218/sim-final/rms-corpus-1.so
SHA-256 a25444302851f51cd78ae769eb80b9865a43690eda45b1cda794b298d2878723
build/r7-rms-domain-20261218/sim-final/fixed_t512.bin
SHA-256 b62aad82ac2179294170ccc34857b23219208c9a308cfb036328ab95c79f3d24
build/r7-rms-domain-20261218/sim-final/hidden_short.f32
SHA-256 500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c
```

主线程设备执行形式：`run_main_on_hexagon --./rms-corpus-0.so ./fixed_t512.bin ./hidden_short.f32`，或 centered=1；本任务只执行了对应 simulator 命令。所有最终 `.so`、原始 `.log` 及输入哈希统一记录于 `build/r7-rms-domain-20261218/artifacts.sha256`。目标产物是本次编译的 V73 共享库，可直接交由已授权设备 runner 加载，不是 Host 饱和模型。

## 追加：设备报告文件助手

主线程报告第一次实际设备 domain0 runner 返回 0，但未转发 DSP stdout；本任务未自行调用设备或将该转述冒充完整逐码证据。为获取可归档的原始报告，只修改测试入口，原 47 个域用例和 512 行 corpus 校验不变：

- domain：原无参数调用兼容，新增可选 `argv[1]` 报告路径。
- corpus：原 profile/hidden 两参数兼容，新增可选 `argv[3]` 报告路径。
- 只有全部检查通过后才 fopen/fprintf/fclose；写入或关闭失败返回非零。报告带 PASS、cases/rows、codes、mismatched=0、centered、target_hvx。
- 使用新的、尚不存在的报告路径，并同时要求 runner exit 0 与完整报告；失败调用不会清除以前已存在的同名报告，因此不能重用旧 PASS 作为新证据。

追加改动：`test_fixed_rms_domain.c`、`test_fixed_rms_corpus.c`、新增 `test_fixed_rms_device_report.sh` 及本文；没有修改生产文件。原 `sim-final/` 和原源码快照全部保留。

第一批报告版目录 `build/r7-rms-device-report-20261218/` 的四个 Host/V73 报告均通过，但构建期间主线程添加了 profile-only 诊断，读取到生产源哈希变化；该批保留为中间记录，**设备重新部署优先使用下述 current 独立快照版**，不将第一批绑定到最终源码。

当前源码从工作区复制到 `build/r7-rms-device-report-20261218/current/source-root/`，后续编译只读取该不可变副本，未把副本恢复到工作区。包含主线程新诊断、`DECODER_BLOCK_FIXED_T512_RMS_PROFILE` 未启用；snapshot `fixed_prefill.c` SHA-256：

```text
1750d41194363757bc3530290a68dd0c13b9d65b761a7e03064da2ed975b4a57
```

`current/source-before.sha256` 记录整个输入源码/头文件/manifest 快照；生成的 snapshot driver 只把输出目录改为其父目录 current。实际构建与 SIM 命令：

```bash
RMS_TEST_CORPUS=$PWD/build/task-8b-device-sidecar/input \
  bash build/r7-rms-device-report-20261218/current/source-root/tests/fixed/unit/test_fixed_rms_device_report.sh \
  > build/r7-rms-device-report-20261218/current/build-and-sim.log 2>&1
```

设备产物与 SHA-256（路径均相对仓库根）：

```text
build/r7-rms-device-report-20261218/current/device-domain0.so
b857bfe37eb26d9cc176237e3f701e75c1e462f52920e0d2895ee7bdfea83463
build/r7-rms-device-report-20261218/current/device-domain1.so
79fcdf8cf242e34037ea87d9e9b4f71826adb81dd2c7fad4aeeaf9e9ed0832d5
build/r7-rms-device-report-20261218/current/device-corpus0.so
6525f5d5cfe7db5338fdfa0ca635f49aa490f3820631ff6156f8bacc801a43fd
build/r7-rms-device-report-20261218/current/device-corpus1.so
2a9e99031b9f1d54bd1429354cf45604ee6d8d25038cd2bd7812fc04f14984ea
```

主线程设备调用示例（本任务未执行）：

```bash
run_main_on_hexagon --./device-domain0.so ./domain0-report.txt
run_main_on_hexagon --./device-domain1.so ./domain1-report.txt
run_main_on_hexagon --./device-corpus0.so ./fixed_t512.bin ./hidden_short.f32 ./corpus0-report.txt
run_main_on_hexagon --./device-corpus1.so ./fixed_t512.bin ./hidden_short.f32 ./corpus1-report.txt
```

两个输入已再次校验 manifest 后复制到 current。每个 Host 测试都运行原参数、可选报告参数、报告路径不可写三种情况；前两种成功、第三种非零退出。额外验证 domain 多余参数与 corpus 缺失输入文件均非零退出且不创建指定报告（`rejected-domain.log` / `rejected-corpus.log`）。V73 直接读取 `device-*-sim.txt` 验收，不再仅依赖 DSP stdout；对应 `device-*-sim.log` 保留整个仿真过程。

**最终 PASS**：current 快照版构建/Host/V73 脚本 exit 0，末行 `RMS_REPORT_HOST_AND_V73_SIM PASS`。四个实际报告文件为：

```text
device-domain0-sim.txt: RMS_DOMAIN_UNIT PASS cases=47 codes=42112 mismatched=0 centered=0 target_hvx=1
device-domain1-sim.txt: RMS_DOMAIN_UNIT PASS cases=47 codes=42112 mismatched=0 centered=1 target_hvx=1
device-corpus0-sim.txt: RMS_CORPUS_UNIT PASS rows=512 codes=458752 mismatched=0 centered=0 target_hvx=1
device-corpus1-sim.txt: RMS_CORPUS_UNIT PASS rows=512 codes=458752 mismatched=0 centered=1 target_hvx=1
```

构建后再次校验 source-before 中全部文件，`current/source-verification.log` 全部 OK；`current/artifacts.sha256` 绑定四个 ELF、四个报告、四个原始 SIM 日志与两份输入。这里的 PASS 仍为 Host/V73 simulator 文件输出验收，实际设备报告由主线程获取，未在本任务伪称真机执行。
