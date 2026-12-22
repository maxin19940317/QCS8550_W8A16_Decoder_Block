# R7 INPUT 编码：qf32 运算前合法域

## 状态与范围

关闭 `r7-rms-domain-20261218.md` 中 INPUT_DYNAMIC_GUARD 的前置域证明缺口，不声称已经复现旧实现目标误码。仅修改 `src/fixed/dsp/fixed_kernels.c` 的 `fixed_input_encode_finite` INPUT HVX 区域；不修改 Oracle、margin、公共接口或共享构建文件，不触碰已冻结 SwiGLU 文件。

生产文件已先于测试冻结，SHA-256：`2bc34adb6196abb03f0c28bf544b545265b59facd293d3eeb737f9e0115493ec`。新增测试 `tests/fixed/unit/test_fixed_input_domain.c`、`tests/fixed/unit/test_fixed_input_domain.sh`，及本报告。未使用设备/adb，无生产性能结论。

## 运算前门禁

**OBSERVED**：旧参数检查只保证 `inv_span` normal、low normal 或零；subnormal x 仅在运算后排除。这样不能证明 `x-low` 或 `(|x|+|low|)*inv_span` 不先发生 qf32 饱和。`E<0.25` 不能反向证明未溢出。

新增充分条件（闭区间，不是放宽精度策略）：

- 参数 `inv_span=(float)(65535.0/(double)span)` 在 `[2^-32,2^32]`；`low` 为零或绝对值在同一区间。不满足时完整使用已有标量循环。
- 输入 lane x 为正/负零，或绝对值在 `[2^-32,2^32]`。用 unsigned binary32 位模式比较 `0x2f800000..0x4f800000`，在第一次向量减法之前生成 predicate。
- 非法 lane 的向量操作数替换成正零；原 input 不改。最终 `safe &= input_domain`，该 lane 强制执行原 binary64 fallback，不可能把安全替代值的输出提交为最终结果。
- 门禁适用于 INPUT_ENCODE_HVX 的固定 guard 和 dynamic guard；没有新增生产宏。保留原前置有限性检查、尾部、unaligned memcpy 和输出失败语义。

参数检查使用有序比较，NaN/Inf 不满足范围。原 prepared range 的有限正 span 契约不变；标量计算 reciprocal 后再限制的是向量入口参数，不是用 qf32 结果检测饱和。NaN/Inf input 仍由公共入口完整检查后拒绝，不能利用替代值绕过失败语义。

## 逐操作上界

令 `X` 为已清零的向量 x，`L=low`，`R=inv_span`。执行任意 qf32 指令前已有 `|X|,|L|<=2^32`、`0<R<=2^32`。以下 **DERIVED** 保守界为正常 qf32 运算及显式 sf 转换预留至少一倍余量；不依赖运算后 isfinite：

| 中间量 | 精确操作数推导与保守 sf 界 |
| --- | --- |
| `D=X-L` | 精确绝对值 `<=2^33`；转换后 `<2^34` |
| `S=D*R` | `<2^66`；转换后 `<2^67` |
| `estimate=S+0.5` | 转换后 `<2^68` |
| `abs(X)+abs(L)` | 精确 `<=2^33`；转换后 `<2^34` |
| `mag_scaled=mag_sum*R` | 转换后 `<2^67` |
| `mag_scaled*(12*2^-23)` | 系数 `<2^-19`；转换后 `<2^49` |
| `err=...+2^-12`、`err_hi=err+2^-6` | 分别 `<2^50`、`<2^51` |
| `1-err`、`65535-err_hi`、`-err`、`65535+err_hi` | 绝对值均 `<2^52` |
| clamp 与整数转换 | estimate 先夹到 `[0,65535]`，转换无 I32 溢出 |
| `fractional=estimate-float(integer)` | 转换后绝对值 `<2^70` |

所有界显著低于 binary32 上界，故不能发生“先饱和，再由小乘数隐藏”的情况。固定 guard 的比较常量也在该域内。测试的指令包装器在执行每条相关 qf32 运算前检查操作数有限且 `<2^70`、精确 binary64 运算结果 `<2^72`，并检查每块第一次减法实际收到的 X 与按位门禁/清零后的输入完全相同。

## 下界、抵消与零预算

合法非零 X/L 的 binary32 格点至少为 `2^-55`。因此非零精确 `X-L` 至少 `2^-55`；正常 qf32/sf 转换后保守至少 `2^-56`。乘最小 R 后至少 `2^-88`，再给转换余量至少 `2^-89`，仍远离 `FLT_MIN=2^-126`。

非零 magnitude 的加数至少 `2^-32`，加法/乘法转换后的 `mag_scaled` 保守至少 `2^-66`；乘误差系数并转换后仍至少 `2^-87`。加绝对 floor 后 err 至少约 `2^-12`（保守 `2^-13`）。这条幅值链不存在非零 underflow。

抵消要单独分析，不能将所有操作数 normal 当成结论：

- `scaled+0.5` 若接近零，scaled 位于 0.5 附近，binary32 格点不小于 `2^-25`；远离抵消区时结果至少约 0.25。除“数学上为零”的情形外，不会出现接近 FLT_MIN 的非零 estimate。
- `estimate-integer` 若 integer 非零且接近 estimate，相关浮点格点在整数附近，远大于 FLT_MIN；integer 为零时结果就是 estimate。边界 0/65535 夹取不会引入极小乘法。
- `1-err`、`65535-err_hi` 的近抵消操作数分别在 1 和 65535 附近，非零差的格点同样远大于 FLT_MIN；`-err`、`65535+err_hi` 没有异号近抵消。

V73 PRM §5.6 明确 qf32 的零被编码为最小量、无 IEEE Inf/NaN，因此精确零不能套相对误差模型。沿用 RMS 证据中的保守转换预算：每个零/underflow 结果转 sf 后的绝对扰动至多 `2*FLT_MIN=2^-125`。按至多 16 个相关加减乘结果（含各自 sf 转换）预算，只有差值/幅值早期扰动可能被 R 放大（至多 `2^32`）；后续误差系数小于 1。额外留 4 倍传播余量，总预算 `<=16*4*2^-125*2^32=2^-87<2^-86`，远小于原有 `2^-12` floor。没有把 overflow 饱和纳入这个预算；它已由前置上界排除。

此零预算依赖现有 V73 qf32→sf `rnd_sat` 转换语义，与 RMS 报告保持相同前提；不是所有 ISA 状态的机器证明。真实 V73 模拟器覆盖 signed zero、low 抵消及最小合法乘积。实际设备验证 **NOT RUN**。

原 binary64 Oracle 顺序保持：`floor(65535.0*((double)x-(double)low)/(double)span+0.5)`，再 U16 clamp。接受域中，R 的 binary32 舍入意味着实际 reciprocal 保守在 `[2^-33,2^33]`，span 因而位于 `(2^-18,2^49)`；合法非零 diff、65535 乘积和除法均远离 double overflow/underflow。未接受域仍由原 Oracle 处理，不调整语义。正常域原有 `12q*M + 2^-12`、`+2^-6`、`E<0.25` 或固定 guard margin 全部保留；新增零残差预算没有要求扩大 floor。

SDK 依据为已安装 `6.6.0.0/docs/pdf/80-N2040-54_AB_Hexagon_V73_HVX_Programmers_Reference_Manual.pdf`（SHA-256 见 RMS 证据），本次读取已有文本 `build/r6-rms-proof-20261218/v73-hvx-prm.txt` 的 §5.6。没有假设 qf32 是 IEEE RNE。

## 独立测试与实际命令

**OBSERVED**：`fixed_encode_host_input` 与 HVX 入口共享 `fixed_input_encode_finite`，目标启用宏时前者也会执行 HVX，所以不能将两入口互比当作独立 Oracle。新测试直接实现原 binary64 表达式逐码比较。

WSL 仓库根执行：

```bash
bash tests/fixed/unit/test_fixed_input_domain.sh
bash tests/fixed/unit/test_fixed_input_dynamic_guard.sh > build/r7-input-domain-20261218/existing-regression.log 2>&1
```

GCC 9.4.0 Host；SDK 6.6.0.0 / Hexagon Clang 19.0.07；目标 `-mv73 -mhvx -mhvx-length=128B -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`，裸 V73 simulator。仅编译 INPUT 相关隔离测试，无完整生产构建。所有 ELF、disasm、日志和 mutation 副本位于 `build/r7-input-domain-20261218/`。

| 检查 | 状态 | 结果 |
| --- | --- | --- |
| Host 固定/dynamic guard | PASS | 各 cases=1412 codes=57124 eligible=673 rejected=739 |
| V73 固定/dynamic guard | PASS | 各同上，逐码零差异 |
| V73 运算前审计 | PASS | 同上，hvx=1 audit=1；域外参数没有执行相关 qf32 运算，域外 lane 在首次减法前为零 |
| 现有 dynamic guard Host + V73 | PASS | codes=98304 low=22271 high=22552 |
| 删除运算前清零的 mutation | PASS（KILLED） | 保留最终 safe 拒绝，审计在首个越界操作数处失败；`mutation.log` 记录 line=19 |
| 完整图、设备及性能 | NOT RUN | 用户禁止设备；main 负责完整 corrected baseline 验收 |

21 组直接 range 覆盖极大/极小 low、span、reciprocal、指数界内外、异号和 zero；5 组 encoding 经真实 range_prepare。每个 range 覆盖长度 1..65、257、输入非对齐、尾部哨兵、有限随机 binary32 位模式，以及 `FLT_MAX/FLT_MIN/最小次正规` 的正负值。另含 low 本身/邻码、`2^-32/2^32` 邻码、近半整数及相邻 float；NaN 位于输入末尾时检查整段输出未修改。

不扩大 alias 保证；不是所有 float/参数组合的穷举。审计包装器只存在于测试，不进入生产文件；普通 V73 构建另跑以验证未包装的真实 intrinsic。保守域可能增加 fallback，性能影响 **UNVERIFIED**，不得称提速。

最终新测试脚本退出 0，打印 `INPUT_DOMAIN pre-operation sanitization mutation: KILLED`。mutation 只机械修改 build 下的生成副本，生产文件不变。未包装 `dynamic.disasm` 的 `0x7468` 是 `v4=vmux(q1,v2,v21)`，随后 `0x7480` 执行 `v6.qf32=vsub(v4.sf,v10.sf)`，确认前置清零保留在实际目标指令中。现有回归脚本同样退出 0。最终核对生产文件 SHA-256 与冻结身份相同。

## 可写报告的独立共享库

main 启动完整构建后，仅修改测试 `main(int argc,char **argv)`：可选一个报告文件路径，所有数值与失败语义断言完成后才打开并写入 PASS 行；检查写入长度及 fclose。无参数仍保留原 stdout 行。打开/写入/关闭失败会使测试失败，不能只凭旧报告文件判成功；设备端应使用本轮唯一报告路径并核对运行状态。

新增独立入口 `tests/fixed/unit/test_fixed_input_domain_report.sh`，使用 mktemp 新目录保留产物，不覆盖前一轮 bare simulator ELF 或日志。实际执行：

```bash
bash tests/fixed/unit/test_fixed_input_domain_report.sh
```

**PASS**：Host 有/无报告参数结果一致；不存在的报告父目录按预期失败。QuRT V73 simulator 通过 `run_main_on_hexagon_sim` 加载真实 `.so`，传入报告路径，脚本从报告文件（不是 DSP printf）读取：

```text
INPUT_DOMAIN PASS cases=1412 codes=57124 eligible=673 rejected=739 hvx=1 audit=0
```

产物目录：`build/r7-input-domain-report.E0q5WU/`。共享库 `input-domain-report.so` SHA-256：`cd7ee818652b81454b5ee9501e31cd199140f2367f8340efcd009766fe0d79a1`。同目录含 `identity.sha256`、反汇编、sim.log、报告文件及 Host 成功/失败日志。该目标开启 INPUT_HVX/INPUT_ENCODE_HVX/INPUT_PARALLEL/INPUT_DYNAMIC_GUARD，无审计包装器。

供 main 已批准设备流程使用的调用形式（本任务未执行设备命令）：

```text
run_main_on_hexagon --./input-domain-report.so ./input-domain-report-UNIQUE.txt
```

实际设备文件 I/O **NOT RUN**，仅模拟器共享库报告路径 **PASS**。生产文件 SHA-256 仍为 `2bc34adb6196abb03f0c28bf544b545265b59facd293d3eeb737f9e0115493ec`；没有生产、共享头文件或 build.sh 修改。
