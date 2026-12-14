# Task 8C RMS1 精确码修复报告

## 范围

本次只修复 fixed T512 的首个 RMSNorm（RMS1）逐码分叉。验证范围限定为 host RMS exact 专项和一次 `rms1` diagnostic simulator；未扩展 q/k、完整门或性能门。

## 根因

基线的 983 个差异由两个串联阶段中的问题共同造成：

1. host 输入编码的区间跨度使用了 double 减法，而独立 CPU reference 的构图表达式先将上下界转为 `float32` 再相减。单独恢复旧实现会产生 556 个差异，首错 index 4736，期望 28041，实际 28336。
2. DSP RMSNorm 将输入解码、平方累加、均值、开方、gamma/bias 和输出量化全部放在 FP32 中，而独立 CPU reference 按 FP64 顺序执行。输入编码正确时，旧 FP32 RMSNorm 产生 445 个差异，首错 index 907，期望 27889，实际 27890。

在同一正确基线下分别注入单变量 mutation，错误 span 的差异集合为 556，完整 FP32 RMSNorm 的差异集合为 445；两集合交集为 21，简单并集为 980，而不是 983。同时注入两个旧行为时得到 983 个差异。原因是 span mutation 先改变输入码，随后 FP32 RMSNorm 使用这些不同的码重新计算每行平方和、root、归一化值和近半量化位置；组合执行不是两个固定输出差异集合的集合运算，因此会产生单变量并集中不存在的新差异，也可能消除部分单变量差异。

旧 simulator 报告只有 445 个差异，是因为其 Linux 环境生成的旧 CPU reference 已把 double span 行为写入期望；设备报告使用独立 Windows reference，因此观察到组合旧行为的 983 个差异。组合 mutation 输出与归档旧设备 RMS1 逐字节相同，SHA-256 均为 `cd7fcda2d8ed41eda727768db46d29c712f43744247aba3ecaf2341bc7f0d58e`。DSP、simulator 和 device 的旧 RMS1 实际输出一致，不是三个执行端的算术差异。

## 单变量结论

- FP64 顺序表达式：0 差异。
- epsilon 单独改为 float：0 差异。
- `value / sqrt` 与预先计算 reciprocal：0 差异。
- FP64 逐元素累加与树归约：0 差异。
- gamma/bias 单独降为 float：8 差异。
- 输入实数单独降为 float：7 差异。
- 只使用 `sqrtf`：4 差异。
- 只将累加改为 float：244 差异。
- 只将输出量化改为 float：316 差异。
- 完整 FP32 RMSNorm mutation：445 差异。
- 错误 span 与完整 FP32 RMSNorm 单变量集合交集：21。
- 两个单变量集合的简单并集：980。
- 同时启用两个旧行为的组合 mutation：983 差异，首错 index 907。
- `ffp-contract=fast` 不改变完整 FP32 mutation 的 445 个差异。

index 907 的关键值为：输入 float32 `-0.1276717483997345`，输入码 3848，解码值 `-0.13397924602031708`，平方和 `285.19768663237261`，mean `0.3183009895450587`，epsilon `9.9999999747524271e-07`，sqrt `0.56418258529048571`，rsqrt `1.7724758368518609`，gamma `3.3526252955198288`，乘积 `-0.79616461229677082`，bias 0，lower `-30.722046612761915`，scale `0.0010729968780651689`，offset -28632，量化前 `27889.999134412752`，floor 后 27889。

## 修复

- 明确用 FP32 上下界计算 host 输入编码 span，稳定 NumPy 版本间的 scalar promotion 行为。
- RMSNorm 按独立 CPU reference 的表达式顺序使用 double 输入解码、顺序平方累加、mean、epsilon、`sqrt`、gamma/bias 和 `floor` 量化。
- profile 中 RMS gamma/bias 常量保留精确 double 解码值，不先落入 float。
- RMSNorm 增加参数及有限值校验；失败时不写输出。
- 增加 manifest-bound 真实 hidden/profile/reference 的 host exact 测试，以及 FP32 RMS、错误 span 和两者组合 mutation；组合输出绑定归档旧设备 RMS1 SHA-256。

## 验证

Host 专项 `tests/fixed/unit/test_fixed_rmsnorm_exact.sh`：

- `prefill.rms1`：0 / 458752 差异。
- FP32 RMS mutation：445 / 458752 差异，首错 index 907。
- FP64 span mutation：556 / 458752 差异，首错 index 4736。
- 两个单变量差异集合：交集 21，简单并集 980。
- 组合 mutation：983 / 458752 差异，首错 index 907；输出与归档旧设备 RMS1 逐字节一致，SHA-256 为 `cd7fcda2d8ed41eda727768db46d29c712f43744247aba3ecaf2341bc7f0d58e`。
- 非法参数失败不写检查通过。

唯一一次 `rms1` diagnostic simulator：

- simulator 报告 `FIXED_T512_SIM tensor=rms1 scope=partial codes=458752 committed_length=0 PASS`。
- `prefill.rms1`：0 / 458752 差异。
- actual 与独立 reference SHA-256 均为 `299fd028e94ea00e76d8000e473b6dc2fe3ba3157070d5f3961c5957204fa881`。

集成脚本最终退出码仍为 1，因为复用了修复前的完整链路输出，比较器同时检查了旧的 final tensors；该失败不属于本次 RMS1 diagnostic。旧输出剩余差异为：`final.next.hidden_out` 537、`final.next.k` 11、`final.next.v` 20、`final.prefill.hidden_out` 21750、`final.prefill.k` 5220、`final.prefill.v` 6464。本次未重新运行或判断 q/k 与完整门。
