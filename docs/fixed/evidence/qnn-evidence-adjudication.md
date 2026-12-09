# QNN 原始证据裁定

日期：2026-12-08。证据归档 `qnn-evidence/qnn-0.3c-formal-d2.tar.gz`，SHA-256
`fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。固定路线
`block_status` 仍为 `NOT_READY`；本文不设任何门。归档只有一份，异机备份尚未完成。

## 复算方法

```bash
A=/home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-formal-d2.tar.gz
python3 tools/fixed/qnn_evidence.py verify $A
python3 tools/fixed/adjudicate_qnn_constants.py $A build/qnn-candidates \
    build/device-inputs/constants.bin build/qnn-adjudication
python3 tools/fixed/run_qnn_reference.py build/device-inputs build/qnn-candidates \
    build/qnn-ev/<场景>-<策略> --policy <策略> --scene short --evidence $A
python3 tools/fixed/run_qnn_reference.py build/device-inputs build/qnn-candidates \
    build/qnn-ev/<场景>-<策略> --policy <策略> --scene long --evidence $A --qnn-prefix
python3 tools/fixed/compare_qnn_outputs.py $A build/qnn-compare.tsv \
    candidates=build/qnn-runs evidence=build/qnn-ev
python3 tools/fixed/locate_qnn_divergence.py build/device-inputs $A \
    /home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-boundaries.tar.gz build/qnn-locate
```

`candidates` 指阶段 1 的运行（候选常量，long 用自生成前缀）。

## 权重与编码

- 七个投影共 14909440 个权重码值和全部逐行 scale 与阶段 1 候选完全相同，状态改为
  `QUALIFIED_BY_EVIDENCE`。
- 四张图的全部激活编码和两个 K/V U8 转换编码与数值契约一致（不一致项 0）。
- RmsNorm epsilon 为 9.999999974752427e-07（FP32 的 1e-6）。

## 常量

| 常量 | 码值数 | 与候选不同的码值数 |
| --- | ---: | ---: |
| rms1_gamma | 896 | 0 |
| rms2_gamma | 896 | 0 |
| q_bias | 896 | 1 |
| k_bias | 128 | 0 |
| v_bias | 128 | 0 |

候选 scale 与 QNN scale 只有 FP32 级差异，offset 全部相同。用 QNN 编码重新量化 FP32 原值：
`rms2_gamma` 在四个策略下都差 1 个码值，`q_bias` 在三个 fp64 策略下差 1 个、在
`fp32_combined_half_away` 下为 0。QNN 常量的换算规则不完全是这四个策略中的任一个；
归档码值已直接使用，不依赖该规则。

`rope_sign` 实际为 ±0.9999847407452762（不是 ±1），`attention_scale` 为
0.12499999997089617；`o_in_zero` 与两个 RMSNorm bias 为 0。

## RoPE 输入

从本仓库 RoPE 表按四个策略量化，与真机 `cos`、`sin` 码值不完全一致：三个 fp64 策略下
short 为 12、20 个（共 32768），long 为 10、8 个（共 8192）；fp32 策略下 short 48、66，
long 22、24。真机 `cos`、`sin` 两个半区在全部位置相同，假设
`rope_cos_sin_repeated_halves` 成立。`--evidence` 运行直接使用真机码值。

## 与真机输出对照

默认策略 `fp64_combined_half_away`：

| 输入 | 场景 | 张量 | 相同码值 / 总数 | 最大码差 | 相对 L2 中位 | 相对 L2 最大 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| candidates | short | hidden_out | 89758 / 458752 | 81 | 1.4617e-03 | 6.7208e-03 |
| evidence | short | hidden_out | 89803 / 458752 | 83 | 1.4631e-03 | 6.7263e-03 |
| evidence | short | k_out | 27441 / 65536 | 5 | 2.1530e-04 | 8.5398e-04 |
| evidence | short | v_out | 11690 / 65536 | 10 | 4.9233e-04 | 2.4924e-03 |
| candidates | long | hidden_out | 7455 / 114688 | 103 | 4.8060e-03 | 1.2133e-02 |
| evidence | long | hidden_out | 7522 / 114688 | 103 | 4.7772e-03 | 1.2161e-02 |
| evidence | long | k_out | 6874 / 16384 | 5 | 2.3060e-04 | 2.9109e-04 |
| evidence | long | v_out | 3014 / 16384 | 1737 | 5.4681e-04 | 2.6224e-02 |

其余策略见 `build/qnn-compare.tsv`。

- 换用 QNN 常量、权重、epsilon、RoPE 输入和初始 KV 后，差异几乎不变，常量不是分歧来源。
- `k_out`、`v_out` 只依赖当前输入，已经有多数码值不同。分歧出现在前半段节点内部
  （RMSNorm、投影、Bias Add、RoPE），即假设 `node_output_fp64` 与 HTP 实现不符。四个
  舍入策略都不能消除它。
- long 的 `v_out` 最大码差 1737 出现在位置 3996，原因见下文。

## 中间边界张量

归档 `qnn-evidence/qnn-0.3c-boundaries.tar.gz`，SHA-256
`ad3a06fbc595ff6cbb2dde577df694702569423cb9727cb61b1e05b64f6ffd49`。来源是兄弟仓库提交
`0afc96d`（分支 `qnn-boundary-capture`）记录的 x86 HTP 模拟器单步采集。

门槛经 2026-12-08 同意放宽为：只有 `hidden_out`、`k_out`、`v_out` 与真机逐字节一致的位置
算证据，其余记缺失。12 个位置中 6 个一致（short 0、1、2、83、498，long 3996），6 个不一致
（short 50、207、464、487，long 3968、4065）。这些张量是模拟器数据，不是设备数据。

对不一致位置做过 `hidden_in` 单码值加减 1 的诊断搜索（临时脚本，不是证据）：207、464、487
存在使三项输出全部一致的改动，在图内表现为 `rms1` 的一两个元素差 1；50、3968 最好仍差
1 个码值，首个改变处在 `residual1`、`rms2`；4065 未搜完。推断（未证实）：模拟器与真机在
RMSNorm 输出上偶有单个元素舍入不同。

## 首处分歧

级联比较（从 QNN 的 `hidden_in` 码值连续执行）：6 个位置、4 个策略下，第一处分歧都是
第一个节点 `rms1`，最大码差 1。

## 逐节点裁定

逐节点比较时每个节点的输入都换成 QNN 码值，6 个位置合计。

下列运算在全部位置和策略下逐码值一致：SliceHigh、SliceLow、ConcatHalves、GatherHeads、Scale、AddZero、ConcatPast。`Reorder` 只在 `v_out` 上有差异
（见下文），其余重排逐码值一致。`hidden_in` 换算一行是用 FP32 原值复算与归档码值之差。

| 运算 | 比较码值数 | 不同数（默认策略） | 最大码差 | 四策略不同数范围 |
| --- | ---: | ---: | ---: | --- |
| hidden_in 换算 | 5376 | 1 | 1 | 1–4 |
| RmsNorm | 10752 | 5367 | 1 | 5367–5385 |
| WeightMatMul | 76032 | 17385 | 7 | 17385–17468 |
| BiasAdd | 6912 | 196 | 1 | 195–196 |
| Reorder | 153724 | 173 | 1737 | 173–173 |
| Sign | 6144 | 537 | 1 | 526–537 |
| Mul | 70656 | 5299 | 1 | 5248–5299 |
| Add | 81086 | 949 | 1 | 949–1070 |
| K/V U8 转换 | 8218112 | 16198 | 1 | 16198–32235 |
| ScoreMatMul | 64204 | 54130 | 12 | 54130–54141 |
| Softmax | 64204 | 16847 | 310 | 16847–16847 |
| ValueMatMul | 5376 | 3066 | 5 | 3066–3074 |
| Sigmoid | 29184 | 20818 | 5 | 20818–20821 |

没有任何已命名策略能复现上表中的运算，状态 `UNRESOLVED`。最小反例（首个不同元素及两侧
码值）见 `build/qnn-locate/nodes.tsv`。因此激活舍入仍为 `ROUNDING_UNRESOLVED`。

### 投影输出换算的探索

猜想 HMX 用有限精度乘数做输出换算，按不同乘数精度重算七个投影的不同码值数：

| 投影 | 码值数 | fp64 | fp32 | 15 位尾数（舍入） | 19 位尾数（舍入） | 24 位尾数（舍入） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q | 5376 | 1361 | 1360 | 1382 | 1354 | 1361 |
| k | 768 | 216 | 216 | 230 | 218 | 216 |
| v | 768 | 405 | 405 | 411 | 406 | 405 |
| o | 5376 | 514 | 514 | 536 | 513 | 514 |
| gate | 29184 | 6788 | 6787 | 6861 | 6792 | 6789 |
| up | 29184 | 7670 | 7668 | 7691 | 7686 | 7668 |
| down | 5376 | 431 | 431 | 450 | 429 | 431 |

乘数精度在 15 位以上时不同数基本不变，乘数精度不是分歧来源。差异更可能在累加本身
（例如输入拆分、截断或累加顺序），尚未验证。本节只是探索，没有加入参考实现的策略。

### `v_out` 不经过 `v` 的饱和

long 位置 3996 的第 73 个元素：`v` 编码上限 4.0058，QNN 的 `v` 在此饱和（65535），而
`v_out` 为 4.3018（码值 59641）；按饱和后的 `v` 换算应为 57904，相差 1737。说明编译后的
图中 `v_out` 不是从量化后的 `v` 派生的。参考实现按节点表依次量化，在这类元素上与 QNN
不同。这也解释了前文 long `v_out` 的最大码差。

## RmsNorm 裁定

本节晚于上文：上文的对照表和逐节点表来自 RmsNorm 仍按运行策略舍入的参考实现，保留作记录。

规则：节点内部用 FP64 计算，输出码值为 `floor(real / scale - offset)`（向负无穷取整），再按编码
范围钳位。依据是 6 个位置的 `rms1`、`rms2` 共 10752 个码值：QNN 码值减 FP64 精确码值全部落在
区间 (-1, 0]；按上述规则逐节点复算，四个策略下不同数均为 0。同样向下取整但用 FP32 复算
（临时脚本，不是证据）仍有零星不同，故取 FP64。

参考实现对 RmsNorm 固定使用该规则，不随 `--policy` 改变。级联比较中首处分歧从 `rms1` 后移到
`q_matmul_split`（6 个位置、4 个策略一致）。复算命令同“复算方法”中的
`locate_qnn_divergence.py`。

限制：这些中间张量来自 x86 HTP 模拟器，不是设备数据；前文推断的模拟器与真机在 RMSNorm 输出上
的偶发单元素差异未在本节排除。换用新参考后的整块输出对照尚未重算。

## 投影（WeightMatMul）裁定

规则（`u` 为无符号输入码值，`x_offset` 为输入编码 offset）：

```
acc = (floor(Σ w·u / 256) + round_half_down(Σ w · x_offset / 256)) × 256
out = round_half_up(round_half_up(acc × w_scale × x_scale / out_scale × 256) / 256) − out_offset
```

七个投影在 6 个位置共 76032 个码值上的逐节点不同数（四个策略相同）：

| 形式 | 不同数 |
| --- | ---: |
| 原参考（精确累加） | 17385 |
| 两项截到 256，零点项 half-up，末级一次舍入 | 756 |
| 同上，零点项改 half-down | 194 |
| 同上，末级改为经 8 位小数的两级舍入（现用） | 62 |

原参考一行是默认策略的数。中间两行来自临时脚本的穷举，不是证据归档的一部分。
现用规则的不同数按投影为 q 7、k 0、v 3、o 3、gate 20、up 23、down 6，最大码差均为 1。

确定程度：累加的 256 粒度和零点项 half-down 解释了绝大部分差异；末级两级舍入是经验拟合，
仍有 62 个临近 .5 的码值对不上，HTP 的实际换算形式未确定。

级联比较中 6 个位置的首处分歧：位置 0、83、498、3996 仍在 `q_matmul_split`（不同数 4、1、1、1）；
位置 1、2 后移到 `q`（Bias Add，各 13 个）。以上均为模拟器张量；整块输出对照尚未重算。

## BiasAdd 与 Add 裁定

规则：两个输入的乘数 `scale / out_scale` 按较大者的指数共同定点化，保留 15 位；
`(a + a_offset) × Ma + (b + b_offset) × Mb` 精确求和，再 half-up 舍入到输出码值。BiasAdd 的
第二个输入是偏置常量的码值和它自身的编码，参考实现从归档或候选常量取该编码。

6 个位置的逐节点比较（四个策略相同）：

| 运算 | 比较码值数 | 原不同数（默认策略） | 现不同数 |
| --- | ---: | ---: | ---: |
| BiasAdd | 6912 | 196 | 0 |
| Add | 81086 | 949 | 0 |

级联比较的首处分歧：位置 0、83、498、3996 仍在 `q_matmul_split`，位置 1 在
`v_matmul_split`（1 个），位置 2 在 `q_rope_signed`（Sign，79 个）。仍是模拟器张量。

## Sign 与 Mul（未裁定）

状态 `UNRESOLVED`，参考实现未改。本节来自临时脚本的探索，不是证据归档的一部分。

观察：以 FP64 精确值 `t = (a + a_offset) × (b + b_offset) × scale_a × scale_b / out_scale − out_offset`
为基准，`rope_signed`、`silu`、`silu_product` 的 QNN 码值基本符合 `floor(t + 0.5 + δ)`。δ 在单个
节点内接近常数，编码相同的位置给出相近的值，约在 0.03 到 0.125 个码值之间。乘数近似为 2 的
整数幂的 `k_rope_signed`（位置 1、2、83、498、3996）没有不同。

| 节点 | 码值数 | δ = 0 时不同数 | δ = 1/8 时不同数 |
| --- | ---: | ---: | ---: |
| Sign（q、k 的 `rope_signed`） | 6144 | 537 | 128 |
| `silu`、`silu_product` | 58368 | 4949 | 2231 |

试过的乘数定点位数、乘积预移位、输出 offset 按有限精度并入累加、offset 乘积项取整，都给不出
各节点的 δ。固定 δ = 1/8 只是经验值，不写入参考实现。`rope_cos`、`rope_sin` 两类 Mul（默认
策略不同 350 个）未分析。

## 裁定后的整块对照

日期：2026-12-09。参考实现含上文 RmsNorm、投影、BiasAdd、Add 四项裁定。命令同“复算方法”，
`--evidence` 运行输出到 `build/qnn-ev-htp`，long 用 `--qnn-prefix`，对照结果在
`build/qnn-compare-htp.tsv`。对照对象是真机输出。默认策略 `fp64_combined_half_away`，
“原”为上文“与真机输出对照”表中 evidence 各行：

| 场景 | 张量 | 总数 | 相同码值（原 → 现） | 最大码差（原 → 现） | 相对 L2 中位（原 → 现） | 相对 L2 最大（原 → 现） |
| --- | --- | ---: | --- | --- | --- | --- |
| short | hidden_out | 458752 | 89803 → 110447 | 83 → 109 | 1.4631e-03 → 1.1906e-03 | 6.7263e-03 → 6.7091e-03 |
| short | k_out | 65536 | 27441 → 57209 | 5 → 2 | 2.1530e-04 → 7.4158e-05 | 8.5398e-04 → 1.1371e-04 |
| short | v_out | 65536 | 11690 → 45403 | 10 → 3 | 4.9233e-04 → 1.2320e-04 | 2.4924e-03 → 2.2787e-04 |
| long | hidden_out | 114688 | 7522 → 7837 | 103 → 68 | 4.7772e-03 → 4.4887e-03 | 1.2161e-02 → 5.7748e-03 |
| long | k_out | 16384 | 6874 → 15806 | 5 → 2 | 2.3060e-04 → 3.8059e-05 | 2.9109e-04 → 7.1474e-05 |
| long | v_out | 16384 | 3014 → 12396 | 1737 → 1737 | 5.4681e-04 → 1.2040e-04 | 2.6224e-02 → 2.6222e-02 |

- `k_out`、`v_out` 明显接近真机；long `v_out` 的 1737 是上文的饱和问题，未处理。
- `hidden_out` 改善很小，多数码值仍不同，short 最大码差反而变大。推断（未逐项证实）：剩余差距
  主要来自尚未裁定的注意力和 FFN 节点。
- 四个策略的结果仍不相同，本节不选定策略，也不设门。

## 注意力裁定

日期：2026-12-09。规则：

- ScoreMatMul、ValueMatMul：与投影同一形式。输入（`q_rope`、`attention_probs`）为 U16 激活，
  转换后的 U8 K/V 码值加其 offset 充当有符号权重。
- K/V 的 U16→U8 转换（两个 scale 之比为 256）：记 `c = in_offset − 256 × out_offset`，
  `code = floor((u + c + 128 + (c & 1)) / 256)`，再钳位到 0–255。即余数 127/256 仅在 `c` 为奇数时
  进位。`c & 1` 项是经验归纳，来自 6 个位置上出现的几组 offset。其他 scale 比没有证据，
  参考实现仍按运行策略舍入。

6 个位置的逐节点比较（默认策略；ScoreMatMul、ValueMatMul、转换在四个策略下相同）：

| 运算 | 比较码值数 | 原不同数 | 现不同数 | 现最大码差 |
| --- | ---: | ---: | ---: | ---: |
| K/V U8 转换 | 8218112 | 16198 | 0 | 0 |
| ScoreMatMul | 64204 | 54130 | 72 | 1 |
| ValueMatMul | 5376 | 3066 | 7 | 1 |

与真机整块输出对照（默认策略，“原”为上节“现”；输出在 `build/qnn-ev-att`、
`build/qnn-compare-att.tsv`）：

| 场景 | 张量 | 总数 | 相同码值（原 → 现） | 最大码差（原 → 现） | 相对 L2 中位（原 → 现） | 相对 L2 最大（原 → 现） |
| --- | --- | ---: | --- | --- | --- | --- |
| short | hidden_out | 458752 | 110447 → 187140 | 109 → 42 | 1.1906e-03 → 6.8599e-04 | 6.7091e-03 → 4.6412e-03 |
| long | hidden_out | 114688 | 7837 → 7881 | 68 → 69 | 4.4887e-03 → 4.4912e-03 | 5.7748e-03 → 5.5853e-03 |

`k_out`、`v_out` 不经过注意力，数值与上节相同。short 明显改善，long 基本不变。逐节点比较中
仍未裁定的是 Softmax（16847 / 64204，最大码差 310）、Sigmoid（20818 / 29184，最大 5）、
Mul（5299 / 70656）和 Sign（537 / 6144）；long 的剩余差距推断与 Softmax 有关，尚未证实。

## Softmax 裁定

日期：2026-12-09。

归因（临时脚本，不是证据）：在 long 位置 3996 把某节点及之前的张量换成 QNN 码值、其后自由执行，
上节参考的 `hidden_out` 码差均方根在换到 `qk` 时为 5.95，换到 `attention_probs` 时降到 0.46。
Softmax 是 long 差距的主因。

规则：`d` 为行最大码值减本码值，`e = floor(exp(−d × in_scale) × 32768)`，
输出为 `floor(e / Σe / out_scale)`，再钳位。即指数保留 15 位小数向下截断（小于 2^-15 的尾部不进入
分母），概率向下取整。6 个位置的逐节点不同数从 16847 降到 466（共 64204），最大码差从 310 降到 7，
四个策略相同。分段线性查表一类的形式可进一步减少不同数（临时脚本中最少 239），但依赖多个拟合
参数，没有采用；HTP 的实际指数实现未确定。

与真机整块输出对照（默认策略，“原”为上节“现”；输出在 `build/qnn-ev-sm`、
`build/qnn-compare-sm.tsv`）：

| 场景 | 张量 | 总数 | 相同码值（原 → 现） | 最大码差（原 → 现） | 相对 L2 中位（原 → 现） | 相对 L2 最大（原 → 现） |
| --- | --- | ---: | --- | --- | --- | --- |
| short | hidden_out | 458752 | 187140 → 226498 | 42 → 42 | 6.8599e-04 → 5.0694e-04 | 4.6412e-03 → 4.9677e-03 |
| long | hidden_out | 114688 | 7881 → 63814 | 69 → 22 | 4.4912e-03 → 4.4066e-04 | 5.5853e-03 → 1.6064e-03 |

## `v_out` 裁定

日期：2026-12-09。规则：`v_out` 由 `v_matmul_split` 与 `v_bias` 按 BiasAdd 规则直接换算到 `v_out`
编码，不经过量化（及饱和）后的 `v`。6 个位置的 `Reorder` 不同数从 173 降到 5（共 153724，
最大码差 1）。上文“`v_out` 不经过 `v` 的饱和”一节的问题由此解决。

与真机整块输出对照（默认策略，“原”为上节参考；输出在 `build/qnn-ev-vout`、
`build/qnn-compare-vout.tsv`）：

| 场景 | 张量 | 总数 | 相同码值 | 最大码差 | 相对 L2 中位 | 相对 L2 最大 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| short | hidden_out | 458752 | 256993 | 43 | 4.3963e-04 | 4.9680e-03 |
| short | k_out | 65536 | 57209 | 2 | 7.4158e-05 | 1.1371e-04 |
| short | v_out | 65536 | 61916 | 3 | 0.0000e+00 | 1.8025e-04 |
| long | hidden_out | 114688 | 69160 | 14 | 4.2462e-04 | 1.5375e-03 |
| long | k_out | 16384 | 15806 | 2 | 3.8059e-05 | 7.1474e-05 |
| long | v_out | 16384 | 16295 | 2 | 0.0000e+00 | 9.0772e-05 |

## 仍然阻塞

Sigmoid、Mul、Sign 的内部算法与舍入；Softmax 的剩余差异；矩阵乘末级换算的少量差 1；设备侧中间张量；T512。宿主参考运行的 `block_status` 保持 `NOT_READY`；设备路线的验收状态见 `contracts/fixed/qnn_aligned_acceptance.json`。
