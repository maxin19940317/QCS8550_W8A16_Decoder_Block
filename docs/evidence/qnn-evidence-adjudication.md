# QNN 原始证据裁定

日期：2026-12-08。证据归档 `qnn-evidence/qnn-0.3c-formal-d2.tar.gz`，SHA-256
`fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。固定路线
`block_status` 仍为 `NOT_READY`；本文不设任何门。归档只有一份，异机备份尚未完成。

## 复算方法

```bash
A=/home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-formal-d2.tar.gz
python3 tools/qnn_evidence.py verify $A
python3 tools/adjudicate_qnn_constants.py $A build/qnn-candidates \
    build/device-inputs/constants.bin build/qnn-adjudication
python3 tools/run_qnn_reference.py build/device-inputs build/qnn-candidates \
    build/qnn-ev/<场景>-<策略> --policy <策略> --scene short --evidence $A
python3 tools/run_qnn_reference.py build/device-inputs build/qnn-candidates \
    build/qnn-ev/<场景>-<策略> --policy <策略> --scene long --evidence $A --qnn-prefix
python3 tools/compare_qnn_outputs.py $A build/qnn-compare.tsv \
    candidates=build/qnn-runs evidence=build/qnn-ev
python3 tools/locate_qnn_divergence.py build/device-inputs $A \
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

## 仍然阻塞

激活舍入与节点内部算法；设备侧中间张量；T512。固定路线 `block_status` 保持 `NOT_READY`。
