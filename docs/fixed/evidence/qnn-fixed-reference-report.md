# 固定编码宿主参考结果

日期：2026-12-08。`block_status=NOT_READY`。以下全部是宿主参考结果，没有设备数据，
没有 QNN 张量对照，不设任何门，不据此选定舍入策略。

## 复算方法

```bash
python3 tools/fixed/qnn_candidates.py MODEL build/device-inputs/weights.bin build/qnn-candidates
python3 tools/fixed/run_qnn_reference.py build/device-inputs build/qnn-candidates \
    build/qnn-runs/<场景>-<策略> --policy <策略> --scene short|long
python3 tools/fixed/analyze_qnn_reference.py build/qnn-runs build/reference build/qnn-report
```

场景目录名为 `short`、`long`、`long-statefulrow0`；后者用 `--scene long
--prefix-row0 stateful`。四个策略各跑一次。具名假设见 `contracts/fixed/qnn_aligned_numeric.md`。
“对动态参考”指逐位置与现有 CPU 参考（动态 W8A16、FP32 KV）输出的相对 L2。
“中位”为普通中位数（偶数个样本取中间两个的平均，与 `tools/common/summarize.py` 一致）。

## long 前缀第 0 行

long 的 3968 行前缀第 0 行用 C4096 L0 图和编码（2026-12-08 裁定，与 short 位置 0 的
做法一致），第 1 至 3967 行用 C4096 stateful。

原计划让第 0 行也用 stateful 编码，保留为诊断变体 `long-statefulrow0`。该编码在位置 0
裁剪严重：`hidden_in` 低端 12、高端 21 个元素饱和。第 0 行 K、V 对动态参考的相对 L2
为 2.74、3.95（L0 编码下为 1.57e-2、1.26e-2），其余行中位 2.5e-3、4.7e-3（最大
9.0e-3、7.6e-2）。位置 0 是后续位置的主要注意力目标，因此该变体 128 个位置全部偏离，
输出中位 0.442，而默认做法为 1.04e-2。

QNN 侧前缀第 0 行的来源未取证（缺失项 `prefix.long.row0`），阶段 2 须核对。

## 对动态参考

| 场景 | 策略 | 中位 | 最大 | 最大位置 | 超过 0.05 的位置数 |
| --- | --- | ---: | ---: | ---: | ---: |
| short | fp64_combined_half_away | 8.1795e-03 | 1.9641e-01 | 207 | 9 |
| short | fp64_combined_half_even | 8.1795e-03 | 1.9620e-01 | 207 | 9 |
| short | fp64_split_half_away | 8.2322e-03 | 1.9636e-01 | 207 | 9 |
| short | fp32_combined_half_away | 8.1756e-03 | 1.9640e-01 | 207 | 9 |
| long | fp64_combined_half_away | 1.0361e-02 | 2.5349e-02 | 3973 | 0 |
| long | fp64_combined_half_even | 1.0328e-02 | 2.5301e-02 | 3973 | 0 |
| long | fp64_split_half_away | 1.0241e-02 | 2.5217e-02 | 3973 | 0 |
| long | fp32_combined_half_away | 1.0331e-02 | 2.5344e-02 | 3973 | 0 |
| long-statefulrow0 | fp64_combined_half_away | 4.4210e-01 | 6.3255e-01 | 3969 | 128 |
| long-statefulrow0 | fp64_combined_half_even | 4.4224e-01 | 6.3301e-01 | 3969 | 128 |
| long-statefulrow0 | fp64_split_half_away | 4.4227e-01 | 6.3309e-01 | 3969 | 128 |
| long-statefulrow0 | fp32_combined_half_away | 4.4215e-01 | 6.3259e-01 | 3969 | 128 |

0.05 只用来列出位置，不是门值。

### 与 QNN formal 报告的一个对应

short 超过 0.05 的 9 个位置在四个策略下都是 83、92、109、206、207、208、464、487、
498，与兄弟仓库 formal-d2 报告中 QNN `hidden_out` 超过 K3-D 门的 9 个位置完全相同；
该报告的最大值为 1.967e-01。两者口径不同（K3-D 的参考是量化常量参考，这里是动态
参考）；两边输入是同一份数据（阶段 2 核对），与 QNN 真机张量的直接比较见
`qnn-evidence-adjudication.md`。

## 策略之间的差异

均相对 `fp64_combined_half_away` 的 `hidden_out`。

| 场景 | 策略 | 不同码值 / 总数 | 最大码差 | 相对 L2 中位 | 相对 L2 最大 |
| --- | --- | ---: | ---: | ---: | ---: |
| short | fp64_combined_half_even | 301242 / 458752 | 106 | 8.1571e-04 | 6.6601e-03 |
| short | fp64_split_half_away | 266810 / 458752 | 38 | 6.5661e-04 | 5.6656e-03 |
| short | fp32_combined_half_away | 162522 / 458752 | 22 | 3.7918e-04 | 2.4323e-03 |
| long | fp64_combined_half_even | 79293 / 114688 | 39 | 9.9446e-04 | 3.7769e-03 |
| long | fp64_split_half_away | 79177 / 114688 | 103 | 9.2179e-04 | 1.2051e-02 |
| long | fp32_combined_half_away | 52860 / 114688 | 27 | 4.1897e-04 | 2.5847e-03 |
| long-statefulrow0 | fp64_combined_half_even | 100446 / 114688 | 60 | 2.4765e-03 | 3.4638e-03 |
| long-statefulrow0 | fp64_split_half_away | 100502 / 114688 | 84 | 2.4858e-03 | 8.9881e-03 |
| long-statefulrow0 | fp32_combined_half_away | 39115 / 114688 | 9 | 3.4387e-04 | 1.0277e-03 |

策略选择会改变大量输出码值，阶段 2 需要用实采张量裁定。

## 饱和

各场景、策略下发生饱和的张量数和元素数合计：

| 场景 | 策略 | 张量项数 | 低端 | 高端 |
| --- | --- | ---: | ---: | ---: |
| short | 三个 fp64 策略 | 8 | 23 | 995 |
| short | fp32_combined_half_away | 8 | 23 | 1657 |
| long | fp64_combined_half_away | 12 | 9 | 989 |
| long | fp64_combined_half_even、fp64_split_half_away | 11 | 8 | 989 |
| long | fp32_combined_half_away | 12 | 8 | 1663 |
| long-statefulrow0 | 三个 fp64 策略 | 12 | 32 | 1053 |
| long-statefulrow0 | fp32_combined_half_away | 13 | 32 | 1727 |

高端饱和多数来自 `cos`：值 1.0 超出固定编码上限 0.99998。逐张量明细在
`build/qnn-report/saturation.tsv`。

## long 前缀身份

3968 行前缀由本阶段参考实现生成，不是 QNN 实采。编码均为 `UFIXED_POINT_16`：
`k_out` scale 0.0004804637865163386、offset -30388；`v_out` scale
0.00017038088117260486、offset -34393。

| 场景 | 策略 | `k.u16` SHA-256 | `v.u16` SHA-256 |
| --- | --- | --- | --- |
| long | 三个 fp64 策略 | `4083f1e100ac7cc7f4a54f525e7b9e58f70bcbaec1460978ab41b33505355e62` | `a0e9f27698dfe0baa78459e00e8a2366469b24ba209a726f98130c2ef412e343` |
| long | fp32_combined_half_away | `5e053582c0a07c829fcc6e8afab6da343eaf816cba0f57772d185958fe07721d` | `ea6cc65b0fd5c09c031aff3b7f11414bc0b0834c5b01b45790172a1106c9a74e` |
| long-statefulrow0 | 三个 fp64 策略 | `90d982140b1d0c99372368c80fa667937c3b321a84e1c60b35261fb7b7e5bec9` | `eaea52abf137a2897c3778d492145a4b85d4ef97b0f0edb2fdba36a25a3149ab` |
| long-statefulrow0 | fp32_combined_half_away | `35640961c518b9d860dad25f88236696b05be36960c34ed7a2a1c6df03b14f65` | `5f1ab8ca3fa560422d24b475088533acf4e238383a705f57f8d2172cd51194b1` |

## 回归

`tests/run_all.sh` 通过（76 个 Python 测试及 C/C++、仿真测试）；
`ee5770b-formal.tar.gz` 复验仍为 `device evidence: PASS`。

## 仍然阻塞

舍入策略、常量码值、QNN 权重字节与边界张量、与 QNN 的第一处分歧、T512 编码。
