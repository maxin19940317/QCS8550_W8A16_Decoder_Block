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
- long 的 `v_out` 最大码差 1737 出现在位置 3996，原因未查。

## 中间张量（未登记为证据）

在兄弟工程用 x86 HTP 模拟器单步运行，输入取真机 `cos`、`sin` 和过去缓存码值，
`hidden_in` 按设备 Host 的换算规则复算。要求 `hidden_out`、`k_out`、`v_out` 与真机逐字节
一致。12 个位置中 6 个一致（short 0、1、2、83、498，long 3996），6 个不一致（short 50、
207、464、487，long 3968、4065）。

对其中的位置 207 逐个把 `hidden_in` 的一个码值加减 1 做搜索：只有第 39 个元素加 1 时，
三个输出的 1152 个码值全部与真机一致（单独运行与批内运行结果相同）。这说明该位置的
模拟器与真机一致，差异在复算的输入上。但原因没有查清：该元素舍入前的值是
28671.06，按设备 Host 源码中的换算应得 28671，而与真机一致的输入是 28672。其余 5 个
不一致位置没有做这项搜索。

阶段 2 计划规定任一不一致即停止，因此中间张量**没有**打包、没有登记，Task 5、6 未完成。
采集脚本 `tests/qnn_phase0/capture_boundaries.py` 在兄弟仓库中，尚未提交。
