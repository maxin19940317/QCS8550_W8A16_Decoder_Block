# QNN 权重候选与当前权重差异审计

日期：2026-12-08。状态：`DOCUMENTED_CANDIDATE`，权重舍入仍为 `ROUNDING_UNRESOLVED`。

## 输入与命令

- 模型：清单 `source/model.safetensors`
  （`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`）；
- 当前权重：清单 `weights.bin`
  （`68eb6bdd9d474ebc1a56578531f89b716fa813de9ae911d2c67294cf331a5e39`）；
- `python3 tools/fixed/qnn_candidates.py MODEL build/device-inputs/weights.bin build/qnn-candidates`。

生成的 `weights_candidate.bin` SHA-256 为
`3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af`。`weights.bin` 未改写。

## 逐投影差异

| 投影 | scale 差异数 | 码值差异数 | 最大码差 | 权重总数 |
| --- | ---: | ---: | ---: | ---: |
| q | 0 | 208 | 1 | 802816 |
| k | 0 | 33 | 1 | 114688 |
| v | 0 | 23 | 1 | 114688 |
| o | 0 | 237 | 1 | 802816 |
| gate | 0 | 1278 | 1 | 4358144 |
| up | 0 | 1345 | 1 | 4358144 |
| down | 0 | 723 | 1 | 4358144 |
| 合计 | 0 | 3847 | 1 | 14909440 |

合计 3847 与冻结方向文档记录的差异数相同。这说明候选生成过程复现了该记录的数量，
不能证明候选码值等于 QNN 权重字节：原始字节不在允许来源中。

## 常量候选

两个 RMSNorm gamma 与三个 bias 按含零的 min/max 仿射公式生成，scale 与
`position0-constants.tsv` 的 4 位有效数字一致，状态 `DERIVED_CANDIDATE`。其余常量用
精确值，状态 `EXACT_VALUE_ENCODING_UNKNOWN`。
