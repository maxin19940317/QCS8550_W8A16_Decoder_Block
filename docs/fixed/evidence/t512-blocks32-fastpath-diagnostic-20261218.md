# Fixed T512：INT32 投影快路径与双精度调用诊断

## 范围和结论

状态：**诊断通过**。本次只诊断 `qnn_aligned_fixed_a16_v1` 的 T512
七投影，不是新的优化实现、整块性能验收或默认路径晋级。
真实 HMX 全尺寸探针每次计算 6,488,064 个码，全部等于登记输入中的独立参考；
其中整数重定标快路径 6,488,042 个、回退 22 个，回退率约 0.000339%。
这是指定输入、单线程诊断构建的命中情况，不是整块并行构建的运行时计数。
全部实际回退均须保留，不能据此省略。

## 构建、输入和测量方法

- 设备：QCS8550 / kalama，显式 transport 1；设备身份及执行命令见归档。
  SDK 为 Hexagon 6.6.0.0，编译器为 19.0.07；编译器与 HexKL 头文件、库均与
  `artifacts/manifest.sha256` 核对。
- 代码输入来自已登记的
  `source/t512-full-project-code-fixture-20261216.tar.gz`，SHA-256 为
  `f3f3444a7728a18803625b4c5fff784df55223be6c4097494229d66cd9bc5ca1`。
  本机 `artifacts/source/` 中没有该独立归档，本次证据包内保留了同 SHA 的副本；
  运行前另核对 identity 及全部 16 个文件。设备上的文件哈希与主机逐项一致。
- 七投影采用真实 HMX 指令得到 INT32 partial，再调用
  `fixed_prefill_project_blocks_prepared`。一轮预热、五轮重复均逐码比较参考。
  每个输出另在计时段外调用与生产相同的整数判断，快路径返回的码也与生产结果比较；
  分类总和必须等于逐码检查数。额外遍历会扰动执行，**探针时间不用于性能结论**。
- 探针启用 `PROJ_PRECOMPUTE`、`PROJ_INTEGER`、`PROJ_CACHED`、`PROJ_BLOCKS32`
  及仅探针使用的统计开关；不启用整块的行并行和 FFN 分组。详细编译参数、
  执行件哈希、源码及设备日志保存在归档，不应将本探针冒称整块执行件。
- 探针使用的 `fixed_prefill_kernels.c`、`fixed_kernels.c`、
  `fixed_prefill_hmx.c` 哈希与上一轮整块候选构建身份相同；其他 flags、编译选项、
  调度、activation 来源和调用边界不同，不能据此声称已测该整块的动态命中率。

## 真机逐码与命中数

每轮结果一致。六轮合计比较 38,928,384 个码，均无差异；
它们是对同一输入的重复，并非不同输入样本。

| 投影 | 每轮码数 | 快路径 | 回退 |
| --- | ---: | ---: | ---: |
| Q | 458,752 | 458,751 | 1 |
| K | 65,536 | 65,536 | 0 |
| V | 65,536 | 65,536 | 0 |
| O | 458,752 | 458,748 | 4 |
| Gate | 2,490,368 | 2,490,355 | 13 |
| Up | 2,490,368 | 2,490,364 | 4 |
| Down | 458,752 | 458,752 | 0 |
| 合计 | 6,488,064 | 6,488,042 | 22 |

## 上一轮真实候选的静态反汇编

分析对象是上一轮无 profile 候选 DSP skel，SHA-256
`71d9de10955eaf3d269c8f5405d3747ce638ed84e7c3efef110faaf41abb178b`；
反汇编 SHA-256 为
`d10d9a7d6938dd5aed8b7b062a846eea66cee8a59678ecabbc201048a80e7ad8`。
以下数字是**函数内静态调用点数**，不是动态执行次数或耗时。

| 函数 | 可见调用及源码控制流 |
| --- | --- |
| `fixed_rmsnorm` | `__hexagon_divdf3` 3 处、`sqrt` 1 处、`floor` 1 处；源码中一次除法及 sqrt 用于行统计，输出逐元素含两次除法和一次 floor。 |
| `fixed_input_encode_finite` | `__hexagon_divdf3` 与 `floor` 各 1 处，源码位于逐元素编码循环。 |
| `rope_output_code` | `ldexp` 与 `floor` 各 1 处，对应最终 `add_code`；`node_code` 4 处对应条件路径。 |
| `rope_rows` | `__hexagon_divdf3` 2 处、`frexp` 1 处、`ldexp` 2 处、`llround` 2 处；不能把它们全归入每元素输出循环。 |
| `fixed_prefill_project_blocks_prepared` | `floor` 2 处均在整数重定标失败的 binary64 回退；另有 `memcpy` 和有限值检查。 |
| `fixed_prefill_swiglu_hvx` | 有 1 处 `node_code` 调用；`node_code` 内有 `__hexagon_divdf3` 和 `floor` 各 1 处。存在调用点不代表其动态次数。 |

静态分析不证明任一调用耗时占比、运行次数或调用链命中率。
上一轮 profile 中投影重定标 p50 为 293.505 ms、RoPE 为 288.852 ms、
RMS 为 257.759 ms；各列独立 p50，不能相加或作为无埋点 wall。
完整调用 A/B 的身份、边界及限制见
[通道预检查报告](t512-requant-channel-precheck-20261218.md)。

## 判断和下一步

该输入上投影回退很少，因此优化应优先减少**整数快路径**每码的计算、
重排和中间存储；只针对 binary64 回退无法解释整个投影重定标成本。
可先在独立全尺寸探针验证 SoA 和真正的批量计算，再检查边界回退与
失败不提交语义；未通过逐码与无 profile 整块交错 A/B 前不得晋级。
RoPE 最终加法及 RMS 的整数/除法简化仍需证明原 binary64 逐次舍入等价，
并做逐节点比较，不能仅按数学等价替换。

本次未重新采集 RoPE、SwiGLU 的当前整块命中数，也未测新候选 wall、
算子级 PMU 或可比的持续硬件上限；这些仍为未知。

## 归档与复核

证据包为 `artifacts/source/t512-blocks32-fastpath-diagnostic-20261218.tar.gz`，
SHA-256 `7bb25c1b1d4a844fae910e8fcd64f04dcb149f2cad63b46a59a4ba2502656206`，
已登记 manifest。包内含原始 `diagnostic/report.txt`、完整构建和执行身份、
探针源码、候选 skel 与反汇编，以及上述登记输入归档副本。
逐项读取每个 `blockstats_rep` 的 fast/fallback 与对应 `op_rep` 的
`codes_checked`，按轮次求和并检查六轮一致，即可复算表格；
`FULL_PROJECT_PROBE status=0` 表示逐码检查与探针自检成功。
