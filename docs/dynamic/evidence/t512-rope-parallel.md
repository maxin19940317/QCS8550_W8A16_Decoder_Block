# Dynamic T512 的并行 bias 与 RoPE

日期 2026-12-14。该候选尚未晋级，默认实现不变。显式开关为
`-DDECODER_BLOCK_T512_ROPE_PAR`，要求 `-DDECODER_BLOCK_T512_PREP`（T512 四 worker 前处理）。
候选仅作用于空 KV、512 行的 T512 批处理；short、long 及 decode 沿用原串行循环。

## 动机

历史最快配置（`PREFILL_BLOCK=32`、`T512_PREFILL_64`、`ATTN_BATCH=3`、`PROJ_OPT=2`、`T512_PREP`、
`QNT_EXACT`、`TAIL_EXACT`、`RES_EXACT`、`SOFTMAX_HVX`、`SWIGLU_HVX`、`SWIGLU_RECIP`、`QK16_HMX`）的
控制组 profile 中，`bias_rope` 在调用线程上逐行串行执行：Q 的 896 个 bias 加法、K/V 各 128 个、
Q/K 的 RoPE 和 K/V 的有限性检查。该段 p50 为 **13.896 ms**，是 attention 之外最大的一段串行
调用线程工作。同一 profile 的其余分段 p50：`qk`（含 softmax 与 AV）49.508、`swiglu` 约 25、
`gate_up` 约 23 ms，均已使用 worker。

## 实现

每个 64 行块把 `bias + RoPE + K/V 有限性检查` 交给现有四 worker 池，按行交错分配
（`prefill_prepare.h` 的 `decoder_block_rope_part`）。每行独立，逐元素表达式和顺序与原串行
循环相同；构建带 `-ffp-contract=off -fno-vectorize -fno-slp-vectorize`，因此结果不依赖 part 数。
任一 part 发现 K 或 V 非有限即返回 `DECODER_BLOCK_BLOCK_NUMERIC`，沿用调用成功后才提交的路径。

## 验证

- `tests/dynamic/unit/test_rope_par.sh`：v73 模拟器上对 1–64 行、1/2/3/4 part 比较与串行参考的
  逐位一致，并检查 K、V 中的 NaN、±Inf 在任意 part 划分下都被拒绝。256 个用例 `failed=0`。
- 控制组与候选的栈审计均通过：无 profile 调用链 5672/8192 B，profile 6144/8192 B（候选 6176）；
  worker 链 3904/4096 B（控制）、3360/4096 B（候选）。
- 两臂构建身份仅 `-DDECODER_BLOCK_T512_ROPE_PAR` 及由此变化的执行件、反汇编、符号哈希不同；源码
  与 build-script 哈希逐项相同。设备为契约设备（serial SHA-256 与 `contracts/dynamic/acceptance.json`
  一致，fingerprint 相同），五个输入哈希与 `artifacts/manifest.sha256` 一致。

## 设备结果

无 profile，`run_device.py --mode smoke`，transport 1。先各做一次预热，再做五组控制/候选交替
样本（每个样本是一次 T512 prefill 调用，顺序为控制在前）。未锁频，结果为 ADVISORY。

| 配对 | 控制 | 并行 RoPE | 差值 |
| --- | ---: | ---: | ---: |
| 1 | 130.607 ms | 121.494 ms | −9.113 ms |
| 2 | 124.081 ms | 113.967 ms | −10.115 ms |
| 3 | 141.546 ms | 113.598 ms | −27.949 ms |
| 4 | 125.054 ms | 130.209 ms | +5.155 ms |
| 5 | 139.295 ms | 121.181 ms | −18.114 ms |

T512 p50 为 **130.607 → 121.181 ms**，差 **−9.427 ms**。五对中四对候选更快，第四对更慢，单次样本
波动达到 ±10 ms，因此该 p50 差只说明方向和量级，不是精确收益。五对的 short、long、prefill 以及
T512 后 decode 的 hidden、K、V 输出在两臂间**逐字节一致**，所以数值质量与控制组相同；控制组此前
已通过独立 CPU 参考门，本次没有重新计算该门。

同源码的 profile 构建在同一设备上采样（普通 profile 模式，每次 1 次预热加 5 次采样，两臂各运行
两次，共 10 个 T512 样本），两臂 T512 输出哈希相同：

| profile p50 | 控制 | 并行 RoPE |
| --- | ---: | ---: |
| `bias_rope` | 13.896 ms | **4.558 ms** |
| 互斥 DSP 分段逐样本求和 | 139.930 ms | 130.664 ms |
| Host wall | 149.988 ms | 142.213 ms |

分段求和减少 9.27 ms，与 `bias_rope` 本段的减少量（9.34 ms）一致，说明交替样本中的差值主要来自
这一段。剩余 4.558 ms 远高于按指令数估计的计算时间，推测受缓存缺失限制，本次未验证。

## 未覆盖项

- profile 采样的 `run_profile.py` 不记录 serial 哈希。采样后在同一 transport 上核对了
  `adb get-serialno` 的 SHA-256 和 fingerprint，结果记录在归档的 `rope-ab/serial.sha256` 与
  `device-check.txt`，但那不是采样当时由 runner 写入的绑定。
- 未做端到端的 K/V 非有限故障注入；非有限路径仅由上述模拟器单元测试覆盖。
- 未锁频、未测温度；每个样本只有单次调用，没有对 profile 与无 profile 做严格同源配对。
- 未与 decode、short、long 的性能比较，因为候选不影响它们。

## 旁注：v73 没有原生 IEEE FP32 向量乘加

SDK 头文件声明了 `Q6_Vsf_vmpy_VsfVsf` 和 `Q6_Vsf_vadd_VsfVsf`，但 `hexagon-clang -mv73` 对它们报
`Cannot select: intrinsic`，因此无法用单条指令替换 `exact_fp32.h` 的整数域精确乘；精确缩放、
量化和残差仍须沿用现有仿真。

## 归档与复算

设备输出、四个构建的身份文件和执行件、分析脚本登记为
`source/t512-rope-parallel-device-20261214.tar.gz`（SHA-256 见 `artifacts/manifest.sha256`）。解包后：

```bash
mkdir /tmp/rope && /usr/bin/tar -xzf artifacts/source/t512-rope-parallel-device-20261214.tar.gz -C /tmp/rope
python3 /tmp/rope/analysis.py /tmp/rope
```
