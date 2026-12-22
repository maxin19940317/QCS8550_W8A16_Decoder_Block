# R7-P2-04 AV GQA 权重驻留隔离实验

主线已完成独立 ABBA 和真机 memory trace，最终结论为 DEFER（没有稳定 wall 收益），
见 `r7-execution-20261219.md`。主线构建入口保守限定在已有 AV_PANEL + AV_PREFIX 栈；
下文“不依赖”指内核本身和独立测试的最小依赖，不代表 build.sh 接受更宽配置。

## 范围与状态

仅实验，未晋级。生产默认不变。新增显式编译宏
`DECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT`；主代理负责 `scripts/build.sh`
开关和最终组合构建。本实验不修改该脚本、projection COPY4 或任何头文件。

源码改动仅为 `src/fixed/dsp/fixed_prefill_hmx.c` 的 `run_attention_tile`
和真实 HMX `av_backend`。新增定向测试 `tests/fixed/unit/test_r7_av_residency.{c,sh}`。
依赖既有真实 HexKL 后端；`FIXED_PREFILL_HMX_FAKE` 不执行本实验路径，不能用于验收。
实验本身不依赖 KV_PANELS、AV_PANEL、AV_PREFIX、AV_BLOCK_LUT 或 QK_WORKSPACE_OPT；
这些既有选项保留自身依赖。没有新增异步 DMA、分配或公开接口。
未开启 QK_WORKSPACE_OPT 或未使用 AV_PANEL 时原有分配仍存在，不声称消除它们。

## OBSERVED：布局、申请与 SDK

源码常量 `FIXED_PREFILL_ROWS=64`、`MAX_WIDTH=4864`、`TILE=32`：

| 区域 | 地址半开区间（字节） | 容量 |
| --- | --- | --- |
| low activation | [0, 311296) | 311296 |
| high activation | [311296, 622592) | 311296 |
| weight | [622592, 778240) | 155648 |
| low result | [778240, 786432) | 8192 |
| high result | [786432, 794624) | 8192 |
| config | [794624, 794624 + SDK config size) | SDK 返回值 |

`plan_hmx_vtcm` 保留以上区域并计入 config/grouped activation，检查溢出和
UINT32_MAX；create 将 plan.bytes 交给 `HAP_compute_res_attr_set_vtcm_param`
并在 acquire/context/pointer 失败时退出。本实验不假定芯片总 VTCM 容量，
不增加申请量；AV 入口另外检查 width 上限、tile 对齐、weight 容量、plan 和锁状态。

本地 SDK：`C:/Qualcomm/Hexagon_SDK/6.6.0.0`，Tools 19.0.07；
HexKL：`C:/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon`。
其 `include/hexkl_micro.h` 定义 U8×I8 micro tile 为 64×32 乘 32×32，
activation 对齐 2048、weight 对齐 128、config 对齐 256 字节。
这里不推断 QNN 私有实现，也不把 micro tile 称为唯一硬件 tile。

## DERIVED：容量、生命周期和流量

对 width∈{64,128,…,512}，chunk=width/32×1024=width×32。
tile0 占 `[WEIGHT_AT, WEIGHT_AT+chunk)`，tile1 占
`[WEIGHT_AT+chunk, WEIGHT_AT+2*chunk)`；最大末端为 655360，
距 RESULT_AT 尚余 122880 字节，所有起点满足 SDK 对齐。
每个 activation plane 最大只写 64×512=32768 字节；结果地址不变。
所有乘法在 width≤512 检查后有界，无新增按输入增长的容量计算。

普通 packed 源两 tile 间距为 chunk；增量 KV panel 的源间距固定为
512×32=16384 字节，仅复制每 tile 的有效 prefix。
复制发生在 group packing 成功后、首个 Q head 之前，group 的七个 head
共用 VTCM 两 tile。驻留从本 group copy 到最后一个 head/tile 的原有
readback 和 epilogue 完成；下一 group 才覆盖。没有跨调用缓存有效标记。
失败直接退出，重试重新复制全部有效 prefix，沿用 wrapper 的 stage 提交：
仅成功才 memcpy 输出、递增 av_next。

每 tile/plane 保留 clear → 完整 K loop → acc_read → epilogue，
不重排算术表达式、舍入、饱和或 offset correction。
概率仍拆为两路 U8，V 仍为 `(int8_t)(u8-128)`；单 plane 的绝对累加上界
为 512×255×128=16711680，适合 I32，原有 low+256×high 与零点修正仍使用 I64。
沿用同一 caller/HMX lock 和 SDK 顺序调用模型，没有添加异步提交或推断
API 返回等于所有硬件活动完成。SDK 内部失败时的 drain 精确位置 UNKNOWN；
本实验保持原有失败处理，故障测试不能证明真实硬件故障恢复。

完整八个 64-row AV 调用的逻辑 weight copy：

- baseline：14×64×(64+128+…+512)=2064384 B=1.96875 MiB。
- resident：2×64×2304=294912 B=0.28125 MiB。
- 差值：1769472 B=1.6875 MiB；不是 DDR PMU 流量或已测延迟收益。
- 两臂均为 4032 次 micro mm、448 次 clear、448 次 readback；
  activation=4128768 B，readback=3670016 B。

## 验证命令与边界

隔离命令（PowerShell 工作区）：

```powershell
wsl -d Ubuntu-20.04 -- bash tests/fixed/unit/test_r7_av_residency.sh
```

脚本只编译一个含真实 backend 的测试翻译单元，链接真实 `libhexkl_micro.a`，
运行 V73 模拟器 baseline/resident 两臂；生成物、日志位于
`build/r7-av-residency-20261218/`。编译参数包括 `-mcpu=hexagonv73 -mhvx
-mhvx-length=128B -mhmx -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra
-Werror`，完整参数以脚本为准。投影仅用 PROBE_CROP 减少无关 fixture，
AV 仍为实际 14 heads / 2 groups / 64 channels / 最大 512 keys。

测试使用合成输入，不读取外部模型或设备输出，无需新增 manifest 条目。
独立标量预期保留 floor(P/256) 和最终量化；覆盖 U16 高低 plane、
signed V 极值、全部输出 channel、因果尾部、全部八个宽度，以及普通与增量 KV packed stride。
普通输入使用 dense probability，增量 KV 测试同时使用手动独立 packing 的 AV_PANEL；
weight 区 `[WEIGHT_AT+32768, RESULT_AT)` 的哨兵逐字节检查未被破坏。
mock 仅包装真实 SDK mm/readback 的返回值，注入中途失败；另注入最后 group/head/tile
失败，检查输出哨兵与 av_next 不变，再重试。

首次不带 prefix/LUT 的基线模拟通过 width=64…448 后，为补齐 AV_PANEL 测试并缩短
标量后处理的模拟时间而主动终止（shell 退出 1），日志保留为
`baseline-scalar-interrupted.log`；它不是完整 PASS。最终脚本两臂均启用既有
AV_PREFIX/AV_BLOCK_LUT/AV_ZP0/AV_PANEL，只有 resident 臂启用新宏。
本测试覆盖 pe.offset=0、ve.offset=-128；任意非零 pe.offset、AV HVX epilogue
组合及真实硬件错误返回仍需主代理冻结后补充验收，不将稀疏概率测试视为完整数值域证明。

结果：PASS，命令退出 0；`baseline.log` 与 `resident.log` 均包含
`R7_AV_RESIDENCY PASS`。两臂合计 32 个成功场景、1835008 个输出码逐码一致；
24 次故障注入均通过输出哨兵检查，增量路径 av_next 不变，最终重试成功。
两臂各自的八块普通 AV 调用 weight 计数分别为 2064384 和 294912 字节；
对应增量 KV + AV_PANEL 路径逐宽度计数相同。mm/clear/readback/activation
计数断言与 weight redzone 检查全部通过。这里只报告 V73 模拟器结果。

`wsl -d Ubuntu-20.04 -- bash -n tests/fixed/unit/test_r7_av_residency.sh`
和 `git diff --check -- src/fixed/dsp/fixed_prefill_hmx.c`：PASS，退出 0。

最小依赖 V73 单文件编译：PASS（退出 0），未运行完整构建。实际命令：

```powershell
$sdk='C:/Qualcomm/Hexagon_SDK/6.6.0.0'; $hexkl='C:/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon'; & "$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT -Isrc/fixed/dsp "-I$hexkl/include" "-I$sdk/incs" "-I$sdk/incs/stddef" "-I$sdk/rtos/qurt/computev73/include" "-I$sdk/rtos/qurt/computev73/include/qurt" "-I$sdk/rtos/qurt/computev73/include/posix" -c src/fixed/dsp/fixed_prefill_hmx.c -o build/r7-av-residency-20261218/minimal-resident.o
```

- 完整构建：NOT RUN（用户要求等待主代理冻结）。
- 真机/adb/完整调用 wall benchmark：NOT RUN（用户禁止本任务操作设备）。
- QNN bit-exact、真实硬件故障恢复：UNVERIFIED。
- 模型质量：N/A（不改变数值契约，未运行整模型）。
- 性能晋级：BLOCKED（尚无同条件真机完整调用 A/B）。
