# Gate/up 后处理融合探针

`run_sim.sh` 在 Hexagon v73 QuRT 模拟器上比较三条后处理路径：标量缩放缓冲后再做标量 SwiGLU、
逐 32 输出通道 tile 精确缩放并做相同的标量 SwiGLU、以及 tile 缩放后调用
qhmath HVX SwiGLU。两个 tile 融合臂在每个 tile 生成时检查有限性并累计行 amax，
只在整行完成后进行 A16 量化第二遍；不会再对生成的完整行执行 amax 扫描。标量
基线仍使用仓库 amax 实现作为对照。固定种子的合成 INT32 累加和覆盖一个 64 行块；
不读取外部模型、权重、状态或设备输出。

从仓库根运行：

```bash
bash tests/dynamic/probes/ffn_fusion/run_sim.sh build/ffn-fusion-probe-<new-name>
```

输出目录必须是 `build/` 下尚不存在的新目录。脚本固定校验 qhmath 头文件和两个
SDK 数学库的 SHA-256。探针测试全零行、全零量化 scale、跨 tile amax、NaN 和正负
Inf 拒绝。精确臂要求缩放输出、生成时行 amax、A16 scale 和量化值逐位一致；
qhmath 臂逐项检查近似 SwiGLU 中间值和比较差值均有限，报告相对 L2、最大绝对误差、
量化值/amax 差异，并以 `2e-6 / 2e-5` 数值门判定。`identity.txt` 记录源码、
SDK 数学库、执行件与报告哈希；
`stack-usage.txt` 为编译器逐函数静态帧数据，不包含 qhmath 库内部或完整 worker 调用链。
该纯后处理探针不含 gate/up 投影，计时为 64 行的后处理 qtimer 模拟器时间。

## 真实 HMX gate/up tile 交替探针

`run_hmx_sim.sh` 使用 HexKL HMX 在模拟器上执行真实 gate/up 投影，采用生产布局的
64 行、4864 输出、896 输入和 32 输出 tile；权重预排布与投影 tile 大小遵循
`linear_hmx.c`。输入激活与权重是探针内固定算法生成的本地测试数据，不读取外部文件。

分阶段基线先做完整 gate HMX 投影、再做完整 up HMX 投影，然后物化两组 INT64 sums、
缩放缓冲、SwiGLU、全行 amax 和 A16 第二遍。精确候选按输出 tile 交替执行 gate 与 up
的 HMX 累加器读回，立即做精确缩放、标量 SwiGLU 和生成时行 amax，最后执行 A16 第二遍。
另一个候选也交替读回 gate/up tile，由四个 QuRT worker 各处理 16 行，使用与生产
`swiglu_hvx.h` 相同的 qhmath 指数与标量尾部公式，逐 tile 累计各自行 amax，再做 A16
第二遍。所有臂共用同一激活排布、权重和 scale。CPU 点积核查 30 个投影输出样本；
精确候选要求 SwiGLU 输出、逐行 amax、A16 scale 和量化码逐位相同。qhmath 候选按生产
单测的 `relative L2 <= 2e-6`、`max_abs <= 2e-5` 门限，并报告输出、amax/scale 与 A16
量化码差异，不把近似路径伪装成逐位相同。

模拟器命令：

```bash
bash tests/dynamic/probes/ffn_fusion/run_hmx_sim.sh build/ffn-fusion-hmx-<new-name>
```

模拟器 runner 校验项目固定 HexKL 头文件/静态库 SHA-256。它不包含设备采集。
报告按 1 次预热、3 次轮转采样分别给出三臂 wall p50、HMX/pack 子段和 FFN 子段；
子段不应相加替代完整 wall，也不能将模拟器结果外推到完整 decoder block。

2026-12-14 的 v73 QuRT 模拟器结果（build
`ffn-hmx-fourworker-qhmath-sim-20261214`）为：分阶段 **53.178 ms**、tile 精确标量
**64.845 ms**、tile qhmath 四 worker **24.972 ms**。精确臂与分阶段输出、amax、A16 scale
和量化码逐位一致；qhmath 臂相对分阶段输出 relative L2 为 `3.38556298e-8`、最大绝对误差
`3.7252903e-9`，有 52,764 个 FP32 位级差异、70 个 A16 码差异，并在 64 行中的 12 行出现
amax/scale 位级差异；无非有限值。30 个 HMX 点积样本准确，零输入整行边界通过。这些是
模拟器合成数据测量，不能与 12 ms / 28 ms 完整调用预算比较。

设备 runner（须先协调 transport 独占时段）：

```bash
bash tests/dynamic/probes/ffn_fusion/run_hmx_device.sh build/ffn-fusion-hmx-device-<new-name> 1
```

第二个参数必须显式给出 adb transport ID；执行前按
`contracts/dynamic/acceptance.json` 绑定 SoC、product、fingerprint、架构和 serial SHA。
runner、skel 和执行件在推送后做 SHA-256 对照；仅当 probe 数值与计时门通过时，才在
输出目录生成 `ffn-hmx-device-bundle.tar.gz` 及其 SHA-256 文件。设备程序只用本探针生成的
权重和激活，无模型输入；identity 记录编译器/objdump、HexKL、runner、skel、执行件、
源码及 acceptance contract 哈希。bundle 中身份、报告和计时因此只属于合成数据探针证据。
设备身份逻辑的无设备测试：

```bash
PYTHONPATH=tests/dynamic/probes/ffn_fusion python3 -m unittest test_device_identity
```

此探针确实执行 HMX，但不是完整模型调用：数据为合成测试输入，未覆盖 RMSNorm、
attention、RPC、KV 或真实模型权重/输入身份，也没有真机时钟与功耗。真机复核需用户
协调设备后单独进行，完整调用仍须核验逐行 amax/A16、KV 与输出。
**28 ms 是七投影及缩放尾部 (16 ms) 与前后处理、SwiGLU 及 down 输入量化 (12 ms)
两组的合计设计预算**，不代表整体调用 wall 预算。历史完整调用 wall 和本探针后处理
模拟器时间与这两组预算边界不同，不能直接比较或相减。上文“该纯后处理探针不含
gate/up 投影”仅指 `run_sim.sh`；`run_hmx_sim.sh` 和设备 runner 确实执行合成权重/
激活下的 gate/up HMX 投影，但都不是完整 decoder block，不能用来声称达成任一预算组。

**设备计时比较的限制：** HMX gate/up 仍由一个调用线程串行执行；qhmath 融合臂才有四个
QuRT worker，按 16 行一组完成 tile SwiGLU 与行 amax，A16 量化仍精确。它使用生产投影
形状、四 worker/qhmath 算术和逐行 amax 语义，但不是生产 `worker_pool` 派发，也未与完整
dynamic block、attention 或 RPC 集成。差值只说明局部原型，不能作为 16/12 ms 分段预算或
28 ms 合计预算验收，亦不能证明 hidden、KV、decode 交接和失败原子性。完整预算必须在同一
设备输入/身份下用完整调用 profile 边界验证，并以无 profile 完整调用确认最终 wall。

`identity.txt` 按行记录输入/工具/执行件身份；`outputs.sha256` 逐项记录设备身份、
serial 哈希文件、原始 report、runner/pull 日志、反汇编、栈用量和 identity 文件的摘要。
归档包自身另有独立 SHA-256，避免把数据内容和包封装身份混为一项。

2026-12-14 的最终 QCS8550 探针样本登记为
`source/ffn-hmx-device-probe-20261214-final-confirmed.tar.gz`，SHA-256 为
`4a57f4356705a58910e98a32da3b2e10122a526d0af4ecb319e844284ce7cd71`。该记录仅是单线程、
合成输入的 HMX 局部调度探针，不是完整调用或生产四 worker + qhmath 收益证据。

2026-12-14 14:20 transport 1 的四 worker + qhmath 局部探针结果位于
`build/ffn-hmx-fourworker-qhmath-device-20261214-final/`。设备身份按 acceptance contract
校验为 QCS8550/kalama、aarch64，fingerprint
`qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，serial SHA-256
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。对 64 行、
4864 输出、K=896 的合成探针，1 次预热、3 次正式样本的 wall p50 为：分阶段 **42.316 ms**、
tile 精确标量 **37.704 ms**、tile qhmath 四 worker **14.831 ms**。对应 FFN 子段 p50
分别为 **40.267 ms**、**35.527 ms**、**12.658 ms**；HMX 投影仍由单线程执行。

设备精确臂的输出、行 amax、A16 scale 和量化码逐位一致；qhmath 臂相对误差为
relative L2 `3.38556298e-8`、最大绝对误差 `3.7252903e-9`，有 70 个 A16 码差异、
12 行 amax/scale 差异，无非有限值。上述是单设备、合成输入、局部探针的时序和数值结果：
探针未接入生产 block，不证明 12/28 ms 分段预算达成，也不覆盖 hidden、KV、decode、
RPC 或失败原子性。

本次设备 bundle 的 SHA-256 为
`81fa19db05e874bde2b42b838a67596924589c0cf08aa854d1ed20c942a70d37`，归档路径为
`artifacts/source/ffn-hmx-fourworker-qhmath-device-20261214-final.tar.gz`，已登记于
`artifacts/manifest.sha256`。bundle 包含设备身份、执行件/源码身份、原始报告、栈用量、
反汇编和逐文件 `outputs.sha256`；复验确认 acceptance 设备身份匹配，包内 9 项输出 SHA-256
均与对应文件及 bundle 成员一致，且三臂 3 次样本的 wall/projection/FFN p50 与报告相符。
该登记仅保证此局部诊断归档的完整性，不提升为完整 decoder block 的正式验收证据。
runner 已清理设备临时目录并退出，transport 1 已释放。

## 生产 block 的显式融合候选（本地/模拟器）

`DECODER_BLOCK_FFN_HMX_TILE_FUSION` 是默认关闭的显式构建开关，只影响
`t512 && count == 64` 的 dynamic HMX prefill block。启用后 HMX 只 pack 一次激活，
按输出 tile 交替读回 gate/up。它按 `SWIGLU_MODE(b)` 执行生产 EXP 或 RECIP SwiGLU；
投影窄累加按每个输出 channel 的 `sum(abs(weight))*32768 <= INT32_MAX` 证明，
gate 与 up 的整个 32-channel tile 均安全时复用 exact HVX scaling，否则该 tile 回退
INT64 标量缩放。worker 对 tile 结果累计完整行 amax；所有 tile 完成后再由四个持久
worker 按整行执行既有 A16 量化第二遍，生成 down 输入。其他调用形状仍运行原实现。
融合构建必须显式启用 T512 projection 优化和 SwiGLU 模式；缺少这些约束会编译失败，
避免静默忽略 RECIP 或 narrow 选项。

在同一 QK16 + FP32 AV + exact A16 配置下构建控制组与融合候选（每组分别生成 profile
和无 profile 执行件）：

```bash
BASE=(-DDECODER_BLOCK_PREFILL_BLOCK=32 -DDECODER_BLOCK_T512_PREFILL_64 \
  -DDECODER_BLOCK_T512_ATTN_BATCH=3 -DDECODER_BLOCK_T512_PROJ_OPT=2 \
  -DDECODER_BLOCK_T512_PREP -DDECODER_BLOCK_QNT_EXACT -DDECODER_BLOCK_TAIL_EXACT \
  -DDECODER_BLOCK_RES_EXACT -DDECODER_BLOCK_T512_SOFTMAX_HVX \
  -DDECODER_BLOCK_T512_SWIGLU_HVX -DDECODER_BLOCK_T512_SWIGLU_RECIP \
  -DDECODER_BLOCK_T512_QK16_HMX)
bash scripts/build.sh build/ffn-fastest-control-no-profile-<new-name> "${BASE[@]}"
bash scripts/build.sh build/ffn-fastest-fusion-no-profile-<new-name> \
  "${BASE[@]}" -DDECODER_BLOCK_FFN_HMX_TILE_FUSION
bash scripts/build.sh build/ffn-fastest-control-profile-<new-name> --profile "${BASE[@]}"
bash scripts/build.sh build/ffn-fastest-fusion-profile-<new-name> --profile \
  "${BASE[@]}" -DDECODER_BLOCK_FFN_HMX_TILE_FUSION
```

修正后的四个本地构建位于：
`build/ffn-fastest-control-no-profile-20261214-1530/`、
`build/ffn-fastest-fusion-no-profile-20261214-1530/`、
`build/ffn-fastest-control-profile-20261214-1530/` 和
`build/ffn-fastest-fusion-profile-20261214-1530/`。各自的 `build-identity.txt` 记录了
flags、源码和执行件哈希。控制/融合配对的历史 flags 完全相同，唯一差异是融合宏；
四个构建的共享源码与 build-script 哈希逐项一致。无 profile 调用链最高
5672/8192 B，profile 最高 6144/8192 B；worker 调用链分别为 3336 或 3904/4096 B，
均通过仓库栈审计。该组仅完成本地构建，未使用设备。

运行本地 v73 QuRT 模拟器的生产 HMX tile API + 生产 FFN worker helper 对照回归：

```bash
bash tests/dynamic/unit/test_ffn_tile_fusion_sim.sh build/ffn-tile-fusion-sim-<new-name>
```

测试用确定性合成权重/激活走同一 HMX gate/up，控制和候选都使用四个 QuRT worker 与生产
qhmath SwiGLU、exact A16 量化。EXP 和 RECIP 两种模式下，候选与控制的 SwiGLU 输出、
逐行 amax、A16 scale 和量化码逐位一致；测试包含一个窄累加不安全 channel，核实其 tile
走 INT64 fallback，同时安全 tile 使用 exact HVX scaling；非有限缩放被拒绝，HMX tile 中止后
重新 begin 的资源状态复位也经过验证。这里验证的
是融合子路径的算术和 worker 分工，不是完整 block hidden/KV/decode 语义，也不产生可与
12/28 ms 分段预算比较的端到端时序。

本轮候选构建栈审计：无 profile 调用链 **5592/8192 B**、profile **5632/8192 B**；
两个构建的 worker 链均为 **3776/4096 B**。控制组相应为 5184/8192 B、5216/8192 B，
worker 链也为 3776/4096 B。模拟器单测的输出记录在
`build/ffn-tile-fusion-sim-test-20261214-final-verified/`。

### Profile 口径与公平 A/B

融合会交错执行 gate/up tile 投影、tile 缩放和 SwiGLU；因此原本分开的
`gate_up`（两路完整投影）和 `swiglu`（投影结束后的整段激活）已不再是可直接对照的语义分段。
候选 profile 从 FFN prep 结束处开始计一个融合 wall 窗口：将每次四 worker pool 调用的
**主线程 wall 时间**累计到 `swiglu`，其余融合窗口记到 `gate_up`。两段互斥，合计还原融合窗口；
这里不累加各 worker 线程耗时。`proj_pack/move/hmx/readback/tail/clear` 和 tile 缩放计时是
融合窗口内的嵌套诊断值，不能再次加进上述分段总和；A16 第二遍单独记在 `down_quant`。
这避免把并行 worker 的线程时间或投影子计时重复计入完整调用。

旧 QK16 profile 的两种非重叠分配仅用于诊断旧执行件的边界：分配
`qk+softmax+av+o_quant` 得 **51.355 ms**、其余 **85.703 ms**；若将共享的
`qkv_prep+qkv_linear+bias_rope` 全部分入 attention，则分别为 **72.280 ms** 和
**64.788 ms**。两组分段总和约为同一旧调用时长，但边界归属不同，且都不是 12/28 ms
预算的精确达标判定，不可作为融合候选收益。

公平比较时，控制与候选应使用相同输入/状态、QK16 + FP32 AV、worker 数、运行场景及除
`DECODER_BLOCK_FFN_HMX_TILE_FUSION` 外相同的构建选项。profile 执行件仅用于定位分段：
对每个样本先求互斥分段之和，再跨样本取 p50；不能先分别取各列 p50 后再相加。完整调用
wall time 则用对应的**无 profile**控制/候选执行件单独采样，并按样本取 p50。样本需成对、
同条件比较；profile 与无 profile 数据不可混在一个统计量里。下方设备 A/B 报告遵循此口径；
不把局部模拟器结果或 profile 子段当作完整调用 wall。

### QCS8550 完整调用 A/B（2026-12-14，本地归档）

完整设备 formal 使用 manifest 登记的权重、常量和 hidden 输入；控制/候选执行件源码哈希
在采样前后均与 build identity 相符。formal 分别运行 short、long、T512 prefill；prefill
调用后继续一步 decode，回读 FP32 K/V，并检查 decode 后已有 512 行 KV 前缀未变。两臂六次
重复的 short/long/prefill hidden、K/V 及后续 decode hidden 输出均逐字节一致；候选相对 CPU
参考的 prefill hidden 最坏逐行 relative L2 为 **1.1958e-4**、max_abs 为 **4.80175e-4**，
零行超限，KV 逐字节一致。测试输入上的完整结果吻合参考，但没有对未来行做扰动的独立因果
故障注入。

另按控制/候选交替执行 1 次 warmup + 5 组无 profile T512 prefill→decode。T512 prefill
wall p50 分别为 **237.645 ms** 和 **432.864 ms**，候选 **慢 195.219 ms（82.1%）**；
后续 decode p50 分别为 **3.121 ms** 和 **3.011 ms**。按每组样本先加 prefill 与 decode，
再取 p50，整组分别为 **240.610 ms** 和 **435.875 ms**。这不是性能收益：融合候选明显变慢，
不应据此晋级。

profile 控制组与候选组顺序单独采集，各剔除 rep0 warmup 后有五个 T512 样本。按每样本先
汇总互斥顶层 qtimer 段、再取 p50，控制组为 **220.345 ms**，候选为 **406.580 ms**；对应
profile host wall p50 为 **258.646 ms** 和 **447.217 ms**。差值是未由这些 DSP 段归属的
Host/RPC 等 wall，不应伪装成某一 kernel 段。候选 `gate_up / swiglu / down_quant` p50
分别为 **181.434 / 42.105 / 40.460 ms**；控制组分别为 **25.404 / 50.630 / 0 ms**。
projection 子计时不加入上述分段和。profile 采样与无 profile 交替采样是不同执行件，不混合
计时统计。

仓库正式 `summarize.py` 的输入、设备、输出及数值/KV 检查均通过；其总 acceptance 因实验
构建不是默认 build 而标记 FAIL，不能当作 production promotion。该证据不表明 12/28 ms
预算达标。正式 runner 未提供在融合 tile 处理中注入 DSP 数值错误并重试的臂；失败不提交与
失败后重试因此**未做端到端故障注入验收**。本次设备 bundle、profile、交替样本和复算结果
登记在 `artifacts/manifest.sha256` 的
`source/ffn-tile-fusion-qk16-full-device-20261214.tar.gz`。

非有限 tile 在 FFN 准备/融合阶段返回错误；完整 block 的 caller-visible output 和 KV
仍由既有成功后 commit 路径保护。`tests/dynamic/integration/test_call_guard.sh` 的输出
staging 回归通过。本轮没有在设备上驱动完整 decoder block 的融合失败注入，因此不能
把局部拒绝测试描述成完整 DSP failure-atomicity 验收。
