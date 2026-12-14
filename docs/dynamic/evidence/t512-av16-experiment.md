# T512 定点 AV 实验路径

该路径尚未晋级，默认实现不变。空 KV 的 T512 可使用
`-DDECODER_BLOCK_T512_AV16_SCALAR` 选择标量 AV 参照，或使用
`-DDECODER_BLOCK_T512_AV16_HMX` 选择 HMX AV。两者都要求显式启用
`-DDECODER_BLOCK_T512_PREFILL_64` 和批处理 attention，不可与 QK16 的
独立开关同时使用。

QK 和 softmax 后，完整 V panel 按输出通道量化并复用；只有在完整 panel
对当前 query 可见时才消费其量化结果，未闭合尾部仍使用 FP32。P16 量化
使用未归一化的 softmax 权重，并对向量指数近似造成的上溢饱和。HMX 仅由
持锁的调用线程使用；softmax/P16 worker 完成后才执行 HMX AV。输出仍经
原有 O 输入量化，KV 对外保存 FP32。

## 验证与边界

两臂均在同一登记设备上运行。分别改变未来输入，在行 30、31、32、63、
64、127、255 和 510 验证此前 hidden、K、V 逐字节不变，并验证后续输出
确有变化。两臂均验证非有限输入被拒绝、输出与 KV 长度不提交，且合法重试
恢复原 hidden/KV；尚未注入 HMX 资源失败。short、long 两个 smoke 场景的
hidden、KV（包括 long 的初始 KV）与同次 QK16 基线逐字节一致。T512
后的第 513 行 decode hidden、完整 513 行 K/V 也逐字节一致。

真实 HMX 内核测试使用独立标量整数和作为参照，覆盖首、中、末 64 行块、
所有 query head、两个 KV head 和各种未闭合尾部；P16 覆盖 0、1、255、
256、32767、32768、65534、65535，V16 覆盖零通道、不同通道尺度、
正负饱和和 FP32 最大有限值，并检查 NaN/Inf 被拒绝。模拟器的标量测试
覆盖 P16 饱和及舍入边界。

各臂 T512 六次输出逐字节稳定。HMX 相对标量的最坏逐行 relative L2
为 **5.20155e-5**，最大绝对误差 **1.77383e-4**；相对登记的独立 CPU
参考分别为 **1.34178e-4**、**3.97682e-4**，0 行超限。这是 kernel
accuracy 而非模型质量结果。

## 性能和栈

下表为不带 profile 的完整调用 wall：每臂依次执行一次预热和五次采样，
顺序为 QK16、标量 AV16、HMX AV16，**不是交替 A/B**；未锁频，结果仅作
诊断，不可作为稳定性能承诺。

| 路径 | wall p50 | 范围 |
| --- | ---: | ---: |
| QK16 + FP32 AV | 125.112 ms | 124.204–128.926 ms |
| QK16 + 标量 AV16 | 345.392 ms | 343.175–349.324 ms |
| QK16 + HMX AV16 | 245.442 ms | 236.995–246.141 ms |

另一个 profile 执行件的一次预热、五次采样中，HMX 的 QK、softmax、
AV 和 O 输入量化按每样本求和后 p50 为 **172.415 ms**；其中 QK 段
**79.080 ms** 包含 QK16、V 量化排布、worker softmax/P16，AV 段
**91.573 ms** 包含 P16 排布、HMX AV、FP32 尾部和归一化，O 输入量化
**1.724 ms**。投影及其他前后处理（不含 O 输入量化）逐样本合计 p50
为 **84.952 ms**，含尚未分离的 bias/RoPE；这些数字是不同组逐样本
中位数，不能相加当作 wall。完整 attention 岛仍需计入 bias/RoPE 中
相关部分，因此 172.415 ms 只是已计边界，已远超 **12 ms** 工程门槛。
详细诊断见下，不能将 probe 或 profile 耗时等同于无 profile wall。

### 嵌套归因（另一次采集）

同源码分别构建普通 profile 和显式
`--profile -DDECODER_BLOCK_T512_AV16_TIMING` 细分 profile。每臂各一次预热、
五次采样，先普通后细分，非交替，未锁频；两个 T512 输出逐字节一致。
普通 profile 完整 wall p50 **273.214 ms**（271.616–276.151），细分版
**269.750 ms**（265.821–273.828）。两者没有在同一执行件交替，不能
以负差断言埋点没有成本；细分版每行和 panel 的计时调用本身也被计入。
无 profile 候选另一次采样 p50 为上表 **245.442 ms**，不能简单归因
两个独立采集间的差额。

| 细分 profile 计时 | p50 ms | 归属 |
| --- | ---: | --- |
| V 逐通道 peak/量化（含 roundf） | 10.495 | QK 段内，调用线程 |
| V 双平面排布 | 0.328 | QK 段内，调用线程 |
| QK16 完整调用 | 8.543 | QK 段内，调用线程 |
| softmax + P16 worker 派发到回收 | 58.622 | QK 段内，墙钟 |
| softmax worker 时间之和 | 117.824 | 上行内部，线程时间之和 |
| P16 worker 时间之和 | 88.529 | 上行内部，线程时间之和 |
| P16 panel 打包 | 10.823 | AV 段内，调用线程 |
| HMX 搬入、四平面计算及读回 | 2.558 | AV 段内，调用线程 |
| HMX 结果恢复及累加 | 3.246 | AV 段内，调用线程 |
| FP32 因果尾部 | 52.097 | AV 段内，调用线程 |
| 逐元素除法及有限性检查 | 22.962 | AV 段内，调用线程 |

细分 QK 段 p50 为 **78.105 ms**，AV 段为 **91.851 ms**，O 输入量化
为 **1.711 ms**；按每样本合计的 attention p50 为 **171.893 ms**。
子项分别嵌套于 QK 或 AV，worker 时间有并发重叠，**不得再次相加进
attention 总段，也不得把 worker 时间之和当墙钟**。归因显示该采集里
单线程 FP32 尾部和逐元素归一化远大于 HMX 四平面加恢复，不能归咎于
HMX 计算本身。逐行取样开销、调度及频率变化仍影响具体数值。

归档 `build/t512-av16-substage-v2-20261214.tar.gz` 已登记 manifest，可运行
`python3 tools/dynamic/replay_av16_timing.py build/t512-av16-substage-v2-20261214.tar.gz`
复验源码、执行件、设备/输入身份、输出、栈和逐样本统计。

HMX 无 profile 构建入口栈链 **5800/8192 B**、worker 栈链
**3904/4096 B**；profile 分别为 **6272/8192 B**、**3904/4096 B**。
细分 profile 则为 **6368/8192 B**、**3904/4096 B**。
参考 HVX 投影构建暴露了既有 HMX 常量头文件条件包含错误，修正为无条件
包含后构建通过；该修正前后 HMX 候选的 `decoder_block.o` 逐字节一致，
采集包保留修正前的原始构建身份。

## 复验

原始输出、源码快照、执行件、设备/输入身份、内核测试与因果日志登记在
`artifacts/manifest.sha256`。实验归档保存在
`build/t512-av16-first-cut-review-v3-20261214.tar.gz`；独立 CPU 参考来自
已登记的 QK16 profile 归档。仓库根执行：

```bash
python3 tools/dynamic/replay_av16.py build/t512-av16-first-cut-review-v3-20261214.tar.gz \
  /home/maxin/Code/QNN/QCS8550_evidence/t512-qk16-hmx-profile-20261214.tar.gz
```

完整测试套件、资源故障注入、锁频、持续运行、功耗和模型质量尚未验证。
实验开关保持关闭，不得把这些结果解释为性能晋级。

## worker 尾部候选（设备复验）

当前实验源码在全部 HMX panel 累计结束之后，再以已有 attention worker
按 head 分配未闭合 panel 的 FP32 因果尾部和归一化；复用 HVX AV 原语和
有界倒数归一化，结果及有限性检查仍在提交前完成。完整 panel 仍由持锁的
调用线程执行 HMX，worker 与 HMX 计算不并发。Q/P pack 的两次整数归约
合并为一次；softmax/P16 的其他优化尚未完成。

新的细分 profile 把尾部及归一化列改为 worker 累计线程时间，并另列
`av16_final_wall`；前两者与该墙钟重叠，不能相加。实验所用源码和前文
已登记采集的源码不同，前文性能数字不代表此候选。模拟器的尾部、数值、
因果和非有限测试通过，匹配构建通过栈审计。独立 pack 模拟器
测试逐字节检查 Q/P 排布、整数补偿与不可见 panel 清零；尾部模拟器测试
覆盖首末块、两 KV head、worker 划分和非有限/溢出边界。QuRT 模拟器
HMX AV 内核与标量整数参考的 4 个测试也通过；这不替代设备端到端复验。
可使用尚不存在的 `build/` 子目录分别运行
`bash tests/dynamic/unit/test_av16_finalize.sh build/<新目录>`、
`bash tests/dynamic/unit/test_av16_pack.sh build/<新目录>` 和
`bash tests/dynamic/unit/test_av16_hmx_sim.sh build/<新目录>`。

同一登记设备上先后执行候选无 profile、候选细分 profile，各一次预热、
五次采样，未与旧候选交替，也未锁频。无 profile T512 完整调用 wall p50
为 **169.111 ms**（166.452–173.509），前文旧候选独立采集为
**245.442 ms**；这是诊断对比而非严格配对 A/B。细分 profile wall p50
为 **200.209 ms**，含 O 输入量化的 attention 段逐样本合计 p50 为
**95.563 ms**，仍远超 **12 ms**；QK、AV、O 输入量化分别为
**77.807 / 16.133 / 1.623 ms**，它们各自的中位数不能相加当作总段中位数。

细分 p50：V 量化 **10.313 ms**、V pack **0.329 ms**、QK16 **8.360 ms**、
softmax/P16 worker 墙钟 **58.821 ms**、P pack **8.994 ms**、HMX
**2.561 ms**、恢复 **3.253 ms**、尾部与归一化 worker 墙钟 **1.233 ms**。
softmax、P16、尾部、归一化分别有 **118.785 / 88.782 / 2.817 / 1.271 ms**
worker 累计线程时间，均非墙钟，不得与其包含的墙钟相加。高频计时与 profile
编译开销仍未量化；P16 和 softmax 是下一步的主要瓶颈，不能宣称达到门槛。

六次候选 T512 输出逐字节稳定；相对登记独立 CPU 参考，最坏逐行 relative L2
**1.30805e-4**、max abs **4.01497e-4**、0 行超限。与 QK16 基线相比，
short/long 的 hidden 与 KV、T512 后 513 行 KV 和下一步 decode hidden
逐字节一致。未来扰动边界行 30、31、32、63、64、127、255、510 的前缀
hidden/KV 不变；非法输入不提交且合法重试通过。HMX 资源失败仍未注入。
无 profile 栈链入口 **5800/8192 B**、worker **3904/4096 B**；细分 profile
为 **6376/8192 B**、**3904/4096 B**。这些是 kernel 正确性结果，不是模型质量结果。

原始设备/输入身份、输出、执行件、源码与模拟器日志保存在登记归档
`build/t512-av16-workers-v6-20261214.tar.gz`；仓库根执行：

```bash
python3 tools/dynamic/replay_av16_worker.py build/t512-av16-workers-v6-20261214.tar.gz \
  /home/maxin/Code/QNN/QCS8550_evidence/t512-qk16-hmx-profile-20261214.tar.gz \
  build/t512-av16-first-cut-review-v3-20261214.tar.gz
```

### QKV 到 O A16 的边界

对以上已登记 worker profile，逐样本将 `qkv_linear`（完整 Q/K/V 投影，
含输入排布）、`bias_rope`、`qk`、`softmax`、`av`、`o_quant` 相加后
p50 为 **112.108 ms**。其中 `qk` 已包含 V panel 量化/排布和 softmax/P16
worker 墙钟，`av` 已包含完整 panel HMX、FP32 尾部和归一化；不得再次计入
这些子项。若再计入共享的 RMSNorm 和 QKV 输入量化（`qkv_prep`），p50
为 **116.650 ms**。两者都包括 QKV 投影；后者还包含共享前处理，不等同
于纯 attention 岛。profile 不含初始化、提交和全部主机 wall，不可将各
段中位数相加，也不能与另一次采样的无 profile wall 当作同一样本。
无 profile 完整调用 p50 **169.111 ms**，远超 **28 ms**；即使不含 QKV
投影、只计算 QK 起到 O A16 的 profile 子段 **95.563 ms** 也远超
**12 ms**。该结论仅限以上旧 worker 候选及其非交替诊断采集。

### HVX P16 新候选（设备复验）

附加显式开关 `-DDECODER_BLOCK_T512_AV16_P16_HVX` 将完整可见 panel
按每 64 个概率以 HVX 量化，其余 32 个及未闭合尾部仍沿用原路径。候选
采用 qf32 乘法，故不保证逐位等于标量 IEEE 乘法；模拟器对每个 P16
整数、半值及相邻取样的观察误差不超过 1 个码值，也检查了非法输入、
饱和、首末块因果写入边界。该测试不是全浮点域证明。

该候选的普通和细分 profile 构建均通过栈审计，分别为入口
**5800/8192 B**、**6376/8192 B**，worker 均为 **3904/4096 B**。
模拟器日志、测试源码、两种构建的源码身份与执行件已存入并登记
`build/t512-av16-p16-hvx-sim-v2-20261214.tar.gz`；该包不含真机采样，
不能用于声称达到任何设备性能或正确性门槛。

协调独占后，在同一登记设备上依次执行无 profile、细分 profile，各一次
预热和五次采样。无 profile T512 完整调用 p50 **146.486 ms**
（140.658–147.347），细分 profile wall p50 **174.262 ms**。
旧 worker 候选独立采样为 169.111 ms，**未交替、未锁频**，差异只作
诊断，不能视为稳定加速或 profile 开销。

细分 profile 中从 QKV 投影、bias/RoPE、QK/AV 到 O A16 输入逐样本合计
p50 **89.817 ms**；含共享 RMSNorm 和输入量化为 **93.899 ms**。
只从 QK 开始、含 O A16 的不完整 attention 子段 p50 **73.301 ms**；
它本身已超 12 ms，完整路径更不可能在该采样中达标。完整调用 wall
也远超 28 ms。QK、AV、O 输入量化各自 p50 为
**55.189 / 16.403 / 1.624 ms**，分段中位数不可简单相加。

P16 worker 累计线程时间 p50 **8.880 ms**（旧候选 **88.782 ms**），
softmax worker 累计 **117.688 ms**；两者是线程时间，不能与
softmax/P16 worker 墙钟 **36.146 ms** 相加。V 量化 **10.305 ms**、
P pack **9.191 ms**，仍是明显开销；softmax 算法本身未改变。

六次 T512 hidden/KV/后续 decode 输出逐字节稳定，profile hidden 与无
profile 相同；相对登记 CPU 参考最坏逐行 relative L2 **1.30805e-4**、
max abs **4.01497e-4**、0 行超限。short/long hidden 与 KV、T512 后
513 行 KV 和下一步 decode hidden 与 QK16 基线逐字节一致。未来扰动
边界行 30、31、32、63、64、127、255、510 的前缀 hidden/KV 不变，
非法输入不提交且合法重试通过。HMX 资源失败仍未注入；以上不等于模型质量。

设备输出、设备/输入身份、执行件、源码、栈和模拟器日志已登记于
`build/t512-av16-p16-hvx-device-v2-20261214.tar.gz`。复验：

```bash
python3 tools/dynamic/replay_av16_p16_hvx.py build/t512-av16-p16-hvx-device-v2-20261214.tar.gz \
  /home/maxin/Code/QNN/QCS8550_evidence/t512-qk16-hmx-profile-20261214.tar.gz \
  build/t512-av16-first-cut-review-v3-20261214.tar.gz
```

完整预算仍显著未达标，实验开关保持关闭。

### 融合 softmax/P16 候选

新增显式 `DECODER_BLOCK_T512_AV16_FUSED_P16`，要求同时启用 HVX
softmax 与 HVX P16。在已有 QHMath 指数结果上，融合完整因果 panel 的
归约与 P16 排布，未闭合 panel 保留 FP32 尾部。该候选改变归约顺序，
不保证与旧实现逐位一致；不改变 FP32 KV 或默认路径。融合后细分
profile 的 P16 工作计入 softmax worker 时间，不能再把该时间与原
P16 worker 字段相加。V panel 量化和 HMX P pack 本轮尚未优化。

独立 v73 模拟器对 1–512 可见长度、未来 NaN 哨兵、完整 panel 写入、
P16 码值、非法输入、负无穷回退，以及可注入的 QHMath 调用失败和
非有限或负数输出进行
检查，stub 指数版本的 softmax 和相对误差最坏 **5.326e-7**；使用已
校验 SHA 的 SDK QHMath 与 QuRT 模拟器为 **6.20513e-7**，两者均
`failed=0`。这只验证该辅助函数，而非完整 attention 或 hidden 精度。
测试源码、模拟器程序和日志登记在
`build/t512-av16-fused-p16-sim-v2-20261214.tar.gz`，SHA-256 为
`5744bbdf93ba6fd43c2a0445f0da6e1d880013f2af9b7c1e8b148b63d31d3cca`；
该包不构成完整构建身份或设备证据。

此前候选与 QK16 对照的构建身份因并行修改不再一致，不能用于同快照
A/B。在共享源码稳定窗口重新顺序构建四臂：
`build/av16-fused-ab-qk16-v2-20261214`、
`build/av16-fused-ab-qk16-v2-profile-20261214`、
`build/av16-fused-ab-candidate-v2-20261214` 和
`build/av16-fused-ab-candidate-v2-profile-20261214`。逐臂核验身份
文件全部 36 个哈希，并比较共享源码和依赖哈希，均一致；普通和
profile 分别使用各自 host 源码。入口栈依次为 **5672 / 6144 /
5800 / 6376 B**（限额 8192 B），worker 均为 **3904 B**（限额
4096 B）。四臂均未启用 FFN HMX tile fusion 实验开关，不能将结果视为
两项候选组合的性能。同轮设备验证结果见下文。

设备须由统一排期后独占采集：核验 manifest 的输入与设备身份以及每臂
host/skel 和源码哈希；交替执行对照与候选的预热和重复完整调用，
另采 profile 并保持相同输入；检查 hidden、FP32 KV、后续 decode、
未来扰动因果及失败不提交。报告从 Q/K/V 投影及排布到 O A16 的完整
attention 边界，O 输入量化仅计一次，并另报无 profile 完整调用 wall。
不得以旧候选或模拟器数据声称达到 12 ms / 28 ms。

#### 后续统一计时与可比边界

设备窗口由主会话单独授予，本候选在获授权前不使用设备；结束即报告释放。
对照采用同轮同输入的 QK16 + FP32 AV，候选采用 fused AV16；两臂分别
准备普通和 profile 构建并核验源码、编译开关、执行件、设备与输入身份。
普通构建测完整调用 wall；profile 仅作分段归因。交替采样并记录顺序、
预热及环境，每个样本先按相同规则求和，再对这些和取 p50。

融合改变了字段含义：候选的 `qk` 外层 LAP 已覆盖 QK16、V 量化/排布和
worker 的 softmax/P16；`av` 外层 LAP 覆盖 HMX AV 前缀及 FP32 尾部和
归一化。对照的 batched `qk` 外层段也可能包含 worker 的 softmax/FP32
AV。因此不能逐字段将 `qk` 当作纯 QK、`av` 当作完整 AV，亦不能仅比较
单独的 `softmax`、`av` 或融合前后的 P16 字段。细分 HMX 与 worker
计时是外层段的嵌套或并行线程累计，不能再加到外层 LAP，也不能把
`av16_softmax_workers` 当墙钟；融合 P16 后原有
`av16_p16_workers` 不再是独立 P16 工作的有效度量。

公平的初步对照是两臂统一使用非重叠外层段
`qk + softmax + av + o_quant`，O 输入量化恰计一次；另给
`qkv_prep + qkv_linear + bias_rope` 全部留在其余组、或全部计入
attention 的两种共享段归属。已登记旧 QK16 profile 的两种诊断分配
分别为 attention/其余 **51.355/85.703 ms** 和 **72.280/64.788 ms**
（逐样本求和后取六样本 p50，详见 `t512-qk16-hmx.md`）。这些数不是
新候选成绩，也不是对 12 ms / 28 ms 的精确验收：共享准备、完整 QKV
投影与 bias/RoPE 未能按纯 attention 精确拆分，commit 与未计 DSP 分段
的 Host/RPC 等亦不属于两组。独立组中位数不能相加为完整调用 wall。

#### 融合候选同轮设备 A/B（2026-12-14）

主会话授权独占 transport 1 后执行；设备 product、fingerprint、架构和
serial SHA 与契约一致，五个输入本机及设备 SHA 均匹配 manifest，四臂
源码和依赖身份一致且 host/skel 与各自身份及设备推送哈希一致。采样结束
后已释放设备；为避免删除其他任务数据，远端独立目录保留。采样前后
环境均有记录，CPU governor 为 `walt` 且未锁频；例如 cpuss-0 由
34.6°C 到 36.6°C。设备 UTC 时钟读数为 2025-01-05，与本机日期不同，
不以设备日期作为日历时间证据。

无 profile 分别预热一次，此后每臂五次、每次启动独立进程，顺序为
`AB BA AB BA AB`（A=QK16 + FP32 AV，B=fused AV16）。每次进程还执行
后续 decode 和 KV 回读，但 wall **只取** `L=0,T=512` 调用的
`measured` 起止，不包含 `next`。五个样本按执行对次顺序为：

| 路径 | 完整调用 wall 样本（ms） | p50（ms） |
| --- | --- | ---: |
| QK16 + FP32 AV | 134.697552、131.578906、141.198021、127.717448、137.586615 | **134.698** |
| fused AV16 | 171.181198、173.090886、174.446094、183.404948、179.953385 | **174.446** |

profile 在无 profile 采样后依次执行对照、候选，**未交替**；各臂
T512 的 rep0 为预热，rep1–5 每样本先相加再取 p50。以下均为非重叠
外层已计段，单位 ms；并非完整调用 wall：

| 归属方案 | QK16 attention / 其余 | fused attention / 其余 |
| --- | ---: | ---: |
| 共享 QKV 段留在其余组 | **51.866 / 85.439** | **89.712 / 85.300** |
| 共享 QKV 段全部计入 attention | **72.686 / 64.512** | **110.913 / 64.213** |

O 输入量化已各计一次，独立 p50 为 **1.845 / 1.627 ms**；其余组不含
commit 或未计 DSP 分段的 Host/RPC。融合使 QK、softmax 和 AV 的原
字段语义变化，不能用独立字段、嵌套分段或 worker 线程累计替代上表
比较。无 profile 完整调用与 profile 分段不是同一次采样，也不能将两组
p50 相加。按现有完整调用及已计 attention 子段，候选均远超 28 ms 和
12 ms；共享 QKV 段未细分，表格并非精确工程预算边界。

两臂各六次输出逐字节稳定；候选相对 CPU 参考最坏逐行 relative L2
**1.30805e-4**、max abs **3.97682e-4**、超限 **0** 行；相对同轮
对照分别为 **1.16049e-4**、**4.14371e-4**、**0** 行。两臂的
513 行 FP32 K/V 和后续一步 decode hidden 逐字节一致，profile 的 T512
hidden 与各自普通构建一致。候选对未来扰动边界 30、31、32、63、64、
127、255、510 的前缀 hidden/KV 因果检查通过；NaN 输入失败后 output
与 KV 长度不提交，合法重试恢复基线 hidden/KV。未注入 HMX 资源失败；
此次未对标量 AV16、short/long 独立场景重新做同轮设备比较，也不等于
模型质量评估。

原始日志、顺序、设备环境、执行件、源码快照和复验脚本登记于
`build/t512-av16-fused-ab-device-v2-20261214.tar.gz`，SHA-256：
`0b55be15f8f567c57c805018d315274222acc57af251ef8533de3fe708208a84`。
独立复验：

```bash
PYTHONPATH=tools/dynamic python3 tools/dynamic/replay_av16_fused_ab.py \
  build/t512-av16-fused-ab-device-v2-20261214.tar.gz \
  /home/maxin/Code/QNN/QCS8550_evidence/t512-qk16-hmx-profile-20261214.tar.gz
```
