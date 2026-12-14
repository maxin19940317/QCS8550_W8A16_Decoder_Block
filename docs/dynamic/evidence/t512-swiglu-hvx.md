# Dynamic T512 的 HVX SwiGLU 候选

2026-12-11，在已登记 QCS8550、同一输入和 TURBO 投档上，将 T512 SwiGLU 中的标量
`expf` 替换为 Qualcomm qhmath 的 `qhmath_hvx_exp_af`。投影、attention、softmax、逐 token
amax、A16 量化、down 和残差顺序保持不变。该实现不是逐位候选，必须用显式开关
`-DDECODER_BLOCK_T512_SWIGLU_HVX` 构建；默认实现仍使用标量 `expf`。

两臂 profile 执行件在当前 64 行投影、四行 QK、四 worker 前处理候选上轮换运行。每臂一次
预热、六次采样。qtimer 为 19.2 MHz，结果如下。

| SwiGLU 指数路径 | 调用 wall p50 | wall min–max | SwiGLU p50 | QK p50 |
| --- | ---: | ---: | ---: | ---: |
| 标量 `expf` | 222.899 ms | 220.703–227.161 ms | 77.609 ms | 66.582 ms |
| qhmath HVX exp | 194.814 ms | 191.942–199.776 ms | 49.576 ms | 66.606 ms |

HVX 臂的完整调用下降 **28.085 ms / 12.60%**，SwiGLU 归因段下降 **28.032 ms / 36.12%**。
两臂每次仍处理 2,490,368 个 SwiGLU 指数输入。候选用每个 worker 独立的 2432 个 FP32
scratch 分两段处理一行，未增加调用栈；profile 入口链为 5832/8192 B，worker 链为
3776/4096 B。

以标量臂为参考，512 行 hidden 的最坏逐行 relative L2 为 **4.93482e-6**，最坏 max_abs
为 **2.09808e-5**，超过 `2e-4 / 1e-3` 门值的行为 0。当前调用 K/V、后续 decode hidden
和 513 行末态 K/V 均逐字节一致。独立模拟器测试覆盖 32、64、1216 和 4864 元素；SwiGLU
中间结果最坏 relative L2 为 1.42436e-8，最坏 max_abs 为 9.53675e-7。

无 profile 显式候选执行 short、long、prefill 各六次。short、long 的 hidden 与 K/V 和
四行精确版本逐字节一致；prefill K/V、后续 decode 也逐字节一致。六次 prefill hidden
各自稳定，且每次均得到上述误差。排除 rep0 后，T512 wall p50 为 **181.456 ms**，范围
178.270–182.413 ms；后续 decode p50 为 3.046 ms。若沿用旧报告把六个保存样本全部纳入
统计，T512 p50 为 181.702 ms，范围 178.270–187.655 ms。相对已登记四行版本同口径的
205.003 ms，下降 **23.301 ms / 11.37%**。仍未达到阶段 3 的 150 ms 或阶段 4 的 100 ms。

原始输出、执行件、构建身份、源码快照和复验脚本登记为
`source/t512-swiglu-hvx-ab-20261211.tar.gz`。复验同时检查 qhmath 头和两个静态库的固定
SHA-256、设备与输入身份、两臂轮换、数值门、KV、重复稳定性和上述统计。

## Softmax 实验开关

`-DDECODER_BLOCK_T512_SOFTMAX_HVX` 可与显式的
`-DDECODER_BLOCK_T512_ATTN_BATCH=3` 等批处理模式组合，仅对空 KV T512 的批处理
attention 使用 qhmath 近似指数；不足 32 个元素的尾部仍调用标量 `expf`，求和顺序不变。
短历史的逐行路径以及其他场景仍走原实现。每个 attention worker 增加 512 个 FP32
scratch 元素。该开关不改变默认路线，也不代表数值或性能已经通过真机验收；需单独
验证 hidden、KV、后续 decode 和完整调用 wall。

同设备、同登记输入下，两套无 profile 执行件顺序运行完整三场景，各做一次预热和
五次采样；仅 softmax 开关不同。T512 的完整调用 wall p50 从 **181.610 ms**
降到 **175.191 ms**，减少 **6.419 ms（3.53%）**；候选五次范围为
173.655–176.187 ms。这是未锁频、未交替采样的 ADVISORY 试验，不是正式晋级结论，
也不能直接与不同输入或投档的 QNN 时间相减。

六次 T512 hidden 相对标量 softmax 基线最坏逐行 relative L2 为 5.57717e-5、
max_abs 为 1.62601e-4，0 行超过 `2e-4 / 1e-3` 门值；相对独立 CPU 参考最坏
分别为 6.23836e-5 和 2.03610e-4，0 行超限。KV 与 CPU 参考逐字节一致，
后续 decode hidden 与标量基线逐字节一致；short、long 的 hidden 和 KV 六次均与
标量基线逐字节一致。入口和 worker 栈分别为 5304/8192 B、3904/4096 B。

两套原始结果、设备身份、执行件、构建身份和采集时的关键源码归档在
`build/t512-softmax-hvx-20261211.tar.gz`，SHA-256 登记于
`artifacts/manifest.sha256`。该记录未覆盖模型质量、持续运行、锁频或同轮交替 A/B。

## SwiGLU 向量倒数

2026-12-14，在同一台 QCS8550 和已登记输入上，开启四行 QK、向量 softmax 和
TURBO 投档，用一个 profile 执行件轮换三臂，每臂一次预热、六次计时采样。SwiGLU
归因段含 worker 派发和 down 输入量化。子段是四个 worker 各自 qtimer 累加之和再除以四，
用于归因，不能与 wall 相加。指数列含指数输入准备，乘除列覆盖指数后的算术。

| SwiGLU 路径 | T512 完整调用 p50 | SwiGLU 归因 p50 | 指数 ms | 乘除 ms | down 输入量化 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 标量指数和除法 | 218.408 ms | 76.392 ms | 合并计时 | 合并计时 | 1.994 |
| HVX 指数和标量除法 | 192.798 ms | 49.802 ms | 3.657 | 26.791 | 1.966 |
| HVX 指数和向量倒数 | 166.721 ms | 25.538 ms | 3.369 | 1.424 | 2.003 |

倒数臂比只替换指数的同轮基线少 **26.077 ms**。空 KV T512 的候选用
`qhmath_hvx_inv_af`，做一次 Newton 修正后以 HVX 乘法完成 SwiGLU。分块复用原有的
每 worker scratch。输入幅度超出快路径边界、未按 HVX 对齐或 scratch 太小的块走
原 HVX 指数和标量除法路径。逐 token amax 和 A16 量化规则保持原样。

无 profile 候选执行三个场景各一次预热、五次采样。**T512 wall p50 为 137.003 ms**，
范围 135.939–139.279 ms，实验候选达到 150 ms。未锁频，结果为 ADVISORY。T512 hidden
相对独立 CPU 参考最坏逐行 relative L2 为 **6.23939e-5**，最坏 max_abs 为
**2.04086e-4**，超限 0 行。相对只替换指数的基线最坏分别为 **7.39811e-6** 和
**2.52724e-5**。KV 与 CPU 参考逐字节一致，后续 decode、short 和 long 与已登记
向量 softmax 基线逐字节一致，后续 decode 提交到长度 513。模拟器覆盖最小向量块、
完整 FFN 行和极值回退，入口链和 worker 栈分别为 5304/8192 B 和 3904/4096 B。

在现有 `-DDECODER_BLOCK_T512_SWIGLU_HVX` 构建上显式加
`-DDECODER_BLOCK_T512_SWIGLU_RECIP` 启用。归档
`source/t512-swiglu-recip-profile-20261214.tar.gz` 和
`source/t512-swiglu-recip-device-20261214.tar.gz` 保存原始输出、源码及执行件身份和
`replay.py`。在仓库根运行复算脚本并传入对应归档路径。无 profile 的复算还需要传入
上节的 `build/t512-softmax-hvx-20261211.tar.gz`。
