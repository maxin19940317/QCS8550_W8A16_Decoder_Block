# T512 PROJECT producer 拆解、chunk 扫描与 COPY4 实测

## 结论与范围

**RETAIN：显式启用 `DECODER_BLOCK_FIXED_T512_PROJ_COPY4`，保持 chunk=256、FFN_GROUP=4。**
两组无插桩 ABBA、每侧 20 个有效样本：完整 T512 调用 p50
`94.380026 → 91.857839 ms`，减少 `2.522188 ms`（`2.672%`）。
接续 position=512 decode p50 `7.117448 → 7.093151 ms`，p95
`7.740885 → 7.641146 ms`。这些是同条件工程实测，不是锁频性能保证或官方 QNN 验收。

不改变生产默认开关。候选构建为 `build/project-producer-20261218/copy4`，
在已归档主线 4 候选全部开关上增加：

```text
-DDECODER_BLOCK_FIXED_T512_PROJ_COPY4
-DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=256
```

128 列仅保留实验入口，不推荐推广；512 列拒绝。没有采用 `l2fetch`、
FFN_GROUP=8、异步 DMA、VTCM 双缓冲或 merge 算术重写。

## 身份与测量边界

- route：`qnn_aligned_fixed_a16_v1`；基础 commit：
  `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`，工作区已有未提交修改。
  本轮保留原有修改；归档同时包含修改前涉及文件、最终源码及本轮独立 diff。
- 设备：QCS8550/kalama，`--transport 1`；固件
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。
  序列 SHA-256：`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
- SDK 6.6.0.0，Hexagon Tools 19.0.07，v73，HVX 128 B，`-O2`、
  `-fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize`。
  复用现有 `HAP_DCVS_VCORNER_TURBO` 请求，不修改全局频率或权限；实际频率未锁定。
- 每轮复用既有 runner：formal 共 6 次，每次先 reset，再 T512 和 T1；
  预先规定 rep0 作为预热排除，统计 rep1..5。rep0 输出仍参与正确性检查。
- 完整调用使用 `steps.tsv` 的 `(end_ns-start_ns)/1e6`，包含客户端 stage 初始化、
  RPC/DSP 执行、返回校验和 hidden 输出提交；不包含 reset、会话初始化、
  额外 KV readback、文件写入或设备 push/pull。
- profile 使用 `HAP_perf_get_qtimer_count()`，19.2 MHz，`ms=ticks/19200`；
  五段是 producer 的嵌套 wall，不是 HMX/HVX busy。独立 p50 不求和。
- 输入来自 `build/task-8f-next2-device-clean`，四个输入 SHA-256 均匹配 manifest。
  参考输出从已登记主线 4 归档精确读取，并与
  `build/rms-reference-refresh-20261218/final.*.u16` 六份独立 CPU 参考逐字节核对。

候选 host SHA-256：`27feba9d3b75ba2cc0d51b526a27dbae9d25e8ff84645205967687b2acc76ae8`；
skel：`fc055c502d425e7af7f42f1ede8c16df7b0fcff41675127662c74f30cf4e2317`。
完整 flags、源码/SDK/库哈希、设备环境和原始命令位于各轮 build identity 与归档。

## 变更与数值契约

1. `fixed_prefill_hmx.c`：仅 streaming producer 的权重复制新增 COPY4 variant。
   缓存源/目的地址，每次先载入四个 HVX 向量再写入 VTCM；反汇编确认循环内
   不再每向量重载 `h->vtcm`，没有向量 spill、额外预取或软件浮点调用。
2. `fixed_prefill_kernels.h`：发布容量从 32 增至 64；显式允许 128/256/512 列，
   默认 256。真实 HMX 和 fake stream 共用配置。4864 列分别产生 38/19/10 块，
   512 列方案最后一块为 256 列。DSP 上发布元数据增加 256 B，`h->sum` 不缩容。
3. 独立 `DECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE` 构建新增五个嵌套字段。
   构建要求同时启用 profile 和 pipeline；无此开关不增加计时读取。
   诊断 host/skel 必须成对使用，普通构建 response 布局不变。
4. 测试覆盖三种 chunk、64/256 行、128/896/4864 输出列、容量溢出、指针重写、
   不完整覆盖、producer 首/中/尾失败、consumer 失败及重试。

数值路径未变：U16 激活分成两路 U8，I8 权重，两路 I32 累加，
沿用 `high + floor(low/256)`、原 correction、重定标、舍入、饱和与独立 Oracle。
权重地址沿用 2048 B 对齐，VTCM 地址满足 128 B 对齐；固定 K 为 896/4864，
每输出 tile 拷贝量分别为 28672/155648 B，均为 512 B 的倍数，无展开尾部越界。
源权重与 VTCM 是不同分配，四次 load 提前不会改变别名语义。
未改 HMX clear/K-loop/readback 顺序、buffer 所有权、失败返回、输出提交和 KV 推进规则。
仍使用约 4.75 MiB 最大 INT32 sum 工作区；VTCM 请求及逻辑权重复制量不变。

## 无插桩性能

每列为直接从完整调用样本统计的 ms；p95 使用 nearest-rank，小样本仅供工程判断。

| 实验与顺序 | 对照 p50 | 候选 p50 | 结论 |
| --- | ---: | ---: | --- |
| chunk 扫描 256/128/512/512/128/256，每侧 n=10 | 256：94.697760 | 128：94.205365；512：98.057865 | 128 小幅收益且分布重叠；512 REJECT |
| COPY4，ABBA 两组，每侧 n=20，chunk=256 | 94.380026 | 91.857839 | RETAIN，减少 2.522188 ms |
| COPY4 上再比较 256/128，ABBA，每侧 n=10 | 92.636276 | 91.418021 | 追加探索，不直接推广 |
| 原始 256 对比 COPY4+128，ABBA，每侧 n=10 | 95.087995 | 92.862265 | prefill 改善，但 next 门禁存疑，不推广组合 |

最终保留的 COPY4+256 分布：

| 场景 | 构建 | n | min | p50 | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T512 | 对照 | 20 | 93.016406 | 94.380026 | 95.844635 | 96.379011 |
| T512 | COPY4 | 20 | 88.170365 | 91.857839 | 93.166771 | 93.868229 |
| 接续 T1 | 对照 | 20 | 6.568281 | 7.117448 | 7.740885 | 11.105521 |
| 接续 T1 | COPY4 | 20 | 6.328542 | 7.093151 | 7.641146 | 7.874428 |

保留所有样本，包括对照接续调用的 11.105521 ms 慢样本。
128 组合最后一组接续 T1 p50 `6.939610 → 7.372422 ms`，
p95 `7.494740 → 7.494323 ms`；没有证明这是 chunk 导致的稳定回归，
但现有证据不足以确认接续无回退，保守保留 256。
各轮使用自身交错对照，不与历史 `93.740 ms` 或其他轮次绝对值直接计算收益。

## 五段诊断

单独诊断构建，每侧 n=5；不能将表内差值之和当完整调用收益。

| 字段 | 普通拷贝 + 256 | COPY4 + 256 | COPY4 + 128 |
| --- | ---: | ---: | ---: |
| PROJECT | 27.139375 | 25.948177 | 26.177969 |
| QKV_BIAS_WORK（producer wall） | 26.392917 | 25.206458 | 25.563958 |
| ROPE_WORK（join 尾等待） | 0.678854 | 0.688021 | 0.551875 |
| act_pack | 4.079531 | 4.088698 | 4.032917 |
| weight_copy | 13.343802 | 11.684115 | 11.793281 |
| hmx_mm（含 clear，完整 K-loop） | 4.938750 | 5.397604 | 5.653438 |
| readback API（可能含完成等待） | 1.695781 | 1.671406 | 1.678958 |
| merge_row_blocks | 1.787604 | 1.776823 | 1.843281 |

act_pack 只累计实际打包，复用命中不计打包；weight_copy 在每个输出 tile 的完整
复制循环外计时；HMX 在每 plane 的 K-loop 外计时；merge 在完整行循环外计时。
未在每 K micro-MM 或每 row 插桩。诊断 profile 调用 wall p50 分别为
94.400833/92.534271/94.953645 ms，不能拿来替代正式无插桩 ABBA。
按同一 rep 先计算：普通拷贝 `weight_copy/producer` 的中位数为 50.545%；
producer 减五段的剩余时间中位数为 0.556146 ms，包含启动、发布、控制及插桩边界开销。
COPY4 的 copy 降低伴随 HMX API wall 增加，局部变化并非完全转化为 PROJECT 收益。
完整调用 2.522188 ms 改善也不能全部归因为单段 copy 差值。

## 验证与限制

| 检查 | 状态 | 实际命令或证据 |
| --- | --- | --- |
| v73 目标构建、反汇编与栈 | PASS | `experiment.py build copy4 256 copy4`；其他 chunk/诊断构建同样归档 |
| 构建契约 | PASS | `cd tests && python3 -m unittest common.test_build_contract`，43/43 |
| Host 三种 chunk 并发与故障矩阵 | PASS | `experiment.py host-tests` |
| QuRT V73 三种 chunk | PASS | `bash tests/fixed/unit/test_fixed_prefill_pipeline.sh 128`；256、512 同入口 |
| prefill、失败语义及 mutation 回归 | PASS | `bash tests/fixed/unit/test_fixed_prefill.sh` |
| 真机 T512 + 接续 T1 | PASS | 25 轮、150 对调用、900/900 份 hidden/K/V 输出 EXACT，长度 512/513 |
| 输入及参考身份 | PASS | 四输入匹配 manifest；六参考匹配已登记旧归档及独立 CPU 参考 |
| TSan | NOT RUN | 本机缺 `libtsan_preinit.o`，未以其他测试冒充 TSan |
| QNN bit-exact、模型质量、整模型吞吐 | N/A | 本轮没有对应 QNN dump 或模型级评估 |
| PMU/cache 因果、逐 chunk 消费积压 | NOT RUN | 未采集；不把历史 GROUP=8 回归归因为已证实 L2 驱逐 |
| 异步 VTCM 权重流水 | NOT RUN | 本轮仅同步 HVX copy 展开，没有新增异步接口和 buffer 生命周期 |
| short/long 独立 decode 场景 | NOT RUN | 本轮验证 T512 和 position=512 接续，不能外推其他 KV 长度 |

最终无插桩主线程静态栈 `5936/8192 B`、worker `3304/4096 B`；
五段诊断构建 `6296/8192 B`、worker `3304/4096 B`。
MEMORY_TRACE 组合未重新构建，不沿用旧审计冒充本轮结果。

初次诊断构建因枚举与旧字段重名而 FAIL，改为 fixed 专用命名后重新构建 PASS；
失败日志保留在 `diag256.log`。初次 64 行 fake-HMX 故障矩阵模拟运行因耗时主动中止，
不计 PASS；随后故障矩阵改为三行，每个 consumer 一行，64/256 行并发覆盖不变，
三个 chunk 的完整模拟测试均通过。没有修改数值阈值或放宽输出比较。

## 归档与复算

归档：`artifacts/source/t512-project-producer-copy4-abba-20261218-v2.tar.gz`

SHA-256：`d6ad24966506ed70b331872b27fbff03aba64d9b33d9c14b8c1c536668535a71`

已登记 `artifacts/manifest.sha256`。包内含全部 25 轮原始输出、profile、设备环境、
build identity、执行件、反汇编、测试日志、初次失败日志、修改前/后源码快照、
本轮独立 `task-only.patch`、逐文件哈希、完整命令及复算脚本。
这是 T512 工程优化证据，不替代 `evidence.py` 的正式 QNN acceptance 判定。

```bash
python3 build/project-producer-20261218/experiment.py summary
python3 build/project-producer-20261218/replay.py artifacts/source/t512-project-producer-copy4-abba-20261218-v2.tar.gz
```

复算先验证新归档和旧主线 4 参考归档的 manifest 哈希，再检查构建执行件、
输入登记、单设备身份、900 份输出与原始 steps/profile 统计。
实际复算结果 **PASS**：单设备、900/900 EXACT、全部完整调用统计复现；
日志为 `build/project-producer-replay-v2-20261218.log`。
当前源码、构建脚本及 SDK/库文件也已逐项匹配保留候选的 build identity 哈希。
未提交或推送任何修改。
