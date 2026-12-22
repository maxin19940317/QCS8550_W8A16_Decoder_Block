# R7 执行：数值域、会话所有权、工作点与独立优化实验

## 结论

本轮代码修复和指定实验已执行，**P1 生产验收仍 BLOCKED，未晋级生产默认**。
冻结的 R7 TURBO 工程基线 **91.8578385 ms** 保持历史身份，不被新样本覆盖。
新运行时最终对照在 AV ABBA 中为 **92.5873695 ms**（n=10），在 RMS 两组 ABBA 中为
**92.139375 ms**（n=20）；这些是不同采集窗口的对照，不拼成 kernel 提速结论。
**80 ms 研发目标未达成**。保持 COPY4 + CHUNK256 + FFN_GROUP4、RMS_HVX_SUM 和原 SwiGLU LUT 路径。

没有新的性能变体晋级：COPY2 无稳定收益；COPY8、LUT8 回归；AV 驻留减少逻辑复制但
wall 改善不稳定；关闭 RMS 整数归约经最终复测也未保留。
没有更改数值阈值、Scalar Oracle、生产性能默认开关、全局频率或权限，也没有提交/推送。
测试部署只设置新创建探针文件的可执行位；已有 sysMon 输出备份后原样恢复并校验哈希。

## 身份与边界

- route：`qnn_aligned_fixed_a16_v1`；QCS8550/kalama，transport 1；固件
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。
- SDK 6.6.0.0，Tools 19.0.07，Hexagon v73 / HVX 128 B，`-O2 -fno-fast-math -ffp-contract=off`；
  全部 flags、host/skel、生成 QAIC 文件和依赖哈希随各构建归档。
  旧 `performance_profile=regression_default` 字段不能识别 CORNER；本轮按完整 DSP/host
  `DSP_CORNER` flags 与实测查询区分工作点，不依据该字段推断 DCVS。
- R7 冻结归档 SHA：`d6ad24966506ed70b331872b27fbff03aba64d9b33d9c14b8c1c536668535a71`，
  路径 `artifacts/source/t512-project-producer-copy4-abba-20261218-v2.tar.gz`，本轮先复验。
- 主线目录 `build/r7-execution-20261218/`；实际日志跨至 2026-12-19，设备日历不等于主机日历。
  频率关联使用原始 qtimer，而不靠日历时间拼接。
- 所有 kernel A/B 采用同档 TURBO、相同输入、各自交错对照；formal 每轮 6 次，rep0
  预先作为 warmup 排除计时，rep1..5 全保留。rep0 输出仍参与正确性检查。
- 完整调用 wall 为 `steps.tsv` 的 `(end_ns-start_ns)/1e6`，包括 stage、RPC、DSP、响应检查与
  hidden 提交；不包括 load/reset、额外 KV 导出、文件 I/O 或 push/pull。KV 导出 staging 不在该计时内。
- 初始工作区已经将 worker 分配改为 **8192 B**；这不是本轮引入的优化，不与冻结 R7 的
  4096 B 审计限额混称。保留用户已有 dirty 修改，修改前快照随包保存。

## 第一阶段

### P1-01：RMS / INPUT 合法数值域

**FIXED / DERIVED + PASS（已测域）**。在第一次 qf32 运算前检查充分合法域；非法参数/行
使用原 Oracle，非法 INPUT lane 先置安全操作数、最终强制原标量回退。
保留原误差门线、节点编码、舍入、饱和、lazy exact_root 与 R6 mutation。

RMS 证明覆盖第一次乘法、gamma 乘法、bias 加法、magnitude、guard、int32 转换和
centered 原 Binary64 offset 加法。INPUT 另有前置差/乘积范围及 underflow 预算。
完整推导见 `r7-rms-domain-20261218.md`、`r7-input-domain-20261218.md`。
证明使用本地 V73 PRM 正常域误差模型和已有保守预算，不把测试零差异称为 ISA 全状态形式化证明。

真机原始报告：`real-rms-current/`。

| 真机测试 | 结果 |
| --- | --- |
| RMS 非 centered | 47 cases / 42112 codes，0 mismatch |
| RMS centered | 47 cases / 42112 codes，0 mismatch |
| 模型 RMS 输入，非 centered | 512 rows / 458752 codes，0 mismatch |
| 模型 RMS 输入，centered | 512 rows / 458752 codes，0 mismatch |
| INPUT 前置域 | 1412 cases / 57124 codes，0 mismatch，target HVX |

给定极端 out.scale/gamma 反例实际执行，并验证与未修改 Oracle 相同；没有把 R7 的
Host 饱和浮点模型当成旧 V73 误码证据。另保留 Host/V73 mutation、负整数、正负饱和、
抵消、零、次正规、尾部与非法输入原子性测试。旧 source-bound CPU reference 工具身份
不匹配的失败记录保留；没有跳过该门伪称正式精度 PASS。

### P1-02：会话所有权、Busy Destroy 与输出事务

**FIXED；Host/QuRT/真实 RPC 已测路径 PASS**。

- 服务端用 ID 注册表代替直接解引用远端传入指针；每会话一次只能有一个调用，旧 handle
  关闭后不能命中新分配对象。所有有状态 RPC 都受所有权约束。
- `fixed_projector_busy → fixed_prefill_busy → fixed_block_busy` 前置检查；busy destroy
  不释放子对象。父析构传播状态，正常释放按逆序；要求直接 C 调用方也串行化生命周期。
- profile 全局统计有独立 run 所有权门；Host 测试覆盖不同 session 同时 profile 的拒绝。
- **真实发现并修复**：旧持久 HMX lock 在 load 线程取得，从另一 RPC 线程 run 会在
  `hexkl_micro_hmx_acc_clear_int32` 触发 DSP exception（原始 `rpc-device/` 保留）。
  SDK `HAP_compute_res.h` 的 `HAP_compute_res_hmx_lock` 明确要求同一调用线程执行 HMX。
  现绑定 load 的 DSP thread；忙时返回 BUSY，空闲异线程访问返回 BADSTATE，绝不执行 HMX。
- **真实发现并修复**：FastRPC 在错误返回时会改写 raw `rout` 缓冲区，即使服务端早退。
  `fixed_call.h` 新增事务 KV 导出；公开缓冲区仅在成功后提交。run 沿用现有 staging。
  探针保留 `wire_changed` 和 `public_committed`，没有将 wire 改写掩盖成“没有发生”。

最终真实 RPC 结果在 `rpc-device-final/raw/events.tsv`：truncate/read_kv/write_kv/run
四类竞争均返回 BUSY；主调用正常完成，公开输出未提交，串行重试成功；idle 异线程
run 被 BADSTATE 拒绝；release 和 close 成功。**30/30 输出**与登记参考逐字节一致。
原 raw probe 的两次 FAIL（HMX 线程异常、wire buffer 改写）完整保留，不能计为 PASS。

支持的固定路线客户端契约是：同一客户端线程负责 load/run/state/release；竞争调用会拒绝。
未声称支持跨线程迁移持久 HMX 锁，也未完成多个真实 HMX loaded session 的资源仲裁验证。
原始 SDK raw close 与在途 RPC 重叠仍未执行，生产客户端不得这样使用。

### P1-03：投档状态、可重试释放与工作点

**代码/已测路径 PASS，真实 HAP 失败注入 NOT RUN**。

采用 NONE/ACTIVE/CLEANUP_FAILED 状态，分别保存 reset 与 destroy rc。
destroy 成功可证明释放；unsupported destroy 只在 reset 成功后容忍；其余失败保留对象。
begin 失败且无法确认清理时不丢失上下文，后续 retry/release 可以重试。
BURST/CORNER 均在 block/HMX 初始化后投档，释放先处理 session vote，再处理 block/HMX。
二者 context 指针不同，没有把 HMX power-down 与 session DCVS reset 混为一个操作。

fixed 专用 IDL 新增普通 **release RPC**，只在 `QCS_DECODER_FIXED_SESSION` 预处理下生成。
Host 仅在 release rc/status 都成功后 raw close，避免假设 `remote_handle64_close` 出错后仍可重试。
release 失败保留 handle，重复 release 成功后可关闭；旧 raw close 仅保留兼容的串行成功路径。
主线默认 dynamic QAIC 输出路径未增加此方法；最终全部 **114 个函数反汇编一致**。

Host 四个 ASan/UBSan 变体和 QuRT V73 故障矩阵 PASS；V73 真机运行的是明确标识
`hap_stub=1` 的同一故障矩阵，不是实际强制 HAP API 失败。报告显示 14 blocks / 14 frees，
begin/reset/destroy、unsupported、busy preflight、release 顺序与重试均通过。
真实硬件正常 load/release/close 和 RPC 重试另有独立证据。

#### 请求不等于实测

独立诊断（不用于 kernel ABBA）同时采 HAP 与 sysMon；sysMon 明确使用
`--debugLevel 1 --dcvsOption 1`，不覆盖应用 DCVS。按每次 rep1..5 T512 qtimer 区间，
只选择完整落入区间的采样周期，按周期长度加权：

| 构建请求 | HAP Q6 | pcycles/qtimer Q6 | sysMon Q6 | sysMon BIMC min / mean / max MHz | HAP DCVS |
| --- | ---: | ---: | ---: | --- | ---: |
| TURBO | 1401.6 MHz | 约 1401.6 MHz | 1401.6 MHz | 547.35 / 2141.9603 / 3194.89 | 0 |
| 不显式投档 | 460.8 MHz | 约 460.8 MHz | 460.8 MHz | 547.35 / 547.35 / 547.35 | 0 |

TURBO 采样覆盖 435.0/441.111771 ms，不投档覆盖 1252.0/1256.942813 ms；这是采样覆盖，
不是利用率。HMX clock 查询返回 **-3**，不可观测；不能解释为 0 Hz。
TURBO 的 BIMC 并未固定，不能说“全系统锁频”。thermal/user clock-limit 列为 0，
仍保留各轮温度记录，不由此保证所有热状态。

历史 Adaptive/DCVS **277.632 ms** 保持独立历史记录。本轮“不投档”实际 DCVS 查询为 0，
因此**不能**把它宣称为已确认 DCVS 开启的 Adaptive 新基线。
最终不投档构建 T512 p50 **261.977396 ms**（n=5），仅作为该实测工作点记录。
不将其与 TURBO 的差额归因于 kernel 优化。

### P1-04：正式 Decode、精度和 Stack

**总状态 BLOCKED / 正式 checker 返回 FAIL**，不是数值门失败。

修复 manifest 对既有 `artifacts/source/` 路径的受限兼容，拒绝别名重复和路径穿越；
没有更改原哈希。QNN 参考完整性 verify PASS，从已登记归档恢复 C512/C4096/prefix K/V，
五个生成物全部匹配既有 manifest。正式 short/long 各六轮已执行，包含 reset、prefix 写入、
逐 token 推进、KV 读回与重复性；实际范围 short 0..511、long 3968..4095。

最终 `final-decode-summary/verdict.tsv`：

| QNN 数值项 | 最大 relative L2 | max_abs | 门结果 |
| --- | ---: | ---: | --- |
| short hidden | 0.00497226 | 0.0138912 | PASS |
| short K | 0.000130202 | 0.000839070 | PASS |
| short V | 0.000217757 | 0.000407807 | PASS |
| long hidden | 0.00153943 | 0.00444740 | PASS |
| long K | 0.0000908274 | 0.000960928 | PASS |
| long V | 0.000195677 | 0.000340762 | PASS |

六项超限行均为 0，short/long 六轮重复字节一致。使用原契约，不宣称 QNN bit-exact。
正式 acceptance 的 **build** 项拒绝当前候选 flags；dirty source 也未提交去绕过门。
不放宽合同、不伪造 release commit，故总验收仍 FAIL。17 节点真实 HTP dump 未找到，
不能用已有 CPU 40 张量或 x86 HTP emulator archive 替代。

静态工具现在枚举所有可达外部函数，支持显式假设预算，但不会将它们冒充实际证明：

| 最终构建 | main 镜像内小计 / 工具限额 | worker 镜像内小计 / 工具限额 | 完整栈结论 |
| --- | --- | --- | --- |
| final-runtime | 5960 / 8192 B | 3304 / 4096 B | UNVERIFIED |
| final-profile | 6272 / 8192 B | 3304 / 4096 B | UNVERIFIED |
| final-memtrace | 7216 / 8192 B | 3304 / 4096 B | UNVERIFIED |

当前 worker 源码请求 8192 B、128 B 对齐，与上述保守审计限额是两个量。
外部 `sqrt`、`vsnprintf`、运行库及调用入口外框架开销没有证明上界；未知不当作零。
目标 unsigned PD 的 stack base/size 查询均返回 -1，不能当作零栈或高水位结果。
未使用私有符号或涂写正在运行的 FastRPC 栈。真正每线程高水位、外部帧和错误路径
余量仍 BLOCKED；TSan 缺 `libtsan_preinit.o`，NOT RUN，不以 ASan 代替。

## 第二阶段：独立 ABBA

所有数值为各组原始完整调用的 p50 ms，不能跨源码阶段合并；n 为每臂有效样本数。

| 单因子 | n | 对照 | 候选 | 候选减对照 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| COPY2，初始 P1 快照 | 10 | 91.462683 | 91.368308 | -0.094375 | DEFER，微小且不稳定，保留 COPY4 |
| COPY8，同上 | 10 | 92.086379 | 93.849479 | +1.763100 | REJECT |
| SwiGLU LUT8，owner 快照 | 10 | 92.216927 | 92.844011 | +0.627083 | REJECT |
| AV 驻留，owner 两组 | 20 | 92.311380 | 91.888177 | -0.423203 | 组间不一致，不晋级 |
| AV 驻留，最终运行时 | 10 | 92.587370 | 92.409948 | -0.177422 | DEFER，未证明稳定净收益 |
| 关闭 RMS_HVX_SUM，owner 快照 | 10 | 93.314922 | 92.819974 | -0.494948 | 初测，不能单独保留 |
| 关闭 RMS_HVX_SUM，最终两组 | 20 | 92.139375 | 92.497265 | +0.357890 | REJECT，保留精确回退与原配置 |

最终 AV 对照/候选 T512 分布分别为 min/p50/p95/max：
`90.494844 / 92.5873695 / 93.649115 / 93.649115` 与
`90.961875 / 92.4099475 / 93.897396 / 93.897396`。
接续 T1 p50 为 `7.111172 / 7.082239 ms`；不把 0.177 ms 的小差额称为确定加速。

AV 真机 memory trace 的权重逻辑复制 **2064384 → 294912 B**，QK 保持 294912 B。
这验证复用路径命中，不是 DDR PMU 事务或 7 倍加速。使用现有 VTCM 权重区
155648 B 中的最多 32768 B 双 tile，申请量不增加；完整 K-loop、clear/readback 顺序不变。
V73 隔离测试覆盖 32 个成功场景、24 次故障检查；真实硬件错误恢复未注入。

SwiGLU 仍为完整 65536 项精确表。隔离 Host/V73 各比较 1331374 个输出码，候选全表索引
196608 次均通过；但目标编译器把候选 U64 写回拆成 halfword stores，完整调用没有收益。
采样诊断每 4096 元素观察一段 64 元素，每调用 608 samples；四 worker 合计的中位 ticks
为 lookup=10051、math=5027、fallback=1372，rejected sampled blocks=98。
它们包含插桩成本，既不是完整阶段 wall，也不是硬件利用率。

RMS 诊断（独立构建、四 worker 求和；root/fallback 是 worker 时间子集）：

| 项 | RMS1 | RMS2 |
| --- | ---: | ---: |
| rows | 512 | 512 |
| whole-row fallback | 0 | 0 |
| fallback lanes | 23777 / 458752（5.182975%） | 18635 / 458752（4.062108%） |
| exact-root recomputes | 512 | 512 |
| exact-root worker sum | 5.683438 ms | 5.667396 ms |
| fallback helper worker sum | 8.118594 ms | 7.077344 ms |

原始 `rms.tsv` 有逐 worker 数据；fallback helper 时间包含 flags 检查，不能只称为有效
标量乘法时间。每行都重算根是本模型观察，不是所有输入的必然性；没有据此删除 Oracle。

## 验证、命令与交付

- **PASS**：81 项 Python 构建/栈/manifest/runner 相关测试；服务全套、调用守卫、KV staging，
  48 轮 T512/T1 共 **1728/1728** 输出 EXACT；真实 RPC **30/30** 输出 EXACT。
- **PASS**：R6 RMS root mutation、INPUT 前置域 mutation、projection pointer mutation、
  Softmax 7204 cases + saturation mutation、QK/Projection QuRT 故障矩阵与重试。
- **PASS**：dynamic 默认构建全部 114 函数反汇编一致；固定路线构建 no-profile/profile/memory trace。
  去除文件路径首行后的原始反汇编逐字节一致，18 个 ELF allocated sections 一致
  （排除 note/build-id 元数据）；没有声称整个 ELF 文件 SHA 相同。
- **PASS（限定）**：Host/V73 模拟和真机 stub 的 HAP 失败状态机；真实 HAP 强制失败 NOT RUN。
- **BLOCKED / UNVERIFIED**：真实 17-node HTP、正式 build acceptance、完整 runtime stack/high-water、
  TSan、多个实际 loaded HMX session 仲裁、跨线程锁迁移；不宣称模型质量或整模型吞吐。

实际入口示例，完整 argv 在 `commands.jsonl`、各探针构建 identity 和原始日志中：

```bash
python3 build/r7-execution-20261218/experiment.py build final-runtime
python3 build/r7-execution-20261218/experiment.py run final-decode final-runtime short long
python3 tools/common/summarize.py build/r7-execution-20261218/final-decode artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz build/r7-execution-20261218/final-decode-summary
bash tests/fixed/integration/test_fixed_lifecycle.sh
bash tests/fixed/integration/test_fixed_service.sh
bash tests/fixed/unit/test_fixed_prefill.sh
bash tests/fixed/unit/test_fixed_prefill_softmax_opt.sh
bash tests/fixed/unit/test_fixed_qk_pipeline.sh
bash tests/fixed/unit/test_fixed_prefill_pipeline.sh 256
python3 build/r7-execution-20261218/verify_dynamic.py dynamic-final
python3 build/r7-execution-20261218/summarize.py
python3 build/r7-execution-20261218/diagnostics.py
```

新构建/采集目录只允许不存在的路径；复验时选新名字，不覆盖本次证据。
输出归档及 SHA-256 在下节登记。没有执行生产合并或发布。

## 归档

归档：`artifacts/source/r7-execution-20261219-evidence.tar.gz`，已登记 manifest。

SHA-256：`afcf8ee9501a79ac246ab1f30f00c1c8261f837fb7f7c7755524ac123c71678f`

包内 4529 个 payload 文件及逐文件清单，包括 31 个完成构建、全部原始测量/失败材料、
真实 RPC 数据、sysMon bin/CSV、源代码快照、测试脚本/日志和依赖。
`source-by-sha/` 补齐每个 build identity 已记录的源码与 HexKL 依赖；中间版本通过
逆向本轮差分重建，只有 SHA 与原构建记录完全相同才接受，`source-closure.json` 无缺项。
这不是整个 SDK/固件的 hermetic 重建声明：另有采集时 SDK 头文件/工具哈希，实际外部
运行库栈仍未证明。生成物与源码分开保存，没有把旧构建标成当前源码构建。

```bash
python3 build/r7-execution-20261218/replay.py artifacts/source/r7-execution-20261219-evidence.tar.gz
```

复验依赖已登记的冻结 COPY4 归档；正式 Decode 重判另需已登记 QNN formal-d2 参考。
包校验 PASS 只表示身份、原始数据与统计可复算，**不改变正式 acceptance FAIL 或生产 BLOCKED**。

实际归档复验 **PASS**：4530 个文件、31 个构建、1141 条 build identity 哈希全部匹配，
1728/1728 全调用张量与 30/30 RPC 张量 EXACT，逐轮及 ABBA 统计复现。
日志：`build/r7-execution-replay-20261219.log`。
另外从归档恢复 final-decode 到全新临时目录，再运行原正式 checker，六项 QNN 数值
判定及 acceptance FAIL 的 verdict.tsv 逐字节复现；日志
`build/r7-archive-numeric-check-20261219.log`。本轮探针设备临时目录已在取回证据后清理。
