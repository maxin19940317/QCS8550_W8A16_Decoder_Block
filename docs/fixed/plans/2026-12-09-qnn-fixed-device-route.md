# 固定编码路线设备实现计划

日期：2026-12-09。状态：已批准（开工前五项按建议）。

## 目标与范围

在设备上实现 `qnn_aligned_fixed_a16_v1`，使 short（0→512）和 long（3968→4096）的
`hidden_out`、`k_out`、`v_out` 通过 `contracts/fixed/qnn_aligned_acceptance.json` 的数值门，且失败调用
不提交输出和 KV。默认动态路线的行为不变。

不在本计划内：T512 prefill（编码未定）、性能达标判定、HMX。性能只记录，不设线。

## 依据

### FP32 能否留在门内

参考的部分步骤用 FP64，DSP 上用 FP32。在 `build/qnn-fp32` 复制参考源码，逐项换成 FP32 后对
QNN 真机判定（临时脚本，不是归档证据；宿主 g++ 与 glibc，默认策略）。

| 换成 FP32 的步骤 | 是否过门 |
| --- | --- |
| RmsNorm、Softmax、Sigmoid、Mul 类、矩阵乘末级换算（各自单独） | 全部通过 |
| 五项同时 | 通过 |

五项同时的最差值：`hidden_out` 单行 relative L2 4.96e-03（门 1e-02）、中位 4.74e-04（门
1e-03）、max_abs 1.39e-02（门 3e-02）；`k_out`、`v_out` 单行 1.83e-04（门 5e-04）、max_abs
1.26e-03（门 2e-03）。

这不证明 DSP 上能过：DSP 的 `exp`、`sqrt` 近似和向量归约次序与宿主不同。

### 现有内核可复用

- `decoder_linear_dot` 给出精确 INT64 和。固定路线输入是 U16 码值 `u`，取 `aq = u − 32768`，
  则 `Σw·u = S + 32768·Σw`，256 粒度截断在精确和之上完成。投影不需要新的点积内核。
- HVX 线程池、注意力分头可沿用结构；数值内核（K/V U8 点积、Softmax）需新写。
- 参考与设备实现不得共用内核代码：`tools/fixed/qnn_fixed/` 不进入 `src/fixed/dsp/`。

## 开工前要定的事

1. **模型输入来源。** 权重、常量、逐行 scale、各图激活编码、两组 K/V U8 编码打包成固定路线
   自己的镜像，由 QNN 证据归档和数值契约生成，SHA-256 登记到 `artifacts/manifest.sha256`。
   现有 `weights.bin` 不复用（与 QNN 权重有舍入差异），也不改写。
2. **RoPE 输入。** 门规定用归档的 cos、sin 码值，归档只覆盖位置 0–511 和 3968–4095。建议镜像
   只带这两段，范围外的位置返回 `DECODER_BLOCK_ARGUMENT`。后果：本路线暂时不能在其他位置
   运行。
3. **编码档位。** C512 与 C4096 的编码不同，会话在 `load` 时由镜像指定一档，不按长度自动切换。
4. **初始 KV。** 门规定 long 用归档的 3968 行初始 KV，现有 RPC 不能写 KV。建议新增
   `write_kv`（仅固定路线实现；默认构建返回错误），默认构建的内核反汇编须与改动前一致。
5. **输出类型。** `y` 返回 896 个 U16 码值，KV 以 U16 码值存储和导出。host 用单独的源文件
   处理固定路线，不在动态路线 host 里分支。

## 全局约束

- 只由 `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` 启用，`build-identity.txt` 写对应 route。
- 新源文件进 `scripts/build.sh` 的源与哈希清单，新开关进白名单；栈预算与
  `-Wall -Wextra -Werror` 不放宽。
- 尺寸计算防溢出，逆序清理；新的 runner 行为配 fake-adb 回归。
- 真机步骤逐次单独授权。

## 任务

### Task 1：镜像生成器

**文件：** 新增 `tools/fixed/prepare_fixed_inputs.py` 和单测；修改 `artifacts/manifest.sha256`。

- [x] 从归档和数值契约生成两档镜像（权重、常量码值、编码、RoPE 段、初始 KV）。
- [x] 归档哈希不符、编码缺失、尺寸不符时不写任何文件。
- [x] 逐项回读与归档一致。

结果：清单新增 `fixed/` 类别五项。权重 14960128 字节两档共用；`fixed_c512.bin` 150144 字节，
`fixed_c4096.bin` 49440 字节；初始 K、V 各 1015808 字节。两次生成逐字节一致。复算：

```bash
python3 tools/fixed/prepare_fixed_inputs.py \
    /home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-formal-d2.tar.gz build/<新目录>
```

### Task 2：可在宿主编译的 C 内核

**文件：** 新增 `src/fixed/dsp/`（标量 C，FP32）和 `tests/fixed/unit/test_fixed_kernels.*`。

- [x] 整数节点（累加与换算、BiasAdd、Add、K/V U8 转换、`v_out`、重排）对参考逐码值一致。
- [x] RmsNorm、Softmax、Sigmoid、Mul 类用 FP32，不要求逐码值一致。
- [x] 整块在宿主上跑 short 和 long，用 `summarize.judge_fixed_numeric` 对 QNN 真机判定通过。
- [x] 变异构建（去掉 256 截断、去掉 `c & 1`）必须使测试失败。

结果（宿主 gcc，不是设备结果）：矩阵乘换算和 `hidden_in` 换算保留 FP64，使整数节点与参考逐码值
一致；其余浮点节点为 FP32。整块对 QNN 真机六项全部通过，超限行数 0：

| 场景 | 张量 | 单行最大 | 中位 | max_abs | 相同码值 / 总数 |
| --- | --- | ---: | ---: | ---: | ---: |
| short | hidden_out | 4.93e-03 | 4.40e-04 | 1.42e-02 | 256377 / 458752 |
| short | k_out | 1.18e-04 | 8.26e-05 | 1.26e-03 | 55672 / 65536 |
| short | v_out | 1.83e-04 | 7.35e-05 | 4.08e-04 | 57680 / 65536 |
| long | hidden_out | 3.04e-03 | 4.72e-04 | 1.02e-02 | 61932 / 114688 |
| long | k_out | 9.33e-05 | 5.56e-05 | 9.61e-04 | 15217 / 16384 |
| long | v_out | 1.36e-04 | 7.51e-05 | 3.41e-04 | 14990 / 16384 |

复算（输出目录须为新目录）：

```bash
python3 tools/fixed/check_fixed_host.py build/device-inputs build/fixed-inputs \
    /home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-formal-d2.tar.gz build/<新目录>
```

`src/fixed/dsp/` 尚未进入 `scripts/build.sh`，在 Task 3 接入时加入源和哈希清单。DSP 没有硬件
FP64，上述两处 FP64 换算和每头每行的注意力打分换算在设备上是软件浮点，耗时未测。

### Task 3：块接口与事务

**文件：** `src/fixed/dsp/`、`src/fixed/rpc/`、`scripts/build.sh`、`tests/fixed/integration/`。

- [x] 编码 KV、长度事务；故障注入下输出、KV、长度保持调用前内容。
- [x] `write_kv` 与固定路线 `run`；默认构建反汇编比对。
- [x] hexagon-sim 上单步结果与宿主 C 内核比对：整数节点一致，整块输出在门内。

结果：

- 固定路线服务在 `src/fixed/rpc/service_fixed.c`，RPC 新增 `write_kv`（默认构建返回
  `DECODER_BLOCK_ARGUMENT`）。固定构建只产出 skel，host 在 Task 4；栈审计 1040 字节。
- 默认构建与改动前（提交 `3124a64`）比对：内核函数中 `decoder_block_create`、`block_project`、
  `project` 只有 PC 相对地址偏移不同，其余差异在 PLT、初始化段和生成的 skel 分发函数；新增函数
  只有 `qcs_decoder_block_write_kv`。
- 服务参数校验（宿主）和块事务（hexagon-sim）由 `tests/fixed/integration/test_fixed_service.sh` 覆盖。
- 真实输入下每场景前 8 步，模拟器与宿主 C 内核逐码值一致（含 FP32 节点），对 QNN 真机过门。
  复算：在 Task 2 的命令后加 `--sim 8`。
- 模拟器（未开 `--timing`，不代表真机）8 步合计含加载：short 1052549514、long 2103059976
  Pcycles。标量实现很慢，formal 采集时长要在真机 smoke 后估计。
- FastRPC 接口本身（stub、skel 联调）只能在设备上验证。

### Task 4：采集与判定

**文件：** 新增固定路线 host；修改 `tools/common/run_device.py`、`tools/common/summarize.py` 及测试。

- [x] 固定路线结果包：逐步 `hidden_out`、`k_out`、`v_out` 码值和身份文件。
- [x] `summarize.py` 用归档的 QNN 输出判定，接入重复运行逐字节一致项。
- [x] fake-adb 覆盖超限、重复不一致、身份不符三种失败。

结果：host 为 `src/fixed/host/fixed.c`（调用守卫 `fixed_call.h`）；host 直接链接服务的端到端检查并入
`tests/fixed/integration/test_fixed_service.sh`（合成输入，不碰设备）。固定构建现在产出 host 和 skel。
契约 `reason` 改为 `device_numeric_acceptance_pending`，状态仍为 `NOT_READY`。设备采集与判定
命令（Task 5，需授权，`ID` 为 adb transport）：

```bash
bash scripts/build.sh build/<构建> -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16
python3 tools/common/run_device.py --transport ID --build build/<构建> --inputs build/device-inputs \
    --fixed-inputs build/fixed-inputs --output build/<结果包> --mode smoke
python3 tools/common/summarize.py build/<结果包> \
    /home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-formal-d2.tar.gz build/<判定>
```

### Task 5：真机数值验收（需授权）

- [x] smoke，再 formal；不过门时先逐节点定位，不改门限。

smoke 结果（2026-12-09，提交 `e6967bb`，`build/fixed-smoke-e6967bb`，未归档，不是设备结论）：

- 身份、结果包、设备、输入、环境和六个 `numeric` 项通过；`collection`（非 formal）和
  `contract.not_ready` 按设计不通过。
- `hidden_out` 单行最大、中位、max_abs：short 4.93e-03、4.40e-04、1.42e-02；long 3.04e-03、
  4.72e-04、1.02e-02。`k_out`、`v_out` 单行最大 1.83e-04。
- 与宿主 C 内核比对：只有 short 的 `hidden_out` 有 10 / 458752 个码值差 1（位于第 21、177、234、
  294 步），其余逐字节一致。
- 整场耗时（单次，ADVISORY）：short 65202.783 ms（每步约 127 ms），long 28356.345 ms（每步约
  222 ms）。据此 formal 两场景各 6 次约需 10 分钟，在单场景 3600 秒超时之内。

formal 结果（2026-12-09，同一构建，`build/fixed-formal-e6967bb`，判定在
`build/fixed-formal-e6967bb-verdict`）：

- 身份、采集、结果包、设备、输入、环境、六个 `numeric` 项和两个 `repeat` 项（各 6 次逐字节
  一致）全部通过；只有 `contract.not_ready` 不通过，故总结论为 FAIL。
- 数值项与 smoke 相同，两次采集首次重复的输出逐字节一致。
- 整场 p50（5 次采样，ADVISORY）：short 65222.697 ms，long 27574.620 ms。

裁定与归档（2026-12-09）：用户裁定契约改为 `READY`。同一结果包按新契约重新判定
（`build/fixed-formal-e6967bb-ready`），总结论 PASS；归档
`evidence/e6967bb-fixed-formal.tar.gz`（7932448 字节）已登记到清单，`evidence.py verify` 复验
通过。归档只有一份，异机备份未做。复验命令：

```bash
python3 tools/common/evidence.py verify \
    /home/maxin/Code/QNN/QCS8550_evidence/e6967bb-fixed-formal.tar.gz \
    /home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-formal-d2.tar.gz
```

该资格的范围：short 和 long 的固定输入，位置 0–511 与 3968–4095；门限与验证使用同一组输入；
不含 prefill 和性能。
- [x] 通过后归档并登记；契约 `status` 的变更单独提请裁定。

### Task 6：向量化与线程

- [ ] 投影接 `decoder_linear_dot` 与现有线程池，注意力和其余节点按分段耗时决定次序。
- [ ] 每次替换后重过 Task 3 的比对；整数节点保持逐码值一致。
- [ ] 完整调用 wall 记录为 ADVISORY。

分段耗时归因（2026-12-09，提交 `3ec31d5` 的 `--profile` 构建，真机 smoke 一次，
`build/fixed-profile-3ec31d5`，ADVISORY，未归档）。输出与 formal 归档运行逐字节一致。数值为整场
各步之和（qtimer 19.2 MHz）：

| 段 | short ms | 占比 | long ms | 占比 |
| --- | ---: | ---: | ---: | ---: |
| 投影整数点积 | 57370.7 | 89.3% | 12973.6 | 46.1% |
| 投影 FP64 换算 | 1760.3 | 2.7% | 434.5 | 1.5% |
| K/V U8 转换 | 515.1 | 0.8% | 2123.1 | 7.5% |
| 打分 | 1195.9 | 1.9% | 4931.3 | 17.5% |
| Softmax | 369.1 | 0.6% | 1361.2 | 4.8% |
| 取值（ValueMatMul） | 1263.0 | 2.0% | 5897.9 | 20.9% |
| SwiGLU | 1178.6 | 1.8% | 294.2 | 1.0% |
| 其余 | 558.3 | 0.9% | 138.2 | 0.5% |
| 段合计 | 64210.9 | | 28153.9 | |

顺序：先把投影点积接到 `decoder_linear_dot` 和线程池（上界：short 段合计减去该段为约 6.8 s，
long 约 15.2 s），再做注意力。FP64 换算占比小，保留。

Task 6 第一步（投影点积）：`src/fixed/dsp/fixed_project.c` 按输出行分四份，HVX 构建用
`decoder_linear_dot` 求精确和，换算到码值与原实现相同；设备构建（`-DFIXED_THREADS`）用四个 QuRT
线程。响应的 `workers` 改为 4，判定同时接受已归档标量版本的 1。已验证：宿主测试和仓库检查通过；
每场景前 8 步的 hexagon-sim（走 HVX 点积，不含线程）与宿主逐码值一致；栈审计主链 1640 字节、
worker 768 字节。线程版本和耗时尚未上真机。分段计时中投影合为一段 `PROJECT`（含换算）。

随后的真机 smoke（2026-12-09，提交 `c9dff22`，`build/fixed-smoke-c9dff22`，未归档）：六个
`numeric` 项通过，两场景三个输出与 formal 归档运行（`e6967bb`）逐字节一致；总结论只因非 formal
采集而 FAIL。整场耗时单次 short 7273.271 ms、long 15276.046 ms（此前标量 formal p50 为
65222.697 ms、27574.620 ms，约 9.0 倍、1.8 倍，ADVISORY）。本版本尚未做 formal 采集。

Task 6 第二步（注意力）：`src/fixed/dsp/fixed_attention.c` 用 HVX 做打分和取值的整数乘加，14 个头
分给同一组四个线程；K/V 的 U8 转换改为每行写入时做一次并缓存行和。FP32 节点算法不变。已验证：
宿主测试通过，宿主整场输出与此前标量版本逐字节相同；每场景前 8 步的 hexagon-sim（HVX，不含
线程）与宿主逐码值一致；栈审计主链 2360 字节、worker 1384 字节。分段计时中注意力合为一段
`ATTENTION`。

随后的真机 smoke（2026-12-09，提交 `0926535`，`build/fixed-smoke-0926535`，未归档）：六个
`numeric` 项通过，两场景三个输出与 formal 归档运行（`e6967bb`）逐字节一致。整场耗时单次
short 4307.047 ms、long 2565.061 ms（上一版 7273.271、15276.046 ms；标量 formal p50
65222.697、27574.620 ms，ADVISORY）。

formal 采集与归档（2026-12-09，提交 `0926535`，`build/fixed-formal-0926535`）：全部项通过，总结论
PASS；两场景各 6 次逐字节一致。整场 p50（5 次采样，ADVISORY）short 4600.902 ms、long
2574.866 ms。归档 `evidence/0926535-fixed-formal.tar.gz`（7927392 字节）已登记，
`evidence.py verify` 复验通过；归档只有一份，异机备份未做。当前固定路线以此归档为准，
`e6967bb` 的标量归档保留。

第二次分段归因（2026-12-09，提交 `d4f29e8` 的 `--profile` 构建，真机 smoke 一次，
`build/fixed-profile-d4f29e8`，ADVISORY，未归档）。输出与 `0926535` 的 formal 归档运行逐字节一致。
整场各步之和：

| 段 | short ms | 占段合计 | long ms | 占段合计 |
| --- | ---: | ---: | ---: | ---: |
| 投影（含 FP64 换算） | 1428.0 | 39.2% | 324.5 | 13.6% |
| SwiGLU（FP32，单线程） | 1189.2 | 32.7% | 291.0 | 12.2% |
| 注意力 | 453.9 | 12.5% | 1628.9 | 68.4% |
| BiasAdd 与 RoPE、K/V 转换 | 263.5 | 7.2% | 64.2 | 2.7% |
| 首个 RMSNorm 与输入换算 | 150.8 | 4.1% | 36.0 | 1.5% |
| 中段 Add、RMSNorm | 125.1 | 3.4% | 30.5 | 1.3% |
| 末段 | 28.4 | 0.8% | 6.6 | 0.3% |
| 段合计 | 3639.0 | | 2381.7 | |
| Host 侧整场 wall | 4601.4 | | 2567.1 | |

wall 与段合计之差（short 962.4 ms、long 185.4 ms）在 DSP 块计算之外，主要是每步一次 FastRPC
的开销（推断，未单独测量）。

Task 6 第三步（SwiGLU）：silu 只取决于 gate 码值，加载时按每张图用原有两个节点算出 65536 项表
（每表 128 KiB）；`silu_product` 仍为 FP32，分给四个线程。已验证：表路径与原节点逐码值一致
（全部 65536 个 gate 码值）；宿主整场输出字节不变；每场景前 8 步 hexagon-sim 与宿主一致；
栈审计主链 2464 字节、worker 1408 字节。

随后的真机 smoke（2026-12-09，提交 `a8fb1ed`，`build/fixed-smoke-a8fb1ed`，未归档）：六个
`numeric` 项通过，两场景三个输出与 `0926535` 的 formal 归档运行逐字节一致。整场耗时单次
short 3636.588 ms、long 2301.480 ms（上一版同为单次 smoke：4307.047、2565.061 ms，
ADVISORY）。

formal 采集与归档（2026-12-09，提交 `a8fb1ed`，`build/fixed-formal-a8fb1ed`）：全部项通过，总结论
PASS；两场景各 6 次逐字节一致。整场 p50（5 次采样，ADVISORY）short 3707.494 ms、long
2299.366 ms。归档 `evidence/a8fb1ed-fixed-formal.tar.gz`（7927265 字节）已登记，
`evidence.py verify` 复验通过；归档只有一份，异机备份未做。当前固定路线以此归档为准，
`0926535`、`e6967bb` 的归档保留。性能优化到此暂停：未做的是 long 的注意力细分与优化、每步
FastRPC 开销、投影的 FP64 换算。

后续注意力归因沿用固定路线 `--profile` 构建。`profile.tsv` 保留整段 `ATTENTION` 的墙钟 ticks，并追加
`QK_WORK`、`SCALE_MASK_WORK`、`SOFTMAX_WORK`、`AV_WORK`。四列分别累加所有头在对应子段的工作线程
计时，用于比较计算负担。不同线程可以同时执行，四列之和不能与整段墙钟相加或直接换算为整场加速。
新分段仍待固定路线真机采集。

## 风险与停止条件

- DSP 浮点近似使结果超限：先定位到节点，提高该节点精度；仍超限则停下，报告所需精度和代价，
  不自行放宽门。
- 门限只在一组输入上标定过，换输入的表现未知。
- 标量实现（Task 2、3）预计很慢，formal 采集的时长在 Task 3 后估计；不可接受则把 Task 6 提前
  到 Task 5 之前。
