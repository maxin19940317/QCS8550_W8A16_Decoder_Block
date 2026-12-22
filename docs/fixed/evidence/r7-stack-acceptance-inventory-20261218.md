# R7 P1-04：栈计量与验收材料盘点

主线后续已修复 manifest 路径兼容、恢复正式 Decode 输入并执行数值门。
本文保留盘点时点的缺口；最终状态见 `r7-execution-20261219.md`。

2026-12-18；路线：共享 stack audit（dynamic / fixed），验收盘点为 fixed。
本次仅改 `tools/common/stack_audit.py`、其单元测试和本文。未运行构建、设备、adb，未提交，未修改源码、构建脚本、manifest、频率或权限。工作区有主线并发修改，以下是读取时快照，不是主线最终状态。

## 1. 结论与边界

- **PASS / OBSERVED**：栈工具 16 项单元测试；默认位置参数及构建退出行为兼容；冻结反汇编的小计可复现。
- **UNVERIFIED**：镜像外部函数、FastRPC 调用入口之前的栈、运行时高水位及完整栈安全。显式外部预算是调用者假设，不能使运行时状态变为 PASS。
- **PASS / OBSERVED**：正式 short、long hidden 均找到且 SHA-256 匹配。R7 review 的 short 缺失是当时材料限制，不能沿用为本机现状。
- **BLOCKED**：正式 C512 / long prefix 的现成测试副本不匹配；可从已登记 QNN 归档恢复。当前 manifest 第 224–231 行 `artifacts/source/...` 不符合现有解析器命名空间，官方证据检查先失败。本文不替主线改 manifest。
- **BLOCKED**：没有在本次检查的归档、reference 和相邻 QNN capture 中找到可绑定 R7 T512 + next 的真实 HTP 17 节点完整 dump。CPU 40 张量 reference、x86 emulator boundary 和真机最终输出分别存在，不能互相替代。
- **NOT RUN**：当前源码的新构建、真机运行、动态/固定反汇编隔离、实际高水位、TSan、时钟采集、性能。性能结论 **N/A**：本次不是内核性能变更。

已读 `AGENTS.md`、sm8550-npu-development 路由及 coding/acceptance 约束、block-stability 与两路线附录、R7 review §2.3 / P1-04 / handoff。数值节点、舍入、饱和、阈值、失败提交和 KV 语义均未修改。

## 2. 栈工具的计量契约

旧行为把外部调用置零，只显示最深链；因此 `sqrt`、`vsnprintf` 等被省略，其他非最深分支的外部函数也不可见。另发现直接自递归 `call <自身>` 被过滤，本次修复；本函数局部 `jump <自身>` 仍作为循环处理。

新输出保留首行 `stack_bytes=... limit=... chain=...`，其中 `stack_bytes` 明确等于镜像内 direct-call 小计。新增：

- `linked_image_subtotal_bytes` / `linked_image_status`：只判断镜像内小计。
- `external_symbols`：所有从指定入口可达的未知外部符号，不限最深链；`@plt` 归一到普通名称。只有 PLT stub 仍算外部，存在同名真实定义则分析真实定义。
- `unknown_external_symbols`、`external_budgets`：明确缺项及逐符号预算；预算须覆盖外部整个同步调用子树，不只是入口帧。拒绝负数、非整数、重复、不可达或镜像内符号预算。
- `accounted_stack_bytes` / `budget_chain`：加入显式预算后重新选择最深链；不同顺序调用取最大值，不把兄弟调用相加。部分预算只能得到部分计量。
- `accounted_margin_bytes`：预算限额减已计量值，**不是已证明运行时余量**。
- 顶层 `status=UNVERIFIED`：只要存在外部调用，即使全有预算也如此；`budget_status=PASS` 仅指全部预算明确且该假设下未超限。`runtime_stack_status=UNVERIFIED` 始终显式输出。

默认退出 0 仍只表示兼容的静态小计/已指定预算未超限；超限退出 1。新选项 `--require-external-budgets` 在未超限但有未知外部时退出 2；预算全覆盖且未超限退出 0，仍不称运行时 PASS。递归、间接 call、寄存器大小栈帧等既有错误继续拒绝。无外部时 `status=PASS` 也仅限定 `scope=linked_image_direct_calls`。

适用边界：这是对当前 objdump 文本模式的分析，不是完整 ISA/CFG 验证器；保留现有保守帧相加及 alignment 计量。不能证明未识别的 SP 修改、外部 callback、异步调用、入口外 wrapper 或异常栈；也不从 ELF/源码自动推导线程容量。不能用预算覆盖间接调用或递归错误。没有为真实库函数编造任何预算。

### 冻结镜像与当前分配必须分开

| 冻结反汇编 | 入口 | 小计 B | 本次复算所用审计限额 B | 差值 B | 运行时结论 |
| --- | --- | ---: | ---: | ---: | --- |
| `build/project-producer-20261218/copy4/disassembly.txt` | 默认 RPC entry | 5936 | 8192 | 2256 | UNVERIFIED |
| 同上 | `fixed_worker_main` | 3304 | 4096 | 792 | UNVERIFIED |
| `build/t512-r7-memtrace-20261218/disassembly.txt` | 默认 RPC entry | 7200 | 8192 | 992 | UNVERIFIED |
| 同上 | `fixed_worker_main` | 3304 | 4096 | 792 | UNVERIFIED |

4096 是 R7 冻结审计的限额，不是本次证明的实际 worker 分配。**当前源码 OBSERVED**：`src/fixed/dsp/fixed_project.c:23` 为 `STACK = 8192`；264 行 `memalign(128, STACK)`，275 行将同一 `STACK` 传给 `qurt_thread_attr_set_stack_size`。读取时 `scripts/build.sh` worker 审计仍传 4096。这是分配与审计策略的差别，不能把旧 ELF 的 3304 直接用于新源码高水位结论。8192 的变更来源由主线另查；sidecar 未调整它，也未判断其引入时间。默认 RPC 的 8192 同样是工具限额，不是已查询到的 FastRPC 线程容量。512 B 最小裕量不是本次确认的 SDK 保证。

冻结构建实际 host/skel 均在本机存在，且逐个匹配其 build identity：

| 构建 | host SHA-256 | skel SHA-256 |
| --- | --- | --- |
| COPY4 | `27feba9d3b75ba2cc0d51b526a27dbae9d25e8ff84645205967687b2acc76ae8` | `fc055c502d425e7af7f42f1ede8c16df7b0fcff41675127662c74f30cf4e2317` |
| memory trace | `4ab925c4b874b5379b4ac4e918b9cd1b1bcd8fa84363496052f0bf416ab5340c` | `e7ef6112bf7e4ac54dfa47f773cf5f659227425999ba9f66a26e66a131f2910a` |

反汇编 SHA-256 分别为 `9d8d8c791bd35c5f98fb48ce94333ff2f3dfd66eddc86ff0433247c1a444e30b`、`01bcee8576ba850a6c24630f21486d9abbfdaac6b8812c466c0d78cc5fea17f0`，均匹配 identity。当前多个源码及本次 stack tool 已不匹配旧 identity，不能把这两个 ELF 当作主线修改后的构建。

## 3. SDK 支持的栈相关接口

只检查本机 `/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0`；构建脚本使用 `rtos/qurt/computev73/include{,/qurt}`。下列事实来自头文件、SDK PDF 和库符号，**不代表目标固件已经运行成功**。

### 原生 QuRT：地址、容量和 profile 计数

`rtos/qurt/computev73/include/qurt/qurt_thread_context.h:147–187`：

```c
int qurt_thread_context_get_stack_base(unsigned int thread_id, unsigned int *sbase);
int qurt_thread_context_get_stack_size(unsigned int thread_id, unsigned int *ssize);
```

两者成功返回 `QURT_EOK`，其他返回为失败；`safe_api=no`、`sdk_api=yes`，process class 列为 root/trusted/signed，dependencies None。`qurt_thread.h:176` 定义 `typedef unsigned int qurt_thread_t;`。可以记录线程 ID、API rc、成功时的地址/容量；当前 unsigned FastRPC PD 是否可用仍 UNKNOWN，失败时不能使用输出或把未填值当零栈。这些接口不提供历史峰值，SP 差也只能是瞬时快照。

`qurt_event.h:91–96,291–306`：

```c
typedef struct qurt_sysenv_stack_profile_count {
    unsigned int count;
    unsigned int count_watermark;
} qurt_sysenv_stack_profile_count_t;
int qurt_sysenv_get_stack_profile_count(qurt_sysenv_stack_profile_count_t *count);
```

头文件分别称字段为 stack profile count for usage / watermark；返回 `QURT_EOK` 表示成功，`safe_api=no`、dependencies None。无 thread ID 参数，无“每线程已用字节”契约，也没有在此公开接口说明启用/重置方式。**不得把 count/count_watermark 导出为 stack_used_bytes / high_water_bytes。** `docs/pdf/80-VB419-178_D_Qualcomm_Hexagon_QuRT_RTOS_User_Guide_SDK.pdf` 第 382、385 页也只描述 profile count，没有补足字节语义。

以上三个函数均通过 `hexagon-nm.exe` 在 `rtos/qurt/computev73/lib/pic/libqurt.a` 找到 `T` 定义。库中的 `qurt_osam_stack_usage_fill_count_local` 是观察到的内部符号，不是建议调用的公开 API。

### CMSIS：头文件有 watermark API，当前 QuRT worker 不能直接套用

`rtos/qurt/computev73/include/cmsis/cmsis_os2.h:211,387–395`：

```c
typedef void *osThreadId_t;
uint32_t osThreadGetStackSize(osThreadId_t thread_id);
uint32_t osThreadGetStackSpace(osThreadId_t thread_id);
```

`GetStackSpace` 明确返回依据运行期间 watermark 的剩余栈字节，线程 ID 必须由 `osThreadNew` 或 `osThreadGetId` 获取。本次扫描 computev73/lib 下全部 `.a`，没有找到 `T osThreadGetStackSpace` 或 `T osThreadGetStackSize`。这不证明其他环境绝不存在实现，但不足以承诺当前 skel 可链接或目标固件导出。`osThreadId_t` 与 `qurt_thread_t` 不同，不能强转复用。

**BLOCKED / UNKNOWN**：没有找到当前原生 QuRT worker / FastRPC 线程可直接调用、返回每线程历史栈峰值字节的公开 API。不要虚构 `qurt_thread_get_stack_usage` 一类名称。

主线的 profile-only runtime snapshot 可以先记录原生 base/size 的 rc 与有效值，保持 high-water UNVERIFIED。若后续采用自有 worker 的填充扫描，必须是独立诊断实现：仅在创建线程前初始化自己拥有的内存，记录实际 aligned base/size，线程停止或可靠同步后再读取，join 后、free 前完成归档。不能涂写正在运行的 FastRPC 栈；填充扫描只观测写入痕迹，未写过的预留栈区和未覆盖路径仍可能漏计。真正验收还需覆盖 no-profile/profile/memory-trace、错误/日志/回退路径及外部库，分别绑定 ELF、SDK/固件、线程和工作负载。

## 4. 可用输入及恢复途径

以下均为实读字节并计算 SHA-256；`D = build/device-inputs`，`L = build/t512-route-investigation-20261211/dynamic-inputs`。

| 输入 | 现有路径 | 字节 | 匹配的 manifest SHA-256 |
| --- | --- | ---: | --- |
| short hidden | `D/hidden_short.f32` | 1835008 | `500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c` |
| long hidden | `L/hidden_long.f32` | 14680064 | `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688` |
| next hidden | `D/hidden_next.f32` | 3584 | `59127fb893bf66db7e2de997426c8a692a3645a00c8904b5056e72fc985c5d41` |
| fixed weights | `D/fixed_weights.bin` | 14960128 | `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af` |
| C4096 | `D/fixed_c4096.bin` | 49440 | `e7e363e6fefc604c342cd20297e9ad0c78743cf8d05b30ab9565932d07de0fff` |
| T512 profile | `D/fixed_t512.bin` | 150784 | `b62aad82ac2179294170ccc34857b23219208c9a308cfb036328ab95c79f3d24`（登记名 `source/fixed-t512-profile-20261215.bin`） |

重要陷阱：`L/hidden_short.f32` 哈希为 `f713db748fcdb14b9262952ec5fa2646626d8c883860fdb54355fde50fc2c189`，是 smoke source 输入，不是正式 short。不要整体复制 L 目录。相邻仓库 `../QCS8550_Decoder_Quant/build/b1-inputs-recheck-1/hidden_P1.f32` 和 `hidden_P2.f32` 也分别实算匹配正式 short/long。

在本仓库 build 文件枚举中，25 个名为 `fixed_c512.bin` 的文件均为 `bb27f905cd239782666e83cf25544103b4bba4fec16323fad59f22551c986501`，不匹配正式 C512。测试目录的 long/prefix 同样不匹配正式数据，不能使用文件名代替身份。

只读内存实验：读取正式 QNN tar 成员，通过只读 member adapter 调用现有 `prepare_fixed_inputs.build(Evidence(...), contract)`，未写输出、未绕过 CLI 生成正式包。以下五项输出 **5/5 字节哈希匹配 manifest**，证明材料可恢复，不替代官方归档验证：

| 生成项 | 字节 | SHA-256 |
| --- | ---: | --- |
| fixed weights | 14960128 | 同上 |
| C512 | 150144 | `a1cf1082d56deae26fa6e4229b21b253bf297203e39646cf987e76ec2b629f03` |
| C4096 | 49440 | 同上 |
| prefix K | 1015808 | `1e9319772314928d92d318573076a1ca599e100d4418fdbc9a78acc219c6d1b6` |
| prefix V | 1015808 | `2fe7329e0cb15bb248a87e61635689243a89d70712a6de47294de4e7e333df17` |

读取时 manifest 文件 SHA-256 为 `576bc9243ddee4767b649983b418308b2c8d635d279a21b53314c9ba6cb82528`。该表只绑定这次快照；主线修复 manifest 后须重新校验。

## 5. QNN / CPU / 正式验收证据分别盘点

| 材料 | 实际内容与身份 | 能支持的结论 |
| --- | --- | --- |
| `artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz` | 70068715 B；SHA `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712` 匹配 manifest；50/50 内部 files.sha256 匹配；metadata 为 kalama、short/long hidden/k/v + cos/sin、18 个 constants、2 个 long_prefix | 真实 QNN decode 最终输出参考；不是 17 中间节点 dump；官方完整 chain 验证当前 BLOCKED |
| `artifacts/qnn-evidence/qnn-0.3c-boundaries.tar.gz` | 65127750 B；SHA `ad3a06fbc595ff6cbb2dde577df694702569423cb9727cb61b1e05b64f6ffd49` 匹配；335/335 内部哈希匹配；`producer=x86_htp_emulator`；P1 L0 有 50 tensors，L1/L2/L83/L498 与 P2 L3996 各 55 | 可做 emulator 节点定位；即使 device 字段含 kalama，也不是 HTP 真机逐节点证据 |
| `artifacts/qnn-evidence/q3-prefill-device-smoke-20261211.tar.gz` | SHA `71edcbf8c3ad96482ea5214dcb2845df129bb313538c5ff34db9176030e6a7e1` 匹配；21 个成员 | smoke 最终输出；未见 rms1/attention_probs 等完整中间 dump |
| `build/r6-cpu-reference-20261218-203021/reference/identity.json`；`build/t512-soa-reference-20261218/identity.json` | `scope=fixed_t512_cpu_exact_code_gate_v1`；各 40 tensors | 17 prefill + 17 next + 6 final 的 CPU reference；本次只核对身份类型/条目数，不声明全部张量通过当前 source 绑定 |
| `build/fixed-t512-task8-reference/identity.json` | 同 CPU scope，23 tensors | 历史不完整中间 reference；不能冒充完整 40 tensors |
| `build/fixed-p1-replica-20261215-formal-full` | `verify_bundle.py` 实际 PASS；identity commit `9bfd71c9073678c23c8b47422ffba3dbc7bec99f` | 旧 short/long 正式采集包结构完整；不是 R7 当前候选验收 |

17 个节点名称以 `compare_fixed_t512.CANONICAL_TENSORS` 为准：rms1、q、k、v、q_rope、k_out、qk、attention_probs、av、o、residual1、rms2、gate、up、silu_product、down、hidden_out。其 prefill/next shape、encoding 和 layout 不相同；最终 hidden/K/V 六项还应独立检查。`compare_fixed_t512.py` 明确为 CPU exact-code gate，不能改标签变成 QNN gate。`locate_qnn_divergence.py` 会编译 host reference，本次未运行；`compare_qnn_outputs.py` 是报告工具，不是验收裁决器。

检查范围包含本仓库 artifacts/build 的文件清单、上述 tar 成员/metadata 和相邻 `QCS8550_Decoder_Quant`、`QCS8550_evidence`、`QCS8550_Qwen_E2E` 的候选文件清单；相邻 T512 route-investigation qnn-before/qnn-after capture 仅发现最终 hidden/k/v、past KV、cos/sin。这里的“未找到”不是全磁盘不存在证明。

## 6. 实际验证与主线可执行命令

以下 shell 命令从 WSL 仓库根执行。PowerShell 入口为 `wsl -d Ubuntu-20.04`，随后 `cd /home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block`。本次已执行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest common.unit.test_stack_audit
python3 tools/common/stack_audit.py build/project-producer-20261218/copy4/disassembly.txt
python3 tools/common/stack_audit.py build/project-producer-20261218/copy4/disassembly.txt fixed_worker_main 4096
python3 tools/common/stack_audit.py build/t512-r7-memtrace-20261218/disassembly.txt
python3 tools/common/stack_audit.py build/t512-r7-memtrace-20261218/disassembly.txt fixed_worker_main 4096 --require-external-budgets
PYTHONDONTWRITEBYTECODE=1 python3 tools/common/verify_bundle.py build/fixed-p1-replica-20261215-formal-full
PYTHONDONTWRITEBYTECODE=1 python3 tools/fixed/qnn_evidence.py verify artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz
PYTHONDONTWRITEBYTECODE=1 python3 tools/fixed/qnn_evidence.py verify artifacts/qnn-evidence/qnn-0.3c-boundaries.tar.gz
```

结果：16 tests PASS；前三次静态审计退出 0 且总体 UNVERIFIED；worker 严格审计有未知 externals，应退出 2（另经直接 subprocess 捕获确认）；旧 bundle 结构 PASS；两次 QNN 官方 verify 均退出 1，`unknown path in manifest`。本次没有运行会实际构建的 build contract shell 用例。新增测试覆盖未知非最深分支、预算改写最深链、边界相等/超限、预算兄弟调用取 max、PLT、零预算不虚报 PASS、非法预算、自递归、不可达代码、旧/新 CLI 退出码。

SDK 只读复查命令（PowerShell；库输入使用 Windows 路径）：

```powershell
& C:/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-nm.exe C:/Qualcomm/Hexagon_SDK/6.6.0.0/rtos/qurt/computev73/lib/pic/libqurt.a | Select-String 'qurt_sysenv_get_stack_profile|qurt_thread_context_get_stack'
```

### 主线恢复输入：NOT RUN，先修复并验证 manifest

以下命令使用全新目录；若目录已存在，应选新名字，不覆盖既有材料。`set -e` 防止验证/生成失败后继续。此处不安排构建，也不修改任何门线。

```bash
set -e
python3 tools/fixed/qnn_evidence.py verify artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz
python3 tools/fixed/prepare_fixed_inputs.py artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz build/r7-p104-fixed-inputs-20261218
mkdir build/r7-p104-hidden-inputs-20261218
cp build/device-inputs/hidden_short.f32 build/r7-p104-hidden-inputs-20261218/
cp build/t512-route-investigation-20261211/dynamic-inputs/hidden_long.f32 build/r7-p104-hidden-inputs-20261218/
sha256sum build/r7-p104-hidden-inputs-20261218/* build/r7-p104-fixed-inputs-20261218/*
```

逐一对照第 4 节及修复后的 manifest；不能仅因 runner 能读文件就认为输入合格，`run_device.py` 校验 host/skel 身份但不会替这里完成 manifest 输入验收。

### 主线设备 job 与裁决：NOT RUN，条件命令

`R7_BUILD` 必须由主线指定为其冻结修改后实际构建目录，`R7_TRANSPORT` 是实际明确选择的 transport；不假定仍为 1。在本次任务中不要执行这些命令。主线准备好设备与构建后可执行：

```bash
: "${R7_BUILD:?set verified build directory}"
: "${R7_TRANSPORT:?set selected transport ID}"
python3 tools/common/run_device.py --transport "$R7_TRANSPORT" --build "$R7_BUILD" --inputs build/r7-p104-hidden-inputs-20261218 --fixed-inputs build/r7-p104-fixed-inputs-20261218 --output build/r7-p104-decode-20261218 --mode formal --scenes short long
python3 tools/common/verify_bundle.py build/r7-p104-decode-20261218
python3 tools/common/summarize.py build/r7-p104-decode-20261218 artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz build/r7-p104-decode-summary-20261218
python3 tools/common/evidence.py pack build/r7-p104-decode-20261218 build/r7-p104-decode-summary-20261218 build/r7-p104-decode-evidence-20261218.tar.gz
python3 tools/common/evidence.py verify build/r7-p104-decode-evidence-20261218.tar.gz artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz
```

采集协议为 warmup=1、samples=5；short 位置 0..511，long 3968..4095（3968 行 prefix）。`src/fixed/host/fixed.c` 每 rep 的 short truncate(0)、long write_kv 和最终 KV read 属于该流程；它不等于完整异常/并发/reset/truncate 边界矩阵，后者仍需主线服务回归及真机计划。

**正式裁决的额外阻塞**：`summarize.check_build()` fixed 路线只允许 `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` 这一组 decoder 开关，并逐源码比对 `source_commit` 中内容。T512/COPY4/profile/runtime-diagnostics 或 dirty candidate 不符合现有正式构建门；即使采集/数值通过，也不能把完整 acceptance 标 PASS。未获授权不能提交来消除此限制，更不能放宽门线。本次无提交。主线应分别报告诊断数据、候选数值/状态回归和正式默认-route 验收，明确哪些门仍 BLOCKED。

真实 17 节点 HTP dump 还需要受支持的设备采集方案、graph/SDK/build/input 身份、逐节点 shape/encoding/layout 与成员哈希登记；现有 CPU comparator 或 emulator archive 无法补齐此项。主线新增 runtime snapshot 同样只能证明实际记录的值，base/size、请求 corner、瞬时时钟和 stack high-water 必须分别命名，不把其中一个当作另一个。

## 7. 主线补充与 FastRPC 生命周期边界

主线补充：已由 `before-source.tar.gz` 确认 `STACK=8192` 为既有分配。本 sidecar 已直接核对当前源码值，但未独立重验该 tar 的来源/哈希；历史归属按主线提供的证据记录，不再视作本轮新增栈调整。第 2 节的 4096 仍仅是冻结审计限额。

**OBSERVED**：本机 `build/project-producer-20261218/copy4/qcs_decoder_block_stub.c:294` 的 `qcs_decoder_block_close(h)` 直接返回 `remote_handle64_close(h)`，不是普通业务方法的 `_stub_method` 调用。本机 SDK `incs/remote.h:1397–1402` 仅描述 closes the remote handle，没有 DSP 返回 BUSY 后保留 handle、允许重试、等待在途调用或避免 skel 卸载的保证。`docs/doxygen/remote/remote_8h.html:2527–2542` 的 `remote_handle64_close` 文档体为空；同页普通 close 也只有上述简述。

`remote.h:1460,1474` 的 `AEE_EBUSY` 注释属于异步 job 状态/释放接口，不能挪用为 close 契约。`remote.h:548–560` 讨论远端调用不返回时 process-kill 后重建 session 前的 handle/shared-object 清理，既不保证正常 close 的重试语义，也不是本次建议执行的恢复操作。

**UNKNOWN / UNVERIFIED**：raw RPC close 与在途调用、远端 libunload 的并发顺序及失败后 handle 是否仍有效。主线报告的 service registry 防 UAF、cleanup failure 时保留对象，只能按已覆盖的服务/测试边界报告；mock 测试不能证明 FastRPC runtime 不会卸载仍被执行的代码，不能据此称正式 P1 已关闭。需要目标 runtime/固件契约或受控集成证据；在取得前，应由主线明确 host 所有权和调用串行化要求，禁止把“对象仍保留”推导为“远端 handle 一定可重试”。本 sidecar 未改任何生命周期实现，未运行设备验证。
