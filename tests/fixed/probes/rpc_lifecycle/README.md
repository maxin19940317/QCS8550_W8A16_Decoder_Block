# FastRPC 同会话生命周期 host 探针

这是独立 Android pthread 客户端，复用主线提供的已构建 fixed T512 skel / QAIC stub，不编译或修改任何生产 DSP/host 源码，不执行 adb。真实设备由主线安排。

当前版本要求 fixed-only `release(rout status)` 接口，由主线 `QCS_DECODER_FIXED_SESSION` QAIC 定义生成。最终清理为 **所有线程 join 完成 → ordinary release RPC → 仅 rc=0 且 status=0 时 raw close**。release transport/业务错误均保留为 FAIL，不自动重试，不调用 raw close；错误时保留远端 handle 供诊断，不声称进程退出后的资源一定已释放。可选的并发 release 覆盖本版 NOT RUN，不新增第五个竞争场景。

## 覆盖与判定

先用注册输入完成一次串行 T512，保存 `baseline.hidden_out.u16`、`baseline.k.u16`、`baseline.v.u16`。随后依次启动同一 handle 的 T512 run，与以下调用竞争：

| 竞争调用 | BUSY 观察 | 主调用完成后的串行重试 |
| --- | --- | --- |
| truncate(0) | rc 必须为 `AEE_EITEMBUSY`，客户端 status sentinel 不变 | truncate(0) 成功，再完整 run |
| read_kv(512) | 同上；两个 public 输出缓冲区 sentinel 不变，wire 变化独立记录 | read_kv(512) 成功且逐字节等于基线 |
| write_kv(1) | 同上；客户端 status sentinel 不变；输入为基线第一行 KV | write_kv(1) 成功，read_kv(1) 检查长度/内容，再 reset |
| 第二次 run(0,512) | 同上；public y 和完整 response sentinel 不变，wire 变化独立记录 | reset 后重复相同 run，要求正常完成 |

load、串行基线、主 run、成功重试和 close 均保持在 owner 主线程；第二个 pthread 执行竞争调用。通过 C11 atomic 等待主线程已进入调用，再延迟 2 ms 发出竞争。**这个时间窗不证明 DSP overlap；只有实际返回 BUSY 才证明命中互斥门。** 每项最多 4 次尝试，未见 BUSY 则 UNVERIFIED，不能因为 FastRPC 将调用串行化而误报 PASS。一次成功覆盖后不再重复该项。未命中 BUSY 时，未改变输出的 owner-mismatch BADSTATE 只表示错过竞争窗口，不计为 BUSY 覆盖；任何主 run 的非成功仍是 FAIL。

另加独立 idle 跨线程 run：主线程先 reset(0)，由第二线程提交完整合法 T512 请求，要求返回 BADSTATE，y/response sentinel 不变；随后主线程不再 reset，直接执行 expected=0 的完整 run 并比较 hidden/K/V，验证拒绝没有推进 KV。这个测试要求主线 owner guard，不能在旧无 guard 的 HMX skel 上尝试。

竞争 read_kv 使用两个独立 wire 缓冲区，仅 raw transport rc=0 时复制到 public K/V。竞争 run（包括 idle 跨线程 run）使用独立 wire y/response，仅 transport=0 且 magic/version/status/backend/workers/length 全部通过时一起提交 public y/response。主 run 仍使用原路径，任何主调用错误继续 FAIL；其成功和完整 KV 对照不因 staging 放宽。

`events.tsv` 的 `outputs_unchanged` 对上述两类调用明确指 public sentinel；新增 `wire_changed` 记录 raw rout 缓冲区是否偏离初始化值，`public_committed` 记录是否执行了 staged 提交。错误时 `wire_changed=1, outputs_unchanged=1, public_committed=0` 是已记录的 wire 改写与正确客户端事务性，不是服务“没有写 wire”的证明。scalar truncate/write status 尚未独立 staging，仍直接检查客户端可见 status；它们的 `public_committed=0` 不表示 scalar 响应无效，该列仅用于 staged read/run。read 没有 response envelope，其成功边界是 transport rc=0。

所有已创建线程都先 `pthread_join`，之后才读 KV、复用/释放缓冲区或 close。捕获 BUSY 后，主 run 必须成功且 response magic/version/status/backend/workers/length 全部有效；read_kv(512) 必须成功，hidden/K/V 必须逐字节等于串行基线。随后执行该项成功重试及完整 run，再独立保存和比较三种输出。额外 KV 推进会导致 read_kv 的长度契约失败。

退出 0：四项均捕获 BUSY、客户端输出不变、主调用完成、KV/输出一致、串行重试、idle 跨线程拒绝/owner 恢复及串行 close 全部通过。退出 1：明确错误或 I/O/分配/close 失败。退出 2：至少一项没有捕获 BUSY，覆盖 UNVERIFIED。这不是正式模型数值门或生产 P1 closure；字节相等只相对于该设备的串行基线，独立 CPU 比较需主线另做。

错误编码依据本机 SDK `incs/stddef/AEEStdErr.h:37–41,61,88`：`__hexagon__` 下 `AEE_EOFFSET=0x80000400`，其他目标 offset=0；BADSTATE=`offset+0x0d`，ITEMBUSY=`offset+0x20`。`rpc_errors.h` 只精确匹配本地码及此 DSP 编码，不截断高位。`0x80000420` 可识别为 ITEMBUSY；`0x8000040d` 只在明确设计的 idle/未命中竞争的非 owner 调用里作为拒绝，主 run 或 close 返回它仍 FAIL；`0x90000420` 等相同低位未知码仍是错误。raw signed、hex 和分类均写入事件日志。

调用次数有限，但底层同步 RPC 或 join 挂起没有被伪装为有时间上界。没有 cancel、detach、并发 close 或“超时后 free”；若目标卡住，主线按其独立进程/设备恢复流程处理。join 异常时进程直接退出，不执行 close/free 活跃客户端状态；这种路径是 FAIL，不是可恢复或已证明安全。

## 构建与身份

WSL 仓库根目录执行，两个位置参数分别为主线构建目录和全新探针输出目录：

```bash
bash tests/fixed/probes/rpc_lifecycle/build.sh "$R7_BUILD" build/r7-rpc-lifecycle-host-20261218 --check-only
bash tests/fixed/probes/rpc_lifecycle/build.sh "$R7_BUILD" build/r7-rpc-lifecycle-host-20261218
```

脚本使用 SDK 6.6.0.0 的 NDK r25c `clang.exe`，目标 `aarch64-linux-android26`、C11、pthread；仅编译 `main.c` 与已有 `qcs_decoder_block_stub.c` 并链接 SDK `libcdsprpc.so`。不会调用 `scripts/build.sh`、QAIC、Hexagon compiler 或设备程序。

要求：

- build identity 为 fixed route，host/DSP 的 `-DDECODER_BLOCK_*` 集合一致并包含 fixed route + T512；完整继承其中 host defines，支持 profile/runtime diagnostics 的响应布局。dump diagnostic-stop 变体被拒绝。
- host/skel/stub 实际 SHA-256 匹配主线 build identity；当前 `decoder_block.h`、IDL 和 `service_fixed.c` 匹配该身份。脚本不要求提交，不把 dirty 构建伪装为正式提交验收。
- 实际 QAIC header 与 stub 都必须含 `qcs_decoder_block_release`。旧生成接口被拒绝，不在真实编译里补声明或使用 fake header 绕过；本地 mock 的 `fake_include/qcs_decoder_block.h` 有显式 test-only 宏保护，仅 `test_probe.py` 使用。
- 默认三份输入来自 `build/device-inputs/`；分别匹配 manifest 中 `fixed/fixed_weights.bin`、`source/fixed-t512-profile-20261215.bin`、`hidden_short.f32` 的哈希。可显式 `--inputs DIR`，但不能跳过哈希。
- 输入预检仅核验所需三项，不能替代全量 `qnn_evidence.py` 的链验证；其他 manifest 命名空间问题不会被宣称已修复。
- 输出目录必须是 `build/` 下新目录，失败保留现场，不覆盖、清理或复用已有输出。

生成 `rpc_lifecycle_probe`、`commands.json`、`source-build-identity.txt`、`inputs.sha256`、`deployment.sha256`、`probe-identity.json`。另在 `source/` 保存与本次哈希匹配的 main、rpc_errors 和两个构建脚本源码快照，避免后续编辑丢失探针原始来源。identity 记录 compiler、client library、生成 header/stub、skel、ABI header、IDL/service、探针源码和 manifest 的哈希；编译前后检查这些依赖未变。生成 header 在旧 build identity 中没有独立行，因此在 probe identity 中额外固定其当前字节，不能将其称为旧 identity 已覆盖项。

## 主线手动部署与运行

本 sidecar 不部署。主线应将以下文件放到同一全新设备目录：探针、其 `deployment.sha256`、指定主线构建的 skel，以及三份已登记输入。先核对 `probe-identity.json` 与主线构建，保留全部构建身份；不能用另一个同名 skel。

设备目录内的手动命令（由主线在选定设备执行）：

```sh
sha256sum -c deployment.sha256 && ADSP_LIBRARY_PATH="$PWD" ./rpc_lifecycle_probe . results >probe.stdout.txt 2>probe.stderr.txt
rc=$?
echo "RPC_LIFECYCLE_EXIT=$rc"
```

`results` 必须不存在。实际运行前需要 executable 权限、可用 vendor FastRPC client library 和主线授权的 unsigned CDSP 配置；探针采用现有 host 的 `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)` + `qcs_decoder_block_URI CDSP_DOMAIN`。不投票、不修改频率。skel 自身的性能配置来自主线构建。

保存/取回完整 `results/`、stdout/stderr、退出码、设备与固件身份及 deployment 核对输出。成功覆盖时共 30 个 U16 文件：baseline、四组 `.concurrent` / `.retry` 以及 `idle_owner.retry`，各 hidden/K/V。hidden shape `[512,896]`，K/V 按 fixed read_kv 的 `[512,128]`（row-major `[token,kv_head,head_dim]`），小端 U16；编码由绑定的 fixed profile 决定，不是 float。失败时已经写出的 mismatch 张量保留，不清理。

`events.tsv` 记录每次竞争的 host 时间、双方 rc、sentinel 判定和 BUSY 是否观察到，最后记录整体状态。时间是 host wall 边界，不是硬件利用率/延迟 benchmark。完整 response bytes 由启动日志打印。输出不是 `compare_fixed_t512.py` 预期的 40 张量身份目录，不能直接冒充该工具的完整 gate；主线可用匹配输入/profile 的 CPU final tensors 比较这三类已提交结果。

## SDK close 限制

已检查的 QAIC stub `qcs_decoder_block_close` 直接调用 `remote_handle64_close`。SDK `incs/remote.h:1397–1402` 仅描述关闭 remote handle；Doxygen 未补充 BUSY 后重试、等待在途调用或不卸载 skel 的保证。生成 header 有“最后 handle 关闭时释放 session 资源”的通用注释，也不提供并发关闭保证。

因此本探针**不测试重叠 raw close**，只在所有线程 join、RPC 完成后串行 release 一次；只有 release transport 和业务 status 都成功才串行 raw close 一次。release 失败时日志明确 `SKIPPED_RELEASE_FAILED`，不退回旧 close 路径；raw close 非零立即判 FAIL，不再次调用未知有效性的 handle。新 ordinary release 是主线提供的资源清理协议，不是 SDK 对 raw close 可重试的保证。主线的 registry/cleanup mock 测试不能单独推出真实 runtime 的 libunload 安全，P1 相关结论仍受此 UNKNOWN 限制。

## 本次本地验证

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/fixed/probes/rpc_lifecycle/test_probe.py
bash -n tests/fixed/probes/rpc_lifecycle/build.sh
```

PASS：23 项测试。fake RPC 用 GCC/pthread 构建，仅编译本目录两个 C 文件，使用 SDK 类型及显式 test-only 接口声明；覆盖四项 BUSY、wire 篡改且 public 不提交、BUSY 时伪造有效信封不提交、transport 成功但无效信封仍 FAIL/不提交、真实 KV 差异仍 FAIL/保留数据、串行化无 BUSY 返回 2、串行 close 失败、禁止覆盖输出、ABI/stub/输入/flags 身份拒绝、本地/DSP 编码、未知高位拒绝、idle owner 拒绝及原始主 run BADSTATE 保持 FAIL。新增 release transport 失败（即使 status=0）和业务失败均不 raw close、旧 header/stub 无 release 被拒绝。fake raw close 在没有成功 release 或不在 owner 时直接 abort，防止测试漏掉清理顺序。fake acquire 优先检查 busy，再检查 owner。临时文件仅位于新建的 `build/rpc-*-test-*` 目录，并由测试清理自身目录。没有编译生产源码或调用真实 RPC。

旧 `build/project-producer-20261218/copy4` 的 `--check-only` 实测拒绝：`current source differs from build: src/common/decoder_block.h`，退出 1，未创建输出目录。主线提供 owner 构建后，以下 host-only NDK 构建实际 PASS：

```bash
PYTHONDONTWRITEBYTECODE=1 bash tests/fixed/probes/rpc_lifecycle/build.sh build/r7-execution-20261218/final-runtime build/r7-execution-20261218/rpc-probe-final-runtime
```

最新 release-aware host SHA-256：`8f64790cf1eb99aa7fe6bae005dc08ea6af0141c302af15b973e7e5b2265358d`；绑定 final-runtime skel：`45e757ec2acb386745536d084270589c4ab9a8e0c6bc1b6224e4ad8be68f85c4`。完整身份、源码快照及输入见同目录 `probe-identity.json` / `source/` / `deployment.sha256`。新版设备执行和 CPU 数值验证在 sidecar 交付时 **NOT RUN**，由主线协调；不能据 mock 或 host 编译 PASS 宣称真实 FastRPC 验收完成。

历史 staged host `5d0bf2b9804e51a0970d100222bd9df7059f67c67f947ac3380f4bb2d6931340` 仍在 `rpc-probe-owner-staged/`，绑定旧 owner skel `7383453e65e36ff63385a92d6e526928e5c1999d677fd66144a75918a9f0bd83`，不含新 release 清理。更早 owner host `b7874bcfab47a8fe62d46d41150e091415c6b59aa87f1a99865fbe87a95614da` 仍在 `rpc-probe-owner/`；全部未覆盖，不要交叉混用旧清单与新 skel。

## 首次设备失败的调查记录

主线提供 `build/r7-execution-20261218/rpc-device/{console.log,raw/events.tsv,logcat.txt}`。sidecar 只读，未覆盖。以下是原始失败拓扑，不是新版 owner-main 拓扑的结果。

1. baseline serial run 成功，部署五项哈希核对均 OK；load 在主线程，旧探针把 primary run 移到新 pthread。
2. contender truncate 返回 `-2147482592 = 0x80000420`，客户端 status sentinel 未变；旧探针与本地 32 直接比较，错误标为 `UNVERIFIED_NO_BUSY`。这是 probe 分类缺陷，本次修复。
3. logcat 3401–3424 行记录 CDSP user PD precise exception，线程 `fr/7/2822`；PC `0x20017608`、LR `0x20012024`、SP `0xF40B88`、Bad VA `0x200C0000`、error `0x1801`。未擅自解码该异常字段。
4. skel load base 为 `0x20000000`，对应 ELF offset `0x17608`；v3 反汇编该 packet 为 `jumpr r31` 与 `mxclracc`，符号 `hexkl_micro_hmx_acc_clear_int32`。调用链包括 `fixed_prefill_hmx_project_blocks_stream`、`fixed_prefill_run`、`fixed_block_run`、`qcs_decoder_block_run`。
5. PD crash 之后，primary run 返回 `-2147482611 = 0x8000040d`，随后 serial close 同码失败。原探针先 join primary，再走 `done`、串行 close 一次，最后释放客户端缓冲区；没有在途 raw close。符号化栈中 shell 的 `remote_handle_close+0x3674` 不能单凭符号近邻认定业务 close 被提前调用。

**OBSERVED 源码/SDK**：`fixed_prefill.c:247–248` 在 create/load 路径获取 HMX lock，destroy 路径 171 行 unlock；`fixed_prefill_hmx.c:974–991` 包装 `HAP_compute_res_hmx_lock/unlock`。这两个文件实算均与失败 `baseline-v3/build-identity.txt` 匹配。SDK `HAP_compute_res.h:1546–1554` 要求由实际执行 HMX 的同一软件线程持有 lock，1577–1581 行要求同线程 unlock。

**DERIVED**：load 线程持久持有 HMX lock，而旧 primary pthread 对应的新 RPC worker 执行 HMX，与 SDK 线程契约不符，是与实际 fault packet 一致的原因解释。**UNKNOWN**：本次没有独立固件内部状态/异常详细解码证据，不把它扩大为所有 BADSTATE 的通用原因。close BADSTATE 是 PD crash 后的现象，不能用来证明 close 导致 crash。新版改变探针线程拓扑并验证主线 guard，没有修改生产 HMX 或 service 代码。

原日志本地 SHA-256（不替代正式 manifest 登记）：

- `console.log`：`803ea9daf14c67de8e93d87b56c057864877a8a5700b7a07985bbc3515e23f14`
- `raw/events.tsv`：`4df72d5f5cb3ffdf9d62018646809824ce11fad13dcbad1ba99ef7071cdc6a2d`
- `logcat.txt`：`69ee14b22492ce08b24f7973c5e0424a1e8f7ee5f60097b7c4cc59756334483d`

旧 `rpc-probe/` 的 executable、对象文件、commands 和 identity 仍保留。旧源码未在编辑前独立复制；旧 identity 保留其哈希，但不能把当前源码或未来重建件称为原始源码快照。本次没有覆盖原始失败材料。即使重新分类了 contender BUSY，该次设备运行依然是 **FAIL**。

## Owner 拓扑下第二次失败与 staging 修正

主线提供的 `rpc-device-owner/console.log` / `raw/events.tsv` 显示：truncate BUSY 检查通过；read_kv 的 primary rc=0、contender=`0x80000420`，但传给 raw RPC 的两个输出缓冲区至少一个被改写，`outputs_unchanged=0`，探针 FAIL；serial close=0。主线报告这次没有 HMX fatal。该日志不能证明服务在 BUSY 路径写了模型/KV，能证明的是 **raw rout 客户端缓冲区不具备失败不变保证**。

本次只修正探针客户端事务边界，采用私有 wire staging，与现有 batch-call 的 transport/envelope 提交原则一致；主线另行维护生产 `fixed_call.h`，sidecar 未改生产代码。必须区分旧 raw-buffer 判据与新 public-buffer 判据：旧运行仍为 **FAIL**，不能用新代码重解释成 PASS；还需要新版真实运行的四项 BUSY、主调用/27 份核心输出、idle 拒绝及额外 3 份 owner 输出验证。

原 owner 日志未改写，本地 SHA-256：

- `console.log`：`833d3a77effc8646f1c5d94fb0504169974e5cff2337cbc2dcd21df4f99bbe43`
- `raw/events.tsv`：`856235b0441b3686d97c27c8f7cd8893ef40ad28f57efadab30f5079e100d89f`
