# R7 Host TSan 环境闭环（2026-12-19）

## 结论

- **PASS / OBSERVED**：现有 Clang 9 的 TSan 在本机 WSL1 可运行；有意 race 被发现，无 race 对照通过。真实仓库源码快照的 projection pipeline 三种 chunk、session lifecycle 四种变体全部通过，无 TSan 报警。
- **BLOCKED / OBSERVED**：GCC 9 的直接 `-fsanitize=thread` 链接仍缺 `libtsan_preinit.o`。下载并解包完全匹配的开发包后仍相同；此结论不阻塞已经实际运行的 Clang 路径。
- **N/A**：性能、QNN bit-exact、模型质量；本次没有测量或修改数值算法。
- **NOT RUN**：设备、QuRT/HVX/HMX 硬件验证。未使用 adb，不代表目标平台线程、DMA 或 HMX 完成语义已获验证。

## 环境与身份

工作区为 `\\wsl.localhost\Ubuntu-20.04\home\maxin\Code\QNN\QCS8550_W8A16_Decoder_Block`。
以下日志路径均相对仓库根目录，统一前缀为 `build/r7-followup-tsan-20261219/`。

- 内核：`4.4.0-19041-Microsoft #5794-Microsoft Mon Apr 07 17:55:00 PST 2025`，x86_64，Ubuntu 20.04.6；`wsl -l -v` 仅列 Ubuntu-20.04，VERSION 1。
- GCC：`/usr/bin/x86_64-linux-gnu-gcc-9`，`9.4.0-1ubuntu1~20.04.2`。
- 实测编译器：`/usr/bin/clang-9` → `/usr/lib/llvm-9/bin/clang`，`9.0.1-12`。
- 实测静态 TSan runtime：`/usr/lib/llvm-9/lib/clang/9.0.1/lib/linux/libclang_rt.tsan-x86_64.a`。
- 编译器、链接器、runtime、QAIC 的 SHA-256：`toolchain-identity.txt`；二进制及 QAIC 生成物：`binaries-generated.sha256`。
- Git HEAD：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`。工作区已有大量未提交改动，HEAD 不是本次源码身份。
- 复制 `src/`、`tests/fixed/`、`contracts/fixed/` 及 `scripts/build.sh` 到 `snapshot/`；297 个源码/测试/契约文件记录于 `source-before.sha256`，复制前后清单一致，测试前后快照校验通过。
- 源码清单 SHA-256：`8e28fe7698e447860729c63c55f07467a5602d8679c2f3bb6dad9643333c87e5`。测试全部从快照编译，不读取并发变化的生产源码。

## 环境补齐的实际尝试

1. `apt-get download libgcc-9-dev=9.4.0-1ubuntu1~20.04.2 libtsan0=10.5.0-1ubuntu1~20.04` 下载成功，通过 `dpkg-deb -x` 仅解包到本任务 `runtime/`，没有全局安装或升级。
2. GCC 使用本地 `-B .../runtime/usr/lib/gcc/x86_64-linux-gnu/9/`，仍报 `/usr/bin/ld: cannot find libtsan_preinit.o: No such file or directory`，编译退出 1。系统 PATH 下重新列包确认匹配开发包本身没有该对象，不将其归咎于解包失败。
3. 一次登录 shell 的辅助列包命令命中了 `/home/maxin/bin/tar`，报 `FileNotFoundError: '-'`；随后以 `PATH=/usr/bin:/bin` 重做列包及解包，结果见 `health-retry.log`。该辅助命令错误不是最初缺对象的已证实原因。
4. Windows/Linux PATH 未找到 docker/podman；常规 Docker Desktop 可执行路径不存在，没有其他已安装 WSL 发行版。`vmcompute` 服务存在，但不能据此认定有可用容器。Clang 路径健康检查通过后不再扩展环境安装。

下载包 SHA-256：

| 包 | SHA-256 |
| --- | --- |
| libgcc-9-dev 9.4.0-1ubuntu1~20.04.2 | `f21b9daeefa0712b6c6f035face86f5ae9cef5079ae61570b84ebda0352db77e` |
| libtsan0 10.5.0-1ubuntu1~20.04 | `beb24444d608f14bb40c36c7e6c100e7fbdf5bff555d32563bd33c2779ebe91a` |

## 实际命令与结果

在仓库根目录 PowerShell 中实际执行：

```powershell
wsl -d Ubuntu-20.04 -- bash build/r7-followup-tsan-20261219/investigate.sh
wsl -d Ubuntu-20.04 -- bash build/r7-followup-tsan-20261219/health-retry.sh
wsl -d Ubuntu-20.04 -- bash build/r7-followup-tsan-20261219/run-repository.sh
wsl -d Ubuntu-20.04 -- bash build/r7-followup-tsan-20261219/verify.sh
```

前三个脚本是本次执行记录，调查脚本不以外层退出码判定通过；保留内部失败及其退出码。它们会创建固定输出目录，不能在原证据目录直接重复运行。复测应复制辅助脚本到全新目录并重建快照；`verify.sh` 可在现有目录重复校验。

完整展开编译命令见 `repository.log`，使用 `-O1 -g -Wall -Wextra -Werror -fsanitize=thread -fno-omit-frame-pointer -pthread`，不使用 suppression。运行设置 `TSAN_OPTIONS=halt_on_error=1:exitcode=66`，健康检查超时 30 秒、仓库测试超时 180 秒。

| 项目 | 结果 | 原始日志（上述统一前缀下） |
| --- | --- | --- |
| 故意无锁写同一变量 | PASS：报告 data race，退出 66 | `health-clang-9-race.log`、`gate-race.log` |
| mutex 保护同一计数 | PASS：value=20000，退出 0 | `health-clang-9-mutex.log`、`gate-mutex.log` |
| pipeline chunk 128/256/512 | PASS：各退出 0 | `pipeline-128.log`、`pipeline-256.log`、`pipeline-512.log` |
| lifecycle burst/corner/profile | PASS：各退出 0；blocks=15，votes=15，resets=24，destroys=24 | `lifecycle-burst.log`、`lifecycle-corner.log`、`lifecycle-profile.log` |
| lifecycle owner | PASS：退出 0；blocks=14，votes=14，resets=23，destroys=23 | `lifecycle-owner.log` |
| 快照、产物、归档校验 | PASS | `source-pretest-verify.log`、`source-posttest-verify.log`、`verification.log` |

其他完整记录：`investigation.log`、`health-retry.log`、`windows-environment.log`、`git-status-before.txt`、`git-status-after.txt`、`live-source-final-check.log`、`lifecycle-*-report.txt`。`evidence.sha256` 绑定初次归档日志、辅助脚本、清单和下载包；后加的校验脚本与本报告不在该清单中。

## 覆盖与限制

- 路线：fixed；未修改两条路线的任何生产代码、构建脚本、数值合同或 manifest，未提交。仅新增本任务 build 目录及本文档。
- Pipeline 使用现有 `test_fixed_prefill_pipeline.c` 与真实 `fixed_prefill*.c`、`fixed_project.c` 等源码。3 个 pthread consumer 与 producer 并发；rows={64,256}、outputs={128,896,4864}；大输出每组 4 次，小输出每组 1 次。每种 chunk 覆盖 18 次并发 shape trial，另含 producer/worker 故障重试、范围/容量、指针重写拒绝及不完整覆盖测试。
- 明确启用 `FIXED_PREFILL_HMX_FAKE`；虽然按现有测试带 `PROJ_HVX` 宏，实际为 x86_64 Host 分支，未执行 Hexagon HVX 指令。未启用 `FIXED_THREADS`，不能从 pthread 结果推导 QuRT worker 行为。
- 数值契约未变，沿用测试中的 prepared projection 逐字节比较；这不是完整模型或 QNN 数值验收。
- Lifecycle 编译真实 `service_fixed.c`，由 SDK 6.6.0.0 QAIC 从快照 IDL 生成头文件。`fixed_block` 与 HAP 电源接口为现有测试替身，宏中的 TURBO 只是测试请求值，没有改变真实频率或权限。
- Lifecycle 覆盖同 session 重叠 run/close/release/truncate/read/write、独立 session 操作、stale handle、失败重试、busy destroy、资源释放顺序；owner 变体覆盖跨线程拒绝，profile 变体覆盖其全局守卫。不是完整 loaded HMX 多 session 硬件仲裁验证。
- **UNKNOWN**：未执行调度交错中的潜在竞争。TSan 无报警仅说明此次执行未观察到竞争，不是无竞争证明。
- **UNVERIFIED**：GCC 缺失对象的更深层打包/工具链原因；不改系统 GCC specs、不人工伪造 preinit 对象。现有仓库 shell 仍硬编码 GCC，本次未修改该入口；通过独立 Clang 测试入口闭环。

## 长期入口整合与复测

新增独立入口 `tests/fixed/integration/test_fixed_tsan.sh` 与
`test_fixed_tsan_health.c`，保留现有 GCC 默认脚本。入口默认使用
`/usr/bin/clang-9`；`TSAN_CC` 可以显式指定单个 Clang 兼容编译器路径（不接受拼接编译选项），
替代编译器仍必须通过相同健康检查。SDK 默认为本报告路径，也可用 `HEXAGON_SDK_ROOT` 指定。

```bash
bash tests/fixed/integration/test_fixed_tsan.sh
# 显式指定时，TSAN_OUT 必须不存在，其父目录必须已存在：
TSAN_CC=/usr/bin/clang-9 TSAN_OUT=build/my-new-tsan-run \
  bash tests/fixed/integration/test_fixed_tsan.sh
```

默认每次创建 `build/fixed-tsan.XXXXXX`，不清理输出。显式输出目录以 `mkdir` 原子创建，
拒绝已有目录、文件、符号链接和空路径。每次保存最新 `src/` 与 `tests/fixed/` 快照，
复制前后及测试结束后核验 SHA-256；全部仓库测试从快照编译。
缺工具、编译失败、运行失败或超时均非零退出，不隐式跳过；固定覆盖调用者的 `TSAN_OPTIONS`，
不使用 suppression。故意 race 必须同时满足退出 66 和 data-race 报告；mutex 必须退出 0、
计数 20000 且没有 sanitizer 报警，才允许进入仓库测试。

实际复测命令（PowerShell）：

```powershell
wsl -d Ubuntu-20.04 -- bash tests/fixed/integration/test_fixed_tsan.sh
```

**PASS / OBSERVED**：2026-12-19 01:59:40 UTC 启动，入口最终退出 0，输出
`FIXED_HOST_TSAN PASS (Host only; HMX/HAP test doubles)`。
健康检查及 pipeline 128/256/512、lifecycle burst/corner/owner/profile 全部通过。
本次完整日志、命令、源码哈希及二进制位于 `build/fixed-tsan.sLiG6j/`：

- `commands.log`：展开后的实际编译及运行命令；`exit-status.txt`：最终退出码 0。
- `health-race.log`、`health-mutex.log`、`pipeline-*.log`、`lifecycle-*.log`：各测试原始输出。
- `source-before.sha256`、`source-after.sha256`、`source-*-verify.log`、`snapshot/`：源码身份与校验。
- `toolchain.sha256`、`binaries-generated.sha256`、`evidence.sha256`：工具链、产物和稳定测试日志的校验清单。

新增 `tests/fixed/unit/test_fixed_tsan_entry.py`，使用临时 fake compiler 检查入口失败门禁，
不将这些 fake 测试算作 TSan 实测。实际命令：

```bash
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover \
  -s tests/fixed/unit -p test_fixed_tsan_entry.py -v
```

**PASS**：5/5，日志 `build/fixed-tsan.sLiG6j/entry-regression.log`。
覆盖已有目录内容保留、缺编译器、race 未检测、启动错误退出 66 但无 race 报告、mutex 失败阻断仓库测试。
回归测试在其自建 `build/tsan-entry-test.*` 临时目录运行，结束仅删除自身临时数据。
此回归文件在真实 TSan 执行后新增，不包含在该次源码快照中；生产源码、入口和 health fixture 均以实际快照为准。
本轮未修改生产代码、`scripts/build.sh`、已有 GCC 测试脚本、合同或 manifest；未提交。
Host/HMX/HAP 结论边界与上节一致，性能 **N/A**，设备测试 **NOT RUN**。
