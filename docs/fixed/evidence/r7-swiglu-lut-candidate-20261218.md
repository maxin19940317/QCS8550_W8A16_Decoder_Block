# R7-P2-02：SwiGLU 精确 LUT8 隔离候选

状态：候选实现，不作生产提升。设备性能 **NOT RUN**；是否保留由 main 的独立、无诊断 ABBA 决定。完整 65536 项 U16 LUT（131072 B）不变，无近似、无阈值调整、无 VTCM 驻留假设。

## 范围与接口

仅修改 `src/fixed/dsp/fixed_prefill_kernels.c` 的 SwiGLU 区域，新增本报告及三个专用测试文件：

- `tests/fixed/unit/test_swiglu_lut8.c`
- `tests/fixed/unit/test_swiglu_lut_profile.c`
- `tests/fixed/unit/test_swiglu_lut8.sh`

未编辑构建脚本、共享头文件、RMS 文件或 artifacts manifest；未运行 adb、设备命令、完整构建、提交或推送。仓库原有其他改动保留。

候选宏 `DECODER_BLOCK_FIXED_T512_SWIGLU_LUT8` 默认关闭，依赖：

```
DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER
DECODER_BLOCK_FIXED_T512_SWIGLU_HVX
DECODER_BLOCK_FIXED_T512_SWIGLU_OPT
```

不能与 `FIXED_PREFILL_SWIGLU_STATS`、`FIXED_PREFILL_ROPE_STATS`、`FIXED_PREFILL_MUTATION` 同开，源码有编译期检查。实际向量路径还要求 `__hexagon__`、`__HVX__` 和非零 multiplier。main 负责加入显式构建白名单及依赖检查。Host 的公共入口仍是原标量实现；测试直接调用私有 helper，避免将 Host 标量通过误称为 HVX 验证。

可选诊断宏 `DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE` 与上述依赖、禁用项相同，可以不启用 LUT8，用于 control。无共享头文件修改，需要 main 提供以下外部符号；不提供时诊断目标链接失败，不静默丢弃数据：

```c
uint64_t fixed_prefill_swiglu_lut_now(void);
void fixed_prefill_swiglu_lut_record(uint64_t lookup, uint64_t math,
    uint64_t fallback, uint64_t samples, uint64_t rejected_blocks);
```

`now` 应提供廉价单调时钟；单位由 main 明确标注，不能自动称 cycles。`record` 应写入调用线程/worker 私有累加器，join 后汇总；不得重入 kernel、修改输入、逐采样打印或动态分配。正式 ABBA 必须关闭诊断宏。

main 已确认集成方案：hook 放在 `fixed_project.c`，同步 `prefill_rows` dispatch 前初始化 thread IDs；service run 在 `profile_owner` 下 reset/copy，单独输出 `swiglu.tsv`。构建层额外要求 `PARALLEL_ROWS + SWIGLU_PARALLEL + --profile`，上述宏均使用 `DECODER_BLOCK_FIXED_T512_` 前缀。此额外约束由 main 实现；本专用单线程 simulator hook 测试不需要 worker pool。kernel 接口不再改动。

## 事实、假设与数值契约

**OBSERVED**：R7 review P2-02 指向已有 4 项展开查表及完整 HVX 乘法。实现前检查了历史 `build/t512-swiglu-opt-candidate-20261218/disassembly.txt`：查表为标量 `memuh`，写回为 `memw`，后接 `vunpack`/向量乘法，不能称伪向量 kernel。历史设备数字在本实验中未重验，不作为新性能证据。

**OBSERVED**：本地 SDK 6.6.0.0、Hexagon Clang 19.0.07 的 `Tools/lib/clang/19/include/hvx_hexagon_protos.h` 提供 `Q6_vgather_ARMVh` 和 `Q6_vgather_ARMWw` 等接口。**UNKNOWN**：当前普通内存 LUT 的 gather 可访问性、驻留与完成约束未证明；因此未选择 gather，也不宣称其不受支持。

**HYPOTHESIS**：8 项独立读取增加编译器调度空间，可能降低索引读取依赖的停顿。此实验没有改变 LUT 大小或数据分布，不宣称 cache locality 已改善。无 histogram/硬件 cache counter 数据。

私有 helper 每次处理 64 lane，每轮读取 8 项，构造两个 U64 后 `memcpy` 到原有 128-byte 对齐 `silu_lanes`。只在完整 64-lane 块使用；没有预读下一块，没有扩大输入读取范围。所有索引均为 U16，范围 [0,65535]。打包移位为 unsigned 64-bit 的 16/32/48 位，不溢出；little-endian 下 lane 顺序与原查表逐项一致。Host 测试显式检查端序；目标是 v73 little-endian。

保留原有 sigmoid/SiLU 中间编码、`scale * (code + offset)`、乘法 binary64 fallback、Q32 multiplier、`abs(product) < 2^30`、边界误差 `abs(product) + 65536`、舍入与 U16 饱和。向量数学及 fallback 参数不变。无新 restrict、资源分配、表重排或 workspace；原尾部与入口失败检查保留。私有 helper 的目的地是独立局部数组；不扩展公共 API 的 alias 保证，公共入口的所有重叠组合未逐一验证。

## 诊断边界

每次调用内，块索引 0、64、128……被采样，即每 4096 元素一个 64-lane 块。每个采样块 3 次读时钟，有 fallback 时 4 次。非采样块仍有采样分支，因此低开销是设计目标，实际扰动 **UNVERIFIED**。

- lookup：查表循环及其入口之后至向量加载前。
- math：向量加载、Q32 运算、输出写回、guard 归约与 fallback 判定。
- fallback：采样块的两个冷 helper 调用及 flags 写回。
- samples/rejected_blocks：采样块数与其中有至少一个 guard 拒绝 lane 的块数；不是 fallback lane 数，也不是全量命中率。

累计值是互斥采样区间，包含时钟 hook/控制开销；不包含参数准备、尾部、multiplier=0 的标量路径或最后 record 调用。count<64 且 multiplier 非零时报告零采样；multiplier=0 时不调用 record。固定间隔可能存在采样偏差，不按 64 倍外推总耗时，不与独立 p50 相加。多 worker 的和不是完整调用 wall time。

## 编译、测试与反汇编

环境：WSL Ubuntu 20.04 GCC 9.4.0；本地 Windows Hexagon SDK 6.6.0.0 / Clang 19.0.07；模拟器报告 v73na_1，128-byte HVX。生成物都在 `build/r7-swiglu-lut8-isolated/`，不依赖外部模型、QNN dump 或设备输出。

实际隔离命令（仓库根目录，WSL Bash）：

```bash
bash tests/fixed/unit/test_swiglu_lut8.sh
bash tests/fixed/unit/test_swiglu_lut8.sh --profile-only
gcc -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections \
  -DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER \
  -DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX -DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT \
  -DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8 -Isrc/fixed/dsp \
  tests/fixed/unit/test_swiglu_lut8.c src/fixed/dsp/fixed_kernels.c \
  -Wl,--gc-sections -lm -o build/r7-swiglu-lut8-isolated/host-sanitize
build/r7-swiglu-lut8-isolated/host-sanitize
```

脚本保留 control/lut8 的 Host 和 V73 ELF、日志、反汇编；另跑 profile-control/profile-lut8。公共码值 reference 为原 `fixed_prefill_swiglu_codes` binary64 oracle，不由优化输出生成。目标测试使用 `-mv73 -mhvx -mhvx-length=128B -O2 -ffp-contract=off -fno-fast-math`。现有未使用 `rope_mul_hvx_32` 在隔离编译触发 `-Wunused-function`；仅目标测试用 `-Wno-unused-function`，其他 `-Wall -Wextra -Werror` 保留。

| 项目 | 状态 | 输出 / 覆盖 |
| --- | --- | --- |
| Host control + LUT8 | PASS | 各 1331374 product codes，mismatch=0 |
| Host ASan + UBSan LUT8 | PASS | 1331374 product codes，mismatch=0，无诊断 |
| V73 control + LUT8 | PASS | 各 1331374 product codes，mismatch=0 |
| LUT8 私有 helper | PASS | 顺序、逆序、奇数仿射排列，各遍历全部 65536 索引，共 196608 次 |
| V73 profile-control + profile-lut8 | PASS | 各 exact=8322，sampled_blocks=4，rejected_blocks=2，fake_clock=1 |
| 编译期依赖拒绝 | PASS | 缺 INTEGER/HVX/OPT 或带三种禁用 instrumentation，共 6 例；日志 `reject-0.log` 至 `reject-5.log` |
| 完整图 / 真实 QNN dump | NOT RUN | 用户限制本阶段仅隔离测试 |
| 设备性能 / ABBA / cache counters | NOT RUN | main 接管；不宣称提速 |

产品码覆盖包括 6 组编码、全索引配合变化 up、正负半值、饱和、product guard 邻界、multiplier=0、1..169 长度的所有尾部、生成 SiLU 表、NaN 参数、零长度、V73 非对齐拒绝及输出哨兵。并非穷举 2^32 个 gate/up 组合。诊断假时钟测试验证分段会计和非采样路径，不提供真实性能数据。

首次目标编译因上述已有 unused helper 告警失败，随后仅调整测试编译选项。一次早期脚本运行期间补充测试脚本，两个模拟器均输出 PASS，但 shell 后续读取位置失效，wrapper 退出 1；冻结脚本后重跑完整入口作为最终依据，不将该次 wrapper 称 PASS。

最终 `bash tests/fixed/unit/test_swiglu_lut8.sh` 返回 0；control 输出 `lookup_indices=0`，candidate 输出 `lookup_indices=196608`，各 `product_codes=1331374 mismatch=0`。专用 Host sanitizer 命令返回 0。依赖拒绝使用同一 Clang 的 `-mv73 -mhvx -mhvx-length=128B -fsyntax-only`，在四个候选宏基础上依次 `-U` 三个依赖或 `-D` 三个禁用宏，均检查诊断含 `SwiGLU LUT experiments require`。

独立编译真实 kernel 翻译单元（不包含测试 main）也检查了反汇编，PowerShell 命令：

```powershell
$toolbin = 'C:/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin'
foreach ($variant in @('control','lut8')) {
  $flags = @('-mv73','-mhvx','-mhvx-length=128B','-fPIC','-O2',
    '-ffp-contract=off','-fno-fast-math','-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER',
    '-DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX','-DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT')
  if ($variant -eq 'lut8') { $flags += '-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8' }
  & "$toolbin/hexagon-clang.exe" @flags -c src/fixed/dsp/fixed_prefill_kernels.c -o "build/r7-swiglu-lut8-isolated/$variant.kernel.o"
  & "$toolbin/hexagon-llvm-objdump.exe" -d "build/r7-swiglu-lut8-isolated/$variant.kernel.o" > "build/r7-swiglu-lut8-isolated/$variant.kernel.disasm"
}
```

**OBSERVED**：真实 TU 的 candidate 查表循环是 `loop0(...,#0x8)`，control 是 `#0x10`。但 U64 memcpy 被拆为每轮 8 个 `memh`，没有实现预期双字写回；当前隔离 control 也是 halfword stores，不能将历史 memw 与当前隔离对象直接当作同条件性能对比。两者函数入口均 `allocframe(#0xa00)`（2560 B），另有栈对齐，不是完整调用栈上界；原有向量 spill 仍存在。lookup 循环无新增调用。完整生产 flag 组合的寄存器分配、栈与链接镜像仍由 main 验证。

## 冻结与交接

kernel 冻结时 SHA-256：`3c582dc13c1afdeb7d4d94da8c07ea388282edaa6edd51a360747a700f3a11b0`。此身份只绑定本次共享工作树的该文件，不代表仓库已提交或整库冻结。

main 应将 LUT8 单因子与无 LUT8 control 做同条件 ABBA，保持原数值、投票、worker、shape 和全调用计时边界；无收益即 REJECT。诊断可用于后续定位，实际 hook 和 worker 汇总由 main 实现；本实验不对该并行集成作通过声明（**UNVERIFIED：main 独立验收**）。本候选无生产就绪声明，无 QNN bit-exact 或完整模型吞吐声明。
