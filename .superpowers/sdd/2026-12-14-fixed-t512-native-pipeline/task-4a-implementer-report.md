# Task 4A 实施报告

## 范围

基线为 `2aca064065975139f80c3081c1ea6229a467e8f1`。本次只实现并验证 fixed T512 HMX 投影 core 与 fixed SwiGLU HVX：

- `src/fixed/dsp/fixed_prefill_hmx.h/.c`
- `src/fixed/dsp/fixed_prefill_kernels.h/.c`
- `tests/fixed/unit/test_fixed_prefill_hmx.c/.sh`
- `tests/fixed/unit/test_fixed_prefill_hmx_real.c`
- `tools/fixed/generate_fixed_prefill_fixture.py`

未修改或提交 `tests/fixed/probes/t512_g2`，未运行 device 测试，也未包含 dynamic 路线头文件。

## TDD 记录

首轮先扩展 FAKE 单测，要求验证逆序清理、高低平面 mutation、七 op 裁剪形状、极值点积和完整 4096 项 SwiGLU。首次运行按预期失败：

```text
error: implicit declaration of function 'fixed_prefill_hmx_fake_reverse_cleanup_ok'
```

最小实现加入 LIFO 分配跟踪和两平面 FAKE 恢复后，普通构建通过；交换高低平面的 mutation 构建被测试拒绝。

审查修复继续按 TDD 执行。先让 Task 4A 单测强制读取 Task 3 manifest-bound fixture 中的
`swiglu_gate.u16`、`swiglu_up.u16`、`swiglu_product.u16`，首次运行在打开缺失文件处失败。随后才扩展
Task 3 fixture 生成器，并固定三份产物 SHA-256。另行加入非 `FIXED_PREFILL_HMX_FAKE` 的 v73 simulator
目标；该目标直接链接 HexKL，执行生产 HMX 的激活双平面 packing、权重 tile、VTCM、`mm_u8i8`、
INT32 readback 与 INT64 merge。生产路径的 high/low plane mutation 会触发逐位比较失败。

## 实现

- opaque `fixed_prefill_hmx` 生命周期：create、lock、unlock、destroy。
- `ops` 必须恰好为 7；普通构建只接受 q/k/v/o/gate/up/down 的固定 K/N 形状。
- 激活按无符号 U16 的 low/high 两平面装入，恢复 `low + 256 * high`，不引入 dynamic A16 中心化。
- INT8 权重预排布；每个输出通道在 create 阶段预存 INT32 row sum。
- HMX 两平面 INT32 readback 合并为 INT64 sums。
- heap 和 VTCM 字节数使用溢出检查；失败路径按资源获取逆序释放。
- 重复 lock、未 lock 投影、非法 op、错误 rows、未对齐输入和空参数均失败，且不发布 sums 指针。
- `fixed_prefill_swiglu_hvx` 对 64 个 U16 lane 分块装载；尾部按实际 lane 数处理。宿主使用 scalar oracle fallback，v73 simulator 执行 `__hexagon__` 分支。
- Hexagon 上 `gate`、`up`、SiLU `table`、`product` 四个 U16 缓冲区均明确要求 128 字节对齐；非法调用在写目标前失败。
- SwiGLU 读取 Task 3 冻结的 4096 项 gate/up/expected，Task 3 scalar、HVX 与 expected 三方逐码一致；另验证 4093 项非 64 倍数尾部。

## 验证证据

`bash tests/fixed/unit/test_fixed_prefill_hmx.sh`：

```text
FIXED_PREFILL_HMX_UNIT PASS
FIXED_PREFILL_HMX_SHAPES PASS
fixed prefill HMX mutations: PASS (1 caught)
fixed prefill Hexagon compile: PASS
fixed prefill HVX simulator unit: PASS
fixed prefill real HMX simulator: PASS (plane mutation caught)
```

覆盖内容：

- 七个裁剪 op：每个检查 64 x 32 个 INT64 sums，共 14,336 个输出；每个输出由完整 128 项 `scalar_dot` 独立复算。
- 上述 14,336 个比较在非 FAKE v73 simulator 目标中再次执行，实际经过生产 HMX core；交换生产 merge 的高低平面后测试失败。
- 权重包含 `-128`、`127`，激活包含 `0`、`255`、`256`、`65535`。
- 普通非裁剪构建运行时验证七组真实固定形状。
- 30 个分配故障点全部无泄漏且保持逆序清理。
- SwiGLU fixture 绑定 trial identity `f76d63f3b55a8f1a1b4ea39c55b5fa045c76d1a839b3c94d4dbd58dea795e966`；gate/up/expected SHA-256 分别为 `ac5f6492...e044`、`98d69ab0...a1b9`、`31cc3b53...b227`。
- v73 simulator 覆盖 4096 项完整块、4093 项尾部，以及 gate/up/table/output 四种未对齐失败且输出哨兵不变。

`bash tests/fixed/unit/test_fixed_prefill_kernels.sh`：

```text
fixed prefill fixture: PASS
hidden codes: 458752
q_rope codes: 458752
k_out codes: 65536
real hidden differences=0
real rope q differences=0; k differences=0
fixed prefill scalar kernels: PASS
fixed prefill mutations: PASS (5 caught)
```

`bash tests/fixed/unit/test_qnn_codec.sh`：

```text
qnn codec: PASS
qnn linear: PASS
fixed prefill softmax: cases=96 failed=0
```

格式检查：`git diff --check` 与 `bash -n tests/fixed/unit/test_fixed_prefill_hmx.sh` 均通过。未修改或提交 4B probe 文件及工作区既有污染项。
