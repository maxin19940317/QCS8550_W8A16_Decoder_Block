# Task 8E position512 next 实施报告

## 结论

本次从 clean `5a18147` 开始，只处理 fixed T512 后 position512 next 的逐码差异。

- 最初最早分叉：`next.rms1`，`3/896`，首错索引 170，CPU 42872，DSP 42871。
- 修复 host-input 编码后：`next.rms1/q/k/v` 均为 0；最早分叉推进到 `next.q_rope`，`2/896`，首错索引 533，CPU 34559，DSP 34560。
- 修复 RoPE 码域乘法后：host 快速门确认 `next.q_rope 0/896`、`k_out 0/128`、`qk 0/7182`、`attention_probs 0/7182`、`av 0/896`、`o 0/896`、`residual1 0/896`。
- 唯一一次普通 device `prefill + next` 复验：next K `0/128`，next V `0/128`；next hidden 仍为 `9/896`，首错索引 51，CPU 28284，DSP 28283，最大差 1。

因此，本提交修复了已确认的输入编码和 RoPE 根因，并清除了原 Task 8D 的 next K/V 失败；完整 next hidden 尚未达到 0 mismatch，后段仍有独立分叉。本轮按指令未继续扩展诊断接口或执行第二次 device 运行。

## 根因

### QNN host-input 映射

CPU reference 按 QNN host-input 区间映射编码：低端点使用 FP32，跨度为 `FP32(high) - low`，再计算 `round(65535 * (value - low) / span)`。旧 decode 直接计算 `round(value / scale - offset)`。position512 输入索引 556、893 因 near-half 分别少 1，随后造成 `rms1` 三码差异。

修复后 prefill 与 decode 共用 `fixed_encode_host_input`。mutation 保留旧直接舍入表达式，near-half 用例分别验证正确码 31338/28041 与旧码 31337/28040。

### RoPE 量化乘法

CPU reference 的 `Eltwise_Binary` 乘法从两个 U16 码按各自 encoding 以 FP64 解码、相乘并最近舍入。旧 decode 先把 `rope_sign/cos/sin` 和输入降为 FP32，再调用 FP32 量化。

真实 position512 差异为：

- `q_rope_cos[533]`：精确未舍入码 33081.499636728986，应为 33081；旧 FP32 路径得到 33082。
- `q_rope_sin[550]`：精确未舍入码 32392.499180210441，应为 32392；旧 FP32 路径得到 32393。

修复增加 `fixed_mul_codes`，直接保留并使用 `rope_sign/cos/sin` 的 U16 码和 encoding，按 CPU reference 的 FP64 节点表达式计算。mutation 构建精确复现旧 FP32 结果。

## 验证证据

- CPU reference：`build/task-8e-next-reference/`
- host q_rope：`build/task-8e-next-host-q-rope-fixed/`，`0/896`
- host k_out：`build/task-8e-next-host-k-out-fixed/`，`0/128`
- device 原始输出：`build/task-8e-device-next-run/prefill/raw/`
- device build identity：`build/task-8e-device-next-build/build-identity.txt`
- device steps：prefill length 512，next length 513，两个调用 status 0；next complete-call 20.749375 ms。
- prefill final 同次复验：hidden `0/458752`、K `0/65536`、V `0/65536`。
- next K SHA-256：`629bd1f5efc14b7dec76abdb690d8691798f04ff543081bf6d12f14ce8f45b9f`，与 CPU reference 相同。
- next V SHA-256：`73fb0f0555d55e95e71b6acdf5d952885297bfaa58ae430689fdc87277282fc4`，与 CPU reference 相同。

专项测试通过：

- `tests/fixed/unit/test_fixed_host_input.sh`
- `tests/fixed/unit/test_fixed_mul_codes.sh`
- `tests/fixed/unit/test_fixed_prefill_kernels.sh`，含 5 个 mutation 均被捕获
- `tests/common/test_build_contract.py -k next_dump`
- `git diff --check`

## 剩余失败

`final.next.hidden_out` 仍有 `9/896` 差异，均不超过 1 码；首错索引 51。由于本轮要求停止扩展诊断并只执行一次 device next 比较，本提交不推断或修改该后段独立分叉。
