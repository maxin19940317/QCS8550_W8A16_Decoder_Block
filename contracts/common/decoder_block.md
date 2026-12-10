# Decoder Block 调用契约

## 固定模型尺寸

- hidden size：896；
- KV size：128；
- FFN size：4864；
- head size：64；
- KV capacity：4096；
- 单次最大 prefill：512；
- RoPE 行数：4608。

权重镜像按 q、k、v、o、gate、up、down 顺序拼接。常量镜像按两组 RMSNorm
gamma、q/k/v bias 和 RoPE 表拼接。具体字节公式由 `src/common/decoder_block.h`
公开，Host 在创建会话前必须核对。

## 生命周期

- `decoder_block_create`：验证并绑定权重与常量，分配会话资源；
- `decoder_block_run`：执行一个或多个连续 token；
- `decoder_block_reset`：设置有效 KV 长度，不改写有效前缀；
- `decoder_block_length`：读取已提交长度；
- `decoder_block_export`：导出当前有效 KV。

成功调用一次性提交输出、新增 KV 和有效长度。失败时这三类调用者可见状态均
保持调用前内容。创建过程中失败时按成功步骤逆序释放资源。

## 默认执行

默认七个投影的整数点积使用 HMX；attention 为 HVX QK/AV 并启用预取。可见历史达到 64 行时，14 个注意力头分给
四个 worker，每个头的运算顺序与单线程一致，结果逐字节相同；少于 64 行时在调用线程
执行。多 token 调用以 8 行分块；prefill 的 SwiGLU 与 down 输入量化使用
四个 worker。单 token decode 不启用该 prefill 专用拆分。

HVX 投影由 `-DDECODER_BLOCK_LINEAR_HVX` 显式启用；标量 attention、关闭预取、单线程
attention、单 worker 和逐行 prefill 也只能通过显式构建选项
启用，并且必须保留默认构建作为同轮对照。

## 场景

- 短 KV decode：从长度 0 连续提交 512 步；
- 长 KV decode：从冻结的 3968 行前缀连续提交 128 步；
- T512 prefill：空 KV 一次提交 512 行，随后 decode 消费缓存并推进到 513。

完整调用 wall 包含本次输入准备、RPC、DSP 执行、输出同步和 KV 提交；会话
创建、一次性分配和输入文件读取单列。
