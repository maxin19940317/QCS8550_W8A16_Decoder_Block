# 架构说明

## 组件

仓库按两套方案分目录：`dynamic/` 是默认的动态 A16 路线，`fixed/` 是对齐 QNN 的固定
A16 路线，`common/` 是两者共用的部分（块 API 头文件、HVX 点积、IDL、判定与证据工具）。
以下是动态路线的组件。`src/dynamic/dsp/` 实现完整 Decoder Block、HMX 投影、显式 HVX
attention、逐通道缩放、量化与四 worker 池。`src/dynamic/rpc/` 提供一次调用一个 Block 数据面的
FastRPC 接口。`src/dynamic/host/` 负责会话、输入读取、结果信封校验、失败原子性和完整调用
wall 记录。`tools/dynamic/decoder_block_ref.cpp` 是不复用 DSP kernel 的独立 CPU 参考。

## 数据流

1. Host 一次装载七个投影权重镜像和常量镜像；
2. 每次调用提交连续的 `T` 行 hidden state 和调用前 KV 长度；
3. DSP 对每行执行 RMSNorm、q/k/v、RoPE、attention、o、残差、第二次
   RMSNorm、gate/up、SwiGLU、down 和最终残差；
4. 新增 k/v 先写会话暂存区，整次调用成功后才更新有效长度；
5. RPC 输出先进入 Host staging 缓冲，信封、长度、worker 数和有限性全部通过
   后才复制到调用者输出。

## 并行与分块

默认七个投影的整数点积使用 HMX，QK/AV 使用 128 字节 HVX 并预取未来权重或 KV 行。可见历史达到 64 行时，14 个
注意力头分给四个持久 worker，每个头内的运算顺序不变；更短时 attention 留在调用线程。
HMX 在一次 Block 调用期间独占资源；输出缩放在数据量达到门值时复用四 worker 池。`T>1` 时每 8 行组成
一个 prefill 块，SwiGLU 和 down 输入量化按 token 分给同一 worker 池。`T=1`
保持单行 FFN 中段，避免短调用的同步成本。

## 数值边界

Linear 的整数和用精确 INT64 表示，之后只执行一次 INT64 到 FP32 转换和两次
独立 FP32 乘法。编译关闭 fast-math 和 FMA 收缩。softmax、RoPE、RMSNorm
和残差保持来源实现的表达式顺序。KV 存储为 FP32。

## 失败语义

参数、格式、非有限输入、资源和数值失败均通过业务状态返回。DSP 失败不提交
新增 KV；Host 失败不提交输出。创建失败按成功步骤逆序释放资源。设备 runner
在任何场景失败时保留远端目录和已拉回原始文件，但不写 `completed.txt`。

## 构建身份

构建固定 SDK 6.6.0.0、HexKL 1.0-beta.2、工具 19.0.07、Android NDK r25c 和 v73。默认与
profile 构建分目录生成，`build-identity.txt` 记录源码提交、编译参数、输入源码
哈希和执行件哈希。profile 只增加分段计时响应，不改变默认构建。原 HVX 投影路线只由
`-DDECODER_BLOCK_LINEAR_HVX` 显式启用。

