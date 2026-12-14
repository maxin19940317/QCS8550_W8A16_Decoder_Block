# Fixed 原生 T512 批处理管线设计

日期：2026-12-14。对象：`qnn_aligned_fixed_a16_v1` 的完整 T512 prefill、C4096 KV
交接及位置 512 的后续 decode。本设计承接
[`2026-12-14-fixed-t512-performance-candidate.md`](2026-12-14-fixed-t512-performance-candidate.md)
和已经完成的 G1 定点 Softmax，但不把 G1 的结果外推为整块性能结论。

## 1. 目标与验收口径

实现 fixed 原生批处理执行件，使同一 FastRPC session 支持以下且仅支持以下两种调用：

- `rows == 1`：保留现有单 token decode；
- `rows == 512`：从空 KV 开始执行完整 T512 prefill。

其他 `rows` 一律返回 `DECODER_BLOCK_ARGUMENT`。T512 成功后一次提交 512 行 C4096
K/V 和 512 行 hidden 输出，有效长度从 0 推进到 512；随后 `rows == 1`、
`expected == 512` 的 decode 使用同一缓存并把长度推进到 513。

开发阶段的阻断数值门是：对同一试构图、同一已登记输入，DSP 导出的
`hidden_out`、`k_out`、`v_out` 及位置 512 decode 输出与独立 CPU 参考逐码一致。
当前 QNN T512 smoke 只作旁证，不作为正式通过依据。正式 QNN 设备输出和最终
hidden/K/V 数值门冻结后另行裁定，不在本实现中臆定。

性能目标为 G2 不高于 12 ms、G3 不高于 6 ms、完整 T512 调用不高于 45 ms。
这些目标必须测量并如实报告，但任一目标未达到时仍先完成逐码一致的完整链路，
不得把未达标结果写成已达到预算。

## 2. 范围与稳定约束

- fixed 和 dynamic 是独立路线。fixed 不调用 dynamic 的数值内核或状态实现。
- 主投影仍是每输出通道 INT8 权重乘 U16 fixed 激活；HMX 只替换整数乘加，
  不改变 QNN 节点边界、编码、修正项或舍入顺序。
- T512 的 K/V 使用已裁定的 C4096 U16 编码，`k_kv8`、`v_kv8` 使用对应 U8 编码。
- 外部图、权重、状态和设备输出只有在 SHA-256 与登记身份相符时才可用于打包或复算。
- 失败调用不得提交调用者输出、KV 内容或有效长度。
- 普通 fixed 构建的单 token 行为保持不变；T512 由显式
  `-DDECODER_BLOCK_FIXED_T512` 启用，在完成逐码一致、回归和真机复验前不替换默认构建。
- 生成文件只写入 `build/`。文档为中文，文档数字必须与归档报告逐项一致。

## 3. Profile 与会话模型

新增组合 profile `fixed_t512.bin`，容量为 4096，包含：

- graph 0：C4096 stateful decode 编码；
- graph 2：T512 试构图编码；
- 位置 0 至 512 的 RoPE 码；
- fixed 路线所需常量和七个投影的既有权重身份。

打包工具从已绑定 SHA-256 的 T512 试构图提取 graph 2 编码和常量，从已登记
C4096 decode 证据提取 graph 0 编码。打包时强制验证：

- T512 `k_out`、`v_out` 与 C4096 stateful 的历史输入编码完全相同；
- T512 `k_kv8`、`v_kv8` 与 C4096 converted KV 编码完全相同；
- U16 K/V 到 U8 K/V 的 scale 比为 256，offset 满足已裁定窄化规则；
- RoPE、维度、epsilon、权重和常量身份与试构图一致；
- profile 只含已知 graph id，且没有截断、重名或尾随数据。

同一 `fixed_block` 会话加载这一份组合 profile。T512 成功后不重载图或转换缓存，
后续单 token decode 直接读取已提交的 C4096 KV。

## 4. 执行架构

### 4.1 调用分派

RPC 和 block 层都校验 `rows`：

- `rows == 1` 调用现有 decode 实现；
- `rows == 512` 要求 `expected == 0`、当前长度为 0、profile 含 graph 2，随后调用
  `fixed_prefill_run`；
- 其余值拒绝，状态保持不变。

T512 输入与输出尺寸使用溢出安全的乘法和加法检查。512 行输入中任一 FP32 非有限值
都在 HMX 锁定和输出写入前被拒绝。

### 4.2 Tile 与资源生命周期

T512 按 8 个 64-row tile 执行。一次完整调用期间：

1. 验证输入、profile 和状态；
2. 获取 HMX 资源并锁定；
3. 依次执行八个 tile；
4. 完成所有 hidden、K/V staging；
5. 释放 HMX 锁；
6. 原子提交输出、KV 和长度。

HMX 创建、VTCM 获取、权重排布或锁定失败返回 `DECODER_BLOCK_RESOURCE`，不得静默回退。
资源按创建成功的逆序释放。worker 池沿用 fixed 的四 worker，会话销毁时先停止 worker，
再释放 HMX、staging、K/V 和 profile 资源。

### 4.3 Staging 与提交

会话持有独立的 T512 staging：

- `512 * 896` 个 U16 hidden 输出；
- `512 * 128` 个 U16 K；
- `512 * 128` 个 U16 V；
- attention、投影和 FFN 所需的 tile scratch。

执行期间写入 staging 和未提交的 K8/V8 排布，不覆盖已提交 KV。所有 tile 成功后，
才把 hidden 复制到 RPC 输出，把 K/V 复制到正式缓存并把长度设为 512。任何失败只清理
临时状态；调用者输出、正式 KV 和长度保持调用前字节不变。

## 5. 数值管线

每个 tile 按试构图节点顺序执行，逐节点编码和舍入均以独立 CPU 参考的中间 dump 为准。

### 5.1 输入、Norm、投影和 RoPE

hidden 按 graph 2 的 `hidden_in` 编码一次转成 U16。RMSNorm、BiasAdd、RoPE 和残差保持
试构图的表达式顺序。q/k/v、o、gate/up、down 的整数点积使用 HMX：U16 激活拆成低、
高 8 位平面，恢复精确整数和后，再用 fixed 已裁定的两级舍入生成目标 U16 码。

投影尾部必须同时覆盖权重行和、输入 offset、每通道权重 scale、输入和输出 scale、
饱和及 near-half 用例。HMX 和标量 oracle 对所有测试向量给出相同整数和与输出码。

### 5.2 K/V 与 C4096 交接

K RoPE 和 V BiasAdd 直接生成 C4096 `k_out`、`v_out` U16 码。每行同时按已裁定窄化规则
生成 U8 K/V，并写入按 KV head、行和 head dimension 排布的未提交 attention 缓冲。
T512 成功提交后，该缓冲与正式 U16 KV 一起成为位置 512 decode 的历史。

### 5.3 HMX QK、G1 Softmax 与 HMX AV

QK 按两个 KV head 分组。每个 64-query tile 批量运行 HMX，产出
`[14 heads][64 queries][512 keys]` 的定点 score。查询行只能消费从 0 到自身位置的
因果前缀；不可见位置不参与 max、指数和 sum。

G1 继续使用已经验证的 Q15 指数表、整数倒数修正和 P16 输出。不可见概率码保持零。
AV 以 P16 为 U16 激活、静态 V8 为权重执行 HMX；恢复整数和后应用 QNN 修正和输出
重定标，得到 graph 2 的 `av` U16 码。

### 5.4 SwiGLU

在 profile 加载时按 graph 2 编码生成 65536 项 gate-to-SiLU 表。SiLU 与 up 的乘法和
输出重定标先实现标量逐码 oracle，再实现同一规则的 HVX 批处理。HVX 版本必须在正常、
饱和、near-half 和随机用例上与 oracle 逐码一致，不能用最终 hidden 误差掩盖中间偏差。

### 5.5 中间码定位

测试构建可按节点导出：`rms1`、`q`、`k`、`v`、`q_rope`、`k_out`、`qk`、P16、
`av`、`o`、`residual1`、`rms2`、`gate`、`up`、`silu_product`、`down`、`hidden_out`。
逐码比较从第一个不一致节点停止并报告位置、索引、DSP 码和参考码。

## 6. 代码边界

- `src/fixed/dsp/fixed_prefill.c/.h`：T512 调度、tile 数据流、staging 和提交。
- `src/fixed/dsp/fixed_prefill_hmx.c/.h`：fixed 专用 HexKL/HMX 生命周期、投影、QK 和 AV。
- `src/fixed/dsp/fixed_prefill_kernels.c/.h`：输入编码、精确重定标、RoPE、SwiGLU、布局辅助。
- `src/fixed/dsp/fixed_prefill_softmax.c/.h`：保留 G1 算术，只接入正式 prefill 数据流。
- `src/fixed/dsp/fixed_block.c/.h`：加载 graph 2，持有 prefill 资源，在单行和 T512 间分派。
- `src/fixed/rpc/service_fixed.c`：校验两个合法 `rows` 形状和对应字节数。
- `src/fixed/host/fixed_call.h`、`src/fixed/host/fixed.c`：增加 T512 staging guard、`prefill`
  场景及位置 512 的后续 decode。
- `tools/fixed/prepare_fixed_t512.py`：验证试构图与 C4096 身份并生成组合 profile。
- `tools/dynamic/` 和 `src/dynamic/` 不因本功能改变数值行为。

## 7. 构建与兼容性

`scripts/build.sh` 增加白名单开关 `-DDECODER_BLOCK_FIXED_T512`。该开关只允许与 fixed 路线
组合，并加入 fixed prefill 源、HexKL 头和库。构建前核对 HexKL 文件 SHA-256，HMX 源使用
`-mhmx`。普通 fixed 构建不链接这些文件，现有 short/long 行为和构建身份保持独立。

profile 与非 profile T512 构建使用相同算术。profile 只增加互斥分段计数，不改变调度、
舍入或输出。分段至少覆盖输入/Norm、QKV、RoPE/KV、QK、Softmax、AV、O、FFN Norm、
gate/up、SwiGLU、down、residual、commit，并单独记录 G2、G3 可复算区间。

## 8. 测试与证据

### 8.1 TDD 与主机测试

每个新行为先加入会因缺少实现而失败的测试，再实现到通过。主机测试覆盖：

- profile graph id、编码兼容、RoPE 范围、截断和尾随数据；
- `rows` 只接受 1 或 512；
- 空指针、尺寸溢出、非有限输入和非法状态；
- 投影重定标、K/V 窄化、SwiGLU、QK/AV 的极值、饱和、near-half 和随机向量；
- 因果边界 0、1、63、64、511；
- fake HMX 的八 tile 调用顺序、布局和错误传播；
- 每个可失败阶段的故障注入，验证输出、KV、K8/V8 和长度未提交；
- 变异构建能被对应测试判错。

### 8.2 模拟器与端到端比较

Hexagon 模拟器逐节点比较 CPU reference dump。最终必须逐码比较：

- T512 `512 * 896` 个 `hidden_out`；
- T512 `512 * 128` 个 `k_out`；
- T512 `512 * 128` 个 `v_out`；
- 位置 512 decode 的 `hidden_out`、`k_out`、`v_out`。

现有 fixed short/long、RPC、Host、fake-adb、构建合同和 dynamic 路线回归均须通过。

### 8.3 真机与归档

真机使用同一 QCS8550、同一投档，独立 transport，1 次预热后采 5 次。分别记录：

- G2：七个批量投影尾部和 SwiGLU；
- G3：HMX QK、布局与 HMX AV，G1 单列；
- 完整 T512 FastRPC 调用 wall；
- 位置 512 的后续 decode；
- 设备导出的 hidden、K/V 和逐节点诊断输出。

归档包含设备身份、源码提交、未提交补丁摘要、构建身份、输入和 profile SHA-256、原始计时、
原始输出、CPU 参考输出和复算脚本。只有归档复算通过后才能写入正式报告。设备输出如需登记到
`artifacts/manifest.sha256`，必须同时更新引用它的合同和报告。

## 9. 完成条件

实现完成需要同时满足：

1. 单 token 或完整 T512 的接口限制有自动化回归；
2. T512 与位置 512 decode 的 hidden/K/V 对 CPU 参考逐码一致；
3. 失败不提交在 block、RPC 和 Host guard 三层均有测试；
4. 现有 fixed 和 dynamic 回归通过；
5. G2、G3、完整 T512 和后续 decode 已完成真机采样并归档；
6. 报告明确列出是否达到 12 ms、6 ms 和 45 ms，不以局部结果代替整块结论。

