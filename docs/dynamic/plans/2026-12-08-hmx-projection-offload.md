# 投影分流到 HMX 实施计划

日期：2026-12-08

## 目标与范围

把七个投影（q/k/v/o/gate/up/down）的整数点积移到 v73 HMX，对齐 QNN 的执行单元分工。
**数值语义不变**：仍是当前默认的动态 A16 路线，输出与 K/V 必须与现有 HVX 实现逐字节
一致，`contracts/dynamic/acceptance.json` 的精度门不变。RMSNorm、RoPE、attention、SwiGLU 和
量化留在 HVX。固定 A16 路线不在本计划内。

方向依据：2026-12-08 在“HVX/HMX 算子分流对齐”会话中确认“动态 A16 数值不变、投影上
HMX，先做探针”。探针文件在 `tests/dynamic/probes/hmx_probe/`（已随提交 `1435911` 入库，脚本为 `run_sim.sh`、`run_device.sh`）。

## 现状

### 已有探针（未跑出结果）

`tests/dynamic/probes/hmx_probe/probe.c` 用 HexKL micro API：激活拆为 `a = lo + 256·hu − 32768` 两个
u8 平面，各自在 INT32 累加器中走完全部 K，读回后按
`S = low + 256·high − 32768·w_sum` 合并为 INT64，与 `decoder_linear_dot` 和标量实现逐位
核对；带去掉修正项的变异构建。编写本计划时，模拟器进程自 14:05 起运行，日志只有
VTCM 分配（需 802816 字节，共 8388608），**还没有任何用例结果**。

累加安全（计算推导）：K ≤ 4864、|w| ≤ 127、平面值 ≤ 255，单平面 |和| ≤ 157520640，
小于 2³¹。现有缩放次序（`(float)S` 后两次乘）不变，因此合并后的 S 相同即输出相同。

### 可回收的时间（上界）

提交 `2699412` 的分段归因（单线程 attention，早于当前默认组合，ADVISORY）：

| 固定点 | 四类投影合计 | Host wall | 占比 |
| --- | ---: | ---: | ---: |
| T1，L=0 | 3.762 ms | 6.199 ms | 60.7% |
| T512 | 1050.571 ms | 1851.128 ms | 56.8% |

这是投影全部时间归零时的上界。HMX 路线还要支付拆平面、搬入 VTCM、读回与合并。
当前默认组合的分段归因未采集。

### 未知项

- 单 token decode 只有一行，32 宽 tile 大部分空置，可能不快于四线程 HVX。
- 权重（共 14909440 字节）大于 VTCM（8 MiB），需分块搬运，成本未测。
- 真机上 HMX 是否实际参与、上电与加锁开销未测。

## 需要批准

1. **依赖 HexKL**（`hexkl-1.0-beta.2`，SDK 外部的 beta 库）。构建按 SHA-256 固定头文件和
   静态库，并写入 `build-identity.txt`。不接受则改为自写 HMX intrinsic，工作量更大。
2. **准入线**：某场景只有当完整调用 wall p50 相对同轮 HVX 改善 ≥10% 时才改走 HMX，
   否则该场景保持 HVX。允许 decode 与 prefill 采用不同后端。
3. 真机步骤（Task 2、6、7）逐次单独授权。

## 全局约束

- 默认实现保持 HVX，HMX 只由显式构建开关启用，直到 Task 7。
- HMX 资源不可用时返回 `DECODER_BLOCK_RESOURCE`，不提交输出和 KV，**不静默回退**。
- 失败调用不提交输出或 KV 长度；非有限值检查保留。
- 新源文件加入 `scripts/build.sh` 的源与哈希清单，新 `-D` 开关加入白名单。
- 栈预算与 `-Wall -Wextra -Werror` 不放宽。
- 新的 runner 行为配单测或 fake-adb 回归；模拟器测试需要 HexKL，不满足时明确跳过并
  打印原因，不计为通过。

---

## Task 1：完成模拟器探针

**文件：** `tests/dynamic/probes/hmx_probe/`（已入库，直接沿用）。

- [ ] 先不带 `--timing` 跑通功能核对，区分“周期模型慢”和“卡住”；设置超时。
- [ ] 全部用例 `hmx_bad=0`、`hvx_bad=0`；变异构建全部失败。
- [ ] 增加 T=32 用例（现有 1、8、64 中只有极值用例用到 64）。
- [ ] 带周期模型记录 N、K、T 各组合的分段周期；标明模拟器周期不代表真机。
- [ ] 提交 `test: probe HMX projection dot on the v73 simulator`。

## Task 2：真机探针与取舍点（需授权）

- [ ] 同一执行件内对每个投影形状交替跑 HVX（现有四 worker）与 HMX，T=1、8、32，
  1 次预热加 5 次，记录 qtimer 与 Host wall；输出逐字节核对。
- [ ] 取 HMX 参与的直接证据（性能计数器或 sysMon），不能只凭“结果正确”。
- [ ] 分项给出拆平面、激活搬运、权重搬运、矩阵乘、读回、合并。
- [ ] 按固定点把投影节省折算为场景 wall 估计。**任何场景估计改善不足 10% 时，停止该
  场景的后续工作并记录负结论。**
- [ ] 结果写入 `docs/dynamic/evidence/hmx-projection-probe.md`。

## Task 3：HMX 线性内核

**文件：** 新增 `src/dynamic/dsp/linear_hmx.c`、`linear_hmx.h`、`tests/dynamic/unit/test_linear_hmx.c`、
`test_linear_hmx.sh`；修改 `tests/run_all.sh`、`scripts/build.sh`。

**接口：**

```c
struct decoder_hmx;                                   // VTCM 与锁的持有者
int decoder_hmx_create(struct decoder_hmx **out);     // 失败返回 DECODER_BLOCK_RESOURCE
void decoder_hmx_destroy(struct decoder_hmx *h);
size_t decoder_hmx_weight_bytes(int n, int k);
void decoder_hmx_prepare(const int8_t *w, int n, int k, void *layout, int32_t *w_sum);
int decoder_hmx_dot(struct decoder_hmx *h, const void *layout, const int32_t *w_sum,
                    const int16_t *aq, int k, int n, int tokens, int64_t *sum);
```

- [ ] 先写测试：七个投影形状与 T=1、8、32，对标量 INT64 逐位核对；全同号满幅权重与
  ±32767、-32768 激活；尺寸不是 32 倍数或指针为空时返回错误且不写输出。
- [ ] 权重按 HMX 布局在创建时预转一次（多占约 15 MB），`w_sum` 同时算好；若 Task 2
  表明逐次转换更划算则按实测改。
- [ ] 变异构建（去掉修正项）必须使测试失败。
- [ ] 提交 `feat: add exact HMX linear kernel`。

## Task 4：构建与会话生命周期

**文件：** `scripts/build.sh`、`src/dynamic/dsp/decoder_block.c`、`src/common/decoder_block.h`、`src/dynamic/rpc/service.c`。

- [ ] 开关 `-DDECODER_BLOCK_HMX`，附投影掩码与最小行数两个宏决定哪些调用走 HMX。
- [ ] `decoder_block_create` 分配 VTCM 与权重布局，失败按成功步骤逆序释放。
- [ ] HMX 锁在一次调用内获取并保证每条返回路径释放；与 HVX worker 池并存时矩阵乘在
  调用线程执行。
- [ ] 响应中的后端标识区分 HVX 与 HMX；默认构建的值不变。
- [ ] 默认构建的反汇编与改动前逐项一致（`tools/common/compare_disassembly.py`）。
- [ ] 提交 `feat: build the decoder block with an optional HMX backend`。

## Task 5：块内接入

**文件：** `src/dynamic/dsp/decoder_block.c`、`tests/dynamic/integration/`。

- [ ] 先接多行 prefill 路径（`block_project`），再按 Task 2 结论决定单行路径
  （`project`）。
- [ ] 拆平面用现有 worker 池。
- [ ] 故障注入：加锁失败、搬运失败、非有限输入时输出、K/V、长度保持调用前内容。
- [ ] prefill 块大小 8 与 32 各做一次对照（`DECODER_BLOCK_PREFILL_BLOCK` 已支持 32）。
- [ ] 提交 `feat: route projections to HMX behind a build switch`。

## Task 6：同轮 A/B（需授权）

- [ ] `-DDECODER_BLOCK_HMX_AB`：按 `expected` 高位逐调用选择后端；每个构建只允许一个
  AB 开关。
- [ ] runner 支持交替采集，配 fake-adb 回归。
- [ ] 三场景各 1 预热 5 采样；两臂输出与 K/V 逐字节一致，任何不一致即停。
- [ ] 按准入线逐场景给出后端选择；功耗与降频未测，如实记录。
- [ ] 提交 `docs: record HMX projection A/B`。

## Task 7：晋级默认（需授权）

- [ ] 只对达到准入线的场景把 HMX 设为默认。
- [ ] `tools/common/summarize.py` 与 `contracts/dynamic/acceptance.json` 接受新后端标识；基线只在
  formal 采集通过后更新，并写明依据。
- [ ] 归档 formal 结果并登记 `evidence/`。
- [ ] 同步 `AGENTS.md`、`contracts/common/decoder_block.md`、`docs/performance-baseline.md`、
  架构与设计文档。
- [ ] `bash tests/run_all.sh` 通过后提交 `feat: promote HMX projections`。

## 停止条件

- 任一形状 HMX 结果与标量参考不一致且无法定位。
- Task 2 显示三个场景都达不到准入线。
- 真机无法取得 HMX 实际参与的证据。
