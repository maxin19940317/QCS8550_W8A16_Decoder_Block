# fixed T512 RoPE 原地候选 ABBA（2026-12-18）

## 结论与状态

路线为 `qnn_aligned_fixed_a16_v1`，场景为空 KV T512 prefill，随后 position 512 decode。
候选状态为 **不确定**：真实 RoPE 码值逐码一致，profile 的 RoPE 桶有所下降；但无 profile
完整调用 pooled p50 只降低 7.504 ms（0.298%），各臂样本区间大幅重叠，设备未锁频，
不能确认完整调用收益。候选仍是显式开关，不改变默认路径。

## 假设与实现

生产路径先把 Q/K RoPE 结果写入 `p->o`，再复制回 Q/K。T512 row-major 候选按 32 个维度对
保存两项原码后就地计算，保持逐输出的既有算术和舍入顺序，从而省去 `p->o` 的整块 scratch
写入与回读。候选只允许 row-major 别名；head-major 原地请求在写入前拒绝。

Q 为 `512 * 896 = 458,752` 个 U16 码，K 为 `512 * 128 = 65,536` 个 U16 码。
理论上省去的逻辑 scratch 流量为一次写入加一次读取，共 2,097,152 字节；这是代码层逻辑字节数，
不是实测 DDR 流量。按设备实测持续带宽折算的时间下界未知。

## 正确性与资源

- `bash tests/fixed/unit/test_fixed_prefill_kernels.sh`：通过；真实尺寸 Q/K 输出逐码一致，
  包含 position 512 数据和 5 个 mutation 检查。
- `bash tests/fixed/unit/test_fixed_prefill.sh`：通过；串行及并行 fake-pipeline 候选路径通过。
- `common.test_build_contract.BuildContractTest.test_fixed_t512_experiments_require_fixed_t512`
  与 `common.unit.test_compare_disassembly`：通过。
- Profile 与无 profile A/B 的 prefill hidden/K/V、后续 decode hidden/K/V 共六个输出张量，
  所有 rep（含 rep0）逐字节一致。所有无 profile 行 status=0、backend=2、workers=4，
  prefill length=512，后续 decode length=513。
- 构建 stack audit：主链 5,888/8,192 bytes，worker 1,928/4,096 bytes。
- fixed 改动隔离：以 `build/dynamic-default-after-av-lut-20261217` 为基线重建 dynamic 默认；
  114 个函数的反汇编指令序列一致。build identity 的 28 个源码哈希中，只有
  `scripts/build.sh` 不同（新增 fixed 候选开关登记）；其余 27 个一致。

## Profile 归因

使用同一固定 T512 输入和构建选项，control 与 candidate 唯一差异为
`DECODER_BLOCK_FIXED_T512_ROPE_INPLACE`；profile 构建另含 `DECODER_BLOCK_PROFILE`。
舍弃 rep0，对 rep1–5 逐样本统计。qtimer 使用 19,200 ticks/ms。

| profile 独占桶 | Control p50 (ms) | Candidate p50 (ms) |
| --- | ---: | ---: |
| PREP（RMS） | 261.386 | 261.038 |
| PROJECT | 490.486 | 484.973 |
| BIAS_ROPE（RoPE） | 282.187 | 267.012 |
| KV_CONVERT | 2.687 | 2.683 |
| ATTENTION（当前 T512 埋点为 QKV bias） | 94.779 | 94.014 |
| MIDDLE（输入检查/编码与残差等） | 442.238 | 447.047 |
| SWIGLU | 287.817 | 287.618 |
| COMMIT | 12.696 | 12.788 |
| 每样本先求和后的上表八桶 p50 | 1,872.117 | 1,868.047 |
| 完整调用 profile wall p50 | 2,497.099 | 2,487.755 |

### 计时口径补记

用下文登记归档的 `profile.tsv` 和 `steps.tsv`，按 rep1–5 对齐后复算。此前报告的
约 625/620 ms 是完整调用 p50 与上表八桶和的 p50 之差。当前 T512 的 `ATTENTION`
只记录 QKV bias；QK、scale/mask/reorder、softmax、AV 另用四个互斥 wall 桶。

| 按样本计算后取 p50 | Control (ms) | Candidate (ms) |
| --- | ---: | ---: |
| 四个 attention wall 桶之和 | 618.819 | 615.882 |
| 十二个互斥 DSP wall 桶之和 | 2492.719 | 2482.921 |
| 完整调用 wall 减十二桶之和 | 5.409 | 4.834 |

最后一行逐样本相减后取中位数，含 RPC、主机准备与响应处理及计时边界开销。
AV 子段内嵌于 `AV_WORK`。本次 `AV_REQUANT_WORK` p50 为 305.184/305.632 ms，
`AV_PACK_WORK` 为 75.303/74.678 ms；两臂的 build identity 均未启用 AV LUT、AV panel
和入口扫描及并行编码开关。此前的 AV panel 候选测得打包 11.086 ms、重定标
136.401 ms，来自另一轮采集。当前计数记录 API wall，HMX 的实际执行和同步等待边界
仍需单独验证。

## 无 profile 完整调用 ABBA

顺序为 A1(control) → B1(candidate) → B2(candidate) → A2(control)。每臂每轮 6 次，
rep0 作为预热丢弃，每轮取 rep1–5 的 p50；pooled p50 汇总每臂 10 个样本。
输入张量哈希、设备 fingerprint 与 transport ID 1 一致；唯一的 host/skel 哈希变化与 A/B
构建开关相符。

| 顺序 | 臂 | n | p50 (ms) | min–max (ms) |
| --- | --- | ---: | ---: | ---: |
| A1 | control | 5 | 2,510.398 | 2,472.702–2,546.857 |
| B1 | candidate | 5 | 2,506.136 | 2,483.145–2,533.815 |
| B2 | candidate | 5 | 2,522.405 | 2,495.018–2,536.931 |
| A2 | control | 5 | 2,529.701 | 2,497.851–2,536.850 |
| pooled control |  | 10 | 2,522.008 | 2,472.702–2,546.857 |
| pooled candidate |  | 10 | 2,514.504 | 2,483.145–2,536.931 |

Pooled 差值为 7.504 ms（0.298%），候选与控制样本范围重叠。该观测属 ADVISORY，不足以
晋级；不能外推到其他 prefill/decode 场景，也不能据此声称接近 45 ms 目标。

## 身份、硬件边界与复验

- SoC/device：Kalama / QCS8550；同一设备 fingerprint hash 见证据包；transport 明确为 ID 1。
- Build source commit：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`。control/candidate 共享
  同一代码快照；完整 flags、host/skel 和源文件哈希列于各自 `build-identity.txt`。
- 输入：`fixed_weights.bin` SHA-256 `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af`；
  `hidden_short.f32` `500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c`；
  `hidden_next.f32` `59127fb893bf66db7e2de997426c8a692a3645a00c8904b5056e72fc985c5d41`；
  `fixed_t512.bin` `b62aad82ac2179294170ccc34857b23219208c9a308cfb036328ab95c79f3d24`。
  这些外部输入均在 `artifacts/manifest.sha256` 登记。
- 未采集 HMX/HVX active-time、执行期间有效频率或同步 DDR AXI 带宽；设备未锁频。
  可持续 compute/带宽上限、实际资源利用率与 copy 时间下界均未知。
- 本轮没有执行 Q3 formal 签核；这些结果只用于优化诊断，不替代正式验收。
- 原始 profile、ABBA 输出、设备与输入身份、build identity、源码快照及隔离构建记录：
  [t512-rope-inplace-20261218.tar.gz](../../../artifacts/source/t512-rope-inplace-20261218.tar.gz)。
  SHA-256：`7b518e1e7206b04cb33d4863e2cc07330e7b597837a9f139dd364d8569f17441`，
  已登记于 `artifacts/manifest.sha256`。
- 复验命令：
  `bash tests/fixed/unit/test_fixed_prefill_kernels.sh`；
  `bash tests/fixed/unit/test_fixed_prefill.sh`；
  `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest common.test_build_contract.BuildContractTest.test_fixed_t512_experiments_require_fixed_t512 common.unit.test_compare_disassembly`；
  `git diff --check`。

## 下一步

RoPE 原地候选保留实验开关。下一轮以启用 AV LUT、AV panel 和入口两项优化的 T512
组合为对照，先复测 AV 打包、MM API、读回与重定标。用独立探针核对提交、完成与读回
边界，随后按新分段选择逐码 AV 探针和完整调用 A/B。
