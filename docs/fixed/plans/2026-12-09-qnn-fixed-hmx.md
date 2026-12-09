# 固定路线（QNN 对齐）引入 HMX 计划

日期：2026-12-09

## 目标与范围

参考动态 A16 的 HMX 方案（分支 `hmx-projection-offload`，`docs/dynamic/evidence/hmx-projection-probe.md`），
把固定路线 `qnn_aligned_fixed_a16_v1` 中适合的整数乘加移到 v73 HMX，向 QNN 的 HVX/HMX 分工对齐。
**数值语义不变**：输出与 K/V 必须与当前归档 `a8fb1ed-fixed-formal` 逐字节一致，数值门
（`contracts/fixed/qnn_aligned_acceptance.json`）不变。HMX 只替换整数和 `Σw·u`、`Σp·v`；舍入、
FP64/FP32 节点留在原处。prefill（T512）不在固定路线范围内。

## 先看已有数据：投影在 T=1 上限很低

固定路线只有单 token decode，投影的 token 数恒为 1。动态方案的探针（真机，µs 中位数，T=1）：

| 投影 | HMX | HVX 四线程 |
| --- | ---: | ---: |
| q / o（各一次） | 78.3 | 41.9 |
| k / v（各一次） | 10.7 | 8.0 |
| gate / up（各一次） | 423.3 | 439.7 |
| down | 372.3 | 292.7 |
| 七个合计 | 1396.9 | 1271.9 |

（计算推导。）全部走 HMX 比固定路线现在的四线程 HVX 慢 9.8%。逐投影取快者只有 gate/up 走 HMX，
每步最多省 32.8 µs，short 512 步约 16.8 ms，占整场 p50 3707.494 ms 的 0.5%。该探针的时钟由
`hexkl_micro_hw_init` 抬高，不能直接对照固定路线的 block 数字，但量级结论不变。

动态方案的 HMX 收益来自两处，固定路线都不具备：prefill 多行（T=8 起 HMX 全面快于 HVX），以及
q/k/v/o 原先是单线程。固定路线投影的实测耗时每步 short 2.789 ms、long 2.535 ms
（1428.0 ms / 512，324.5 ms / 128），而四线程整数点积合计只有约 1.27 ms，**其余约 1.5 ms 是 FP64
换算、中心化和分发，不是整数和**。HMX 不改变这部分。

**结论：投影在 decode 上单独引入 HMX 预计不达准入线，不应作为第一步。**

## 更有潜力的位置：GQA 注意力的 ScoreMatMul / ValueMatMul

long 场景注意力占段合计 68.4%（1628.9 ms，约 12.7 ms/步）。Qwen2 配置是 14 个 Q 头、2 个 KV 头，
同一 KV 头被 7 个 Q 头共用，所以对每个 KV 头，打分是 7 行 × 64 维对 L 个 key 的矩阵乘，取值是
7 × L 对 L × 64，**天然是 T=7 的 HMX 形状**（探针显示 T≥8 时 HMX 才明显领先，7 行同量级）。
这也是 QNN 把 MatMul 放在 HMX 的原因。难点：

- K/V 缓存目前是按行 U8 加行和；HMX 需要 tile 排布。每步新增一行，可在写入时顺带写入 tile 排布
  （写入一次，读 L 次）。
- 打分：激活 Q 是 U16、权重侧 K 是 U8，需把 K 换成有符号 int8（减 128 加修正）；取值：概率是 U16，
  V 是 U8，同样处理。K=L 最长 4096，单平面累加上界 4096×128×255 < 2³¹，仍在 INT32 内。
- 上界：long 注意力约 1.6 s，占整场 wall 2299 ms 的 70%；实际收益取决于 tile 搬运与读回。**未测。**

## 全局约束

- 新分支 `qnn-fixed-hmx`，起点 `main`（2026-12-09 `hmx-projection-offload` 已快进合入，`21a3f55`；
  默认构建的真机对照与基线 `ee5770b` 逐字节一致，62 个文件）。默认构建
  保持 HVX，HMX 只由显式开关启用；固定路线默认（`a8fb1ed` 行为）不变，反汇编逐项一致。
- 依赖 HexKL（`hexkl-1.0-beta.2`）已在动态方案中获批，沿用其 SHA-256 固定方式；新开关加入白名单。
- HMX 不可用时返回 `DECODER_BLOCK_RESOURCE`，不提交输出和 KV，**不静默回退**。
- **同档对照**：动态方案发现 HMX 上电后不投票会让核心降频（short −34% 到 +80% 取决于档位）。固定路线
  A/B 的两臂必须固定同一性能档，两臂都记录档位；结论只对该档成立。
- 后端号：动态方案 HMX 回复为 2，与固定路线的 2 相同，由构建身份的 route 区分；固定 HMX 需要
  独立的应答字段或后端值，实施时先定，`summarize.py` 同步。
- 准入线沿用动态方案：某场景完整调用 wall p50 相对同轮 HVX 改善 ≥10% 才采用，否则保持 HVX。
- 真机步骤逐次单独授权；性能数字一律 ADVISORY，直到 formal 采集归档。
- 每个任务的数值核对：输出、K/V 与 `a8fb1ed` 归档逐字节一致，任何不一致即停。

---

## Task 1：固定路线形状的真机探针（需授权）

**文件：** 新增 `tests/fixed/probes/hmx_fixed_probe/`（复用 `tests/dynamic/probes/hmx_probe/` 的搬运与合并代码）。

- [ ] 投影形状 T=1：用 U16 激活按 `a = lo + 256·hi` 拆平面（无 −32768 偏移，`Σw·u = L + 256·H`），
  对 `decoder_linear_dot` 加中心化修正的实现逐位核对；交替计时，含 FP64 换算前后。
- [ ] 注意力形状：每个 KV 头 7 行 × 64 维 × L（512、4096），打分与取值各一，与现有
  `fixed_attention.c` 的整数和逐位核对；分项给出 K/V tile 排布、搬运、矩阵乘、读回、合并。
- [ ] 同一性能档下与现有四线程 HVX 对照，1 次预热加 5 次；输出 `docs/fixed/evidence/hmx-fixed-probe.md`。
- [x] **取舍点**：按固定点把节省折算为整场 wall 估计；任一场景估计改善不足 10% 则该部分停止并
  记录负结论。

2026-12-09 取舍：注意力打分与投影均停止接入 HMX。两项合计的整场收益估计为 short 4.0%、long
6.2%～6.5%。按探针与 block 的有效核心频率比 1.074 放大节省后，估计为 short 4.3%、long 6.7%～7.0%，
仍低于 10% 准入线。Task 2～5 到此停止，同轮整场 A/B 未执行。详见[固定路线探针](../evidence/hmx-fixed-probe.md)
和[时钟测量](../../common/evidence/dsp-clock.md)。

## Task 2：HMX 内核（仅通过 Task 1 的部分）

- [ ] 先写测试：对标量 INT64 逐位核对，含满幅极值；尺寸不合法与空指针不写输出；变异构建失败。
- [ ] 注意力若通过：K/V 缓存增加 tile 排布，行写入与 `write_kv` 同步；失败不提交长度。
- [ ] 提交 `feat: add exact HMX kernels for the fixed route`。

## Task 3：接入与生命周期

- [ ] `-DFIXED_HMX`，每个会话一份 VTCM 与 HMX 上电；`fixed_block` 内加锁与释放覆盖所有返回路径；
  故障注入沿用 `tests/dynamic/probes/hmx_fault/` 的钩子方式。
- [ ] 与四个 worker 并存：矩阵乘在调用线程执行，tile 排布与读回合并分给 worker。
- [ ] 默认构建反汇编不变（`tools/common/compare_disassembly.py`）；栈审计不放宽。
- [ ] 宿主与模拟器：`tests/fixed/integration/test_fixed_service.sh` 增加 HMX 条目（需要 HexKL，缺失时明确跳过）。

## Task 4：同轮 A/B（需授权）

- [ ] `-DFIXED_HMX_AB`：按 `expected` 高位逐调用选择，仍只允许一个 AB 开关；runner 交替采集并配
  fake-adb 回归；两臂同一性能档。
- [ ] short、long 各 1 预热 5 采样，两臂输出与 K/V 逐字节一致；按准入线给出选择。
- [ ] 功耗与降频未测则如实记录。

## Task 5：晋级（需授权）

- [ ] 仅对达标场景升默认；`summarize.py` 与验收合同接受新后端标识；formal 采集归档并登记
  `artifacts/manifest.sha256`；同步 `AGENTS.md`、合同与文档，数字逐项复算。

## 停止条件

- Task 1 显示投影与注意力都达不到准入线：记录负结论，HMX 不进入固定路线。
- 任一形状 HMX 结果与标量参考不一致且无法定位。
- 真机无法取得 HMX 实际参与的证据。

## 与 HMX 分支的关系

`hmx-projection-offload` 已合入 `main`。其默认构建与合入前的 `main` 反汇编有差异（`run_call`
拆分，只影响内联位置），真机对照输出与 K/V 与基线逐字节一致。固定路线的反汇编比对以合入后的
`main`（`21a3f55`）为准。
