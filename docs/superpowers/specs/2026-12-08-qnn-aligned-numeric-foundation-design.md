# QNN 对齐数值基础设计

日期：2026-12-08

## 1. 目标与非目标

本轮建立一条独立的 `qnn_aligned_fixed_a16_v1` 数值路线，使本仓库能够按冻结的 QNN 图边界复现量化语义，并在证据齐备后定位与 QNN 的第一处分歧。现有动态 A16 路线继续作为默认实现和 formal 基线，不因该路线存在而改变。

当前冻结证据没有 QNN 权重字节，也没有逐边界原始张量。因此本轮可以完成边界清单、编码契约、独立参考实现和资格判定框架，但不能声称已经复现 QNN 权重舍入，不能声称已经找到与 QNN 的第一处分歧。缺少原始证据时统一报告 `EVIDENCE_MISSING` 或 `ROUNDING_UNRESOLVED`，不得用推测结果替代。

本轮不引入 QNN 图转换流程，不改默认 kernel，不宣称整模型 token 吞吐，也不把 QNN 固定编码路线的性能与当前动态路线直接比较。

## 2. 冻结来源

兄弟仓库 `QCS8550_Decoder_Quant` 的来源提交固定为：

`52aae82b78f806693c5601d2700bf591087a5c32`

方向依据及 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `docs/plan/2026-12-04-qnn-aligned-replan.md` | `0f1855ac796e2d40da4eb0f1074ce368228e84af1e1f968f387f1bf663cebc60` |
| `docs/plan/decisions/2026-12-04-qnn-aligned-replan-direction.md` | `3444791799e0b6de9fe209cfdabc8713a55ea18689baa811f36dc4db227d7d28` |
| `docs/plan/decisions/2026-12-04-qnn-baseline-weight-encoding.md` | `43b0db92cd20f2e8db38d13b977af58c9d4b5cdda65d6ba249eda9caccba7c03` |

已提交的 QNN formal 性能与数值报告为：

`docs/validation/2026-12-07-qnn-phase0-3c-step-d-formal-d2/report.md`

其 SHA-256 为 `8ae7c1b7153cf88ad06585a405044e40d498d95ed609fe171f48afbd1c10c492`。报告中的 679.945 ms 和 923.138 ms 只登记为历史 `legacy_burst_no_polling` 候选值；它们不是当前仓库的性能验收门线。

规范化导入只允许读取该提交中的下列文件：

- `docs/validation/2026-12-04-qnn-phase0-3c-step-a/c512_encodings_l0.tsv`
- `docs/validation/2026-12-04-qnn-phase0-3c-step-a/c512_encodings_stateful.tsv`
- `docs/validation/2026-12-04-qnn-phase0-3c-step-a/c4096_encodings_l0.tsv`
- `docs/validation/2026-12-04-qnn-phase0-3c-step-a/c4096_encodings_stateful.tsv`
- 同目录的 `c512_converted8.tsv`、`c4096_converted8.tsv`、`c512_classes.tsv`、`c4096_classes.tsv`
- `docs/validation/2026-12-04-qnn-phase0-3-diagnosis/position0.md`
- `docs/validation/2026-12-04-qnn-phase0-3-diagnosis/position0-constants.tsv`
- `tests/qnn_phase0/stateful_qref.py`
- 上述 formal 报告

不得把兄弟仓库的 `build/` 内容、未跟踪文件或工作区当前状态当作冻结依据。导入器是维护工具；`run_all.sh` 只读取本仓库内已提交的规范化 JSON 和测试夹具，不依赖兄弟仓库存在。

## 3. 证据分级与登记

证据分为三类：

1. `SOURCE_COMMITTED`：可由固定提交通过 `git show` 取得，并验证路径、来源提交和 SHA-256。
2. `HOST_SOURCE`：宿主机上的原始模型等输入。`model.safetensors` 必须以 `source/model.safetensors` 的逻辑名及 SHA-256 登记到 `artifacts/manifest.sha256` 后才能用于审计。manifest 解析器需要区分带目录的宿主来源和现有裸文件名设备输入，避免改变 formal 推送清单。
3. `QNN_RAW_EVIDENCE`：QNN 权重字节、最终输出和选定边界张量。它们必须打包归档、计算 SHA-256、登记为 `evidence/...`，并记录生成提交、图版本、场景、张量名、形状、数据类型和编码。

当前状态：`SOURCE_COMMITTED` 可用；`HOST_SOURCE` 尚未完成 manifest 登记；`QNN_RAW_EVIDENCE` 缺失。任何依赖后两类证据的判定必须保持阻塞状态。

## 4. 场景映射

| 本仓库场景 | QNN 编码来源 | 状态 |
| --- | --- | --- |
| short decode，L=0 | C512 L0 | 已解析 |
| short decode，L=1..511 | C512 stateful | 已解析 |
| long decode，L=3968..4095 | C4096 stateful | 已解析 |
| C4096 L0 | C4096 L0 | 仅作诊断与控制，不映射 formal 场景 |
| T512 prefill | 无对应编码 TSV | `ENCODING_UNRESOLVED` |

规范化 JSON 必须保存完整来源路径、来源提交、文件 SHA-256 和继承根，不能只保存最终数值。

## 5. QNN 图的量化边界

参考路线必须显式表示以下不同数据类型和量化点，不能把整张图概括成“全部 U16”：

- 图中主要激活：逐张量 `UFIXED_POINT_16`。
- `k_expand`、`v_expand` 的 attention 消费边界：编译图转换后的 `UFIXED_POINT_8`，分别从 C512/C4096 的 `converted8.tsv` 读取编码。
- 两个 RMSNorm gamma：逐张量 `UFIXED_POINT_8` 常量。
- q/k/v bias：逐张量 `UFIXED_POINT_16` 常量。
- 投影和 FFN 权重：逐输出行 `SFIXED_POINT_8`。

四份 activation TSV 的 `param_encodings` 为空，不能据此推导常量字节。常量编码元数据可以从冻结文档规范化；常量码值和 QNN 权重码值在原始证据归档前保持 `EVIDENCE_MISSING`。

## 6. 编码与舍入语义

统一采用 QNN 关系：

`real = scale * (code + offset)`

量化必须表达为带名称的策略：

`code = clamp(round_policy(real / scale - offset), qmin, qmax)`

冻结提交没有提供足以裁定激活量化的舍入模式、除法精度及表达式求值次序的原始证据。因此初始策略状态为 `ROUNDING_UNRESOLVED`。参考工具可以并列执行明确命名的候选策略，例如 FP32/FP64 除法、half-away/half-even，以及 `round(real/scale - offset)` 与 `round(real/scale) - offset`；但不得自动选择命中结果并把它写成契约。

权重候选算法按现有设计裁定记录：

1. 每行输入按有限 FP32 值解释，`amax = max(abs(row))`。
2. `scale = FP32(amax / 127)`。
3. 若 `amax == 0`，或存储后的 FP32 `scale == 0`，该行 scale 为 0 且码值全为 0。
4. 否则候选码值按 float64 直接比值 `float64(weight) * 127 / float64(amax)`、half-away-from-zero 舍入，再裁剪到 `[-127, 127]`。

冻结方向文档记录了 14,909,440 个权重中 3,847 个码值相差 1，以及上述候选公式可消除差异；但原始 QNN 权重字节和舍入实验输出不在允许来源中。因此这只是 `DOCUMENTED_CANDIDATE`，资格仍为 `ROUNDING_UNRESOLVED`，直到归档字节可独立复验。

## 7. Linear 与 bias Add

q/k/v 路线必须按图拆成两个边界：

1. `MatMul`：INT8 权重与输入激活完成矩阵乘，结果量化到 `q_matmul_split`、`k_matmul_split`、`v_matmul_split` 各自编码。
2. `Bias Add`：反量化 MatMul 输出与对应 `UFIXED_POINT_16` bias，在实数域按图语义相加，再量化到最终 `q`、`k`、`v` 各自编码。

Linear 参考原语不得把 bias 并入点积后只量化一次。其他存在独立 Add 的节点也按同一原则建模。中间累加精度、溢出和舍入均须由具名策略控制；缺少 QNN 原始边界输出时保持未裁定。

## 8. 独立参考与首处分歧

参考实现按规范化边界逐节点产生：张量名、形状、数据类型、scale、offset、码值摘要和可选完整码值。它首先用于验证本仓库固定编码路线的内部一致性，不把当前动态 formal 输出当作 QNN 真值。

只有 `QNN_RAW_EVIDENCE` 归档同时包含场景输入、QNN 最终输出和足以二分定位的边界张量时，工具才允许报告“与 QNN 的第一处分歧”。比较顺序按图拓扑固定，结果包含前一通过边界、首个失败边界、两侧编码和首个不同码值。证据缺失时结果必须是 `EVIDENCE_MISSING`，不能退化为与独立参考的分歧并沿用同一名称。

## 9. 性能目标与资格

`contracts/qnn_target.json` 必须把目标绑定到：

- `subject_route: qnn_aligned_fixed_a16_v1`
- 明确的设备身份和场景映射
- 明确的性能 profile
- 数值资格状态

当前动态路线的结果对该目标一律输出 `TARGET_NOT_APPLICABLE`，不能得到 `TARGET_MET` 或 `TARGET_MISSED`。

性能 profile 分为 `balanced` 和 `latency`。冻结 formal 报告采用自定义 burst、无 polling、未锁频，只能登记为 `legacy_burst_no_polling` 候选，不能自动成为任一正式 profile 的门线。阶段 0 完成后再根据同设备、同输入、同 profile 的 QNN 重采结果冻结 `alpha`；此前 `allowed_gap` 为 `null`，判定结果为 `TARGET_PENDING`。不得沿用现有 0.10 作为未经裁定的默认值。

数值资格至少要求：route 匹配、编码完整、舍入状态已裁定、输出准确度口径已冻结。KV 是否逐字节一致必须由对应固定编码图的证据决定，不继承当前动态路线的 FP32 KV 要求。`summarize.py` 必须实际读取这些资格字段并有单元测试覆盖。

同步修改 `contracts/acceptance.md` 和 `docs/qnn-target-collection.md`，删除把动态路线 `2e-4`、FP32 K/V 逐字节一致直接套到 QNN 固定编码路线的表述。

## 10. 实施阶段

### 阶段 0：证据与契约

- 导入并规范化所有允许的提交内编码、转换边界、节点类别和常量元数据。
- 登记宿主模型来源；实现 manifest 中宿主来源与设备输入的隔离解析和测试。
- 将性能来源改为已提交的 formal 报告，并把历史值标为未资格候选。
- 使 QNN 目标判定具备 route、profile、qualification 和 `alpha` 未冻结状态。
- 输出缺失原始证据的机器可读清单。

### 阶段 1：数值参考基础

- 实现 U16/U8/S8 编解码、MatMul、独立 Bias Add、RMSNorm 常量和 K/V U8 转换边界。
- 对舍入候选、零行、scale 下溢、饱和、负半值和双重量化添加测试。
- short/long 生成逐边界参考；prefill 明确返回 `ENCODING_UNRESOLVED`。
- 在没有 QNN 原始张量时只报告“固定路线与独立参考”的一致性。

### 阶段 2：QNN 原始证据归档

- 从受控 QNN 运行取得权重字节、short/long 最终输出和选定边界张量。
- 归档必须绑定来源提交、图版本、设备身份、输入哈希、张量元数据和文件 SHA-256，并至少备份一份。
- 归档登记完成后，裁定权重和激活舍入策略，定位首处分歧。
- T512 只有在取得对应编码和原始证据后才能解除 `ENCODING_UNRESOLVED`。

### 阶段 3：设备实现与性能资格

- 以显式构建标志实现 `qnn_aligned_fixed_a16_v1`，不替换默认动态路线。
- 先完成数值资格，再在同 profile 下重采 QNN 与本实现。
- 冻结 `balanced`、`latency` 的 profile 和 `alpha`，之后才允许输出性能达标结论。

## 11. 完成条件

各实施阶段按下列判据验收：

1. 规范化契约覆盖 C512/C4096 的 U16 激活、K/V U8 转换、常量类型、MatMul 与 Bias Add 双重量化边界。
2. 每个来源字段可追溯到固定提交内的具体文件和 SHA-256；`run_all.sh` 不依赖兄弟仓库。
3. short、long、prefill 的映射和未解析状态均为机器可读。
4. 舍入、常量码值和 QNN 原始张量缺失时，工具稳定输出对应阻塞状态，不生成伪资格结论。
5. QNN 目标只适用于固定编码路线；动态路线不会跨语义得到达标结论。
6. 独立参考覆盖已知边界，并有异常、饱和、零 scale、下溢和双重量化测试。
7. 取得并登记 QNN 原始证据后，才能把“首处分歧定位”和“舍入已裁定”列为完成项。
