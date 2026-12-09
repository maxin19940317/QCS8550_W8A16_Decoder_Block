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

其 SHA-256 为 `8ae7c1b7153cf88ad06585a405044e40d498d95ed609fe171f48afbd1c10c492`。报告中的 679.945 ms 和 923.138 ms 只登记为历史 `legacy_burst_no_polling` 候选值；它们不是当前仓库的性能验收门线。其中 short 有 9/512 个 `hidden_out` 步骤超过 K3-D 门，必须同时登记为 `NUMERIC_REJECTED`，不能只引用耗时。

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
- 图拓扑来源（2026-12-08 增补）：固定提交 `52aae82b78f806693c5601d2700bf591087a5c32` 中的下列脚本。导入器只读取并按 SHA-256 校验其内容，用于核对手写节点表，不执行它们：

| 文件 | SHA-256 |
| --- | --- |
| `tests/qnn_phase0/export_stateful.py` | `09b77e6da9af2adbf7ca36c22e2c6325bf60f3b5100f2c947a212231352a8e88` |
| `tests/qnn_phase0/rewrite_onnx.py` | `589fb33311b07e425c956da1aefc7f3f7e18d03972c4f0813b01099b32235c0c` |
| `tests/qnn_phase0/rope_rewrite.py` | `91cacc6369e6b86490d121d92053e4d50960e9d64c72782ece0d82dbc1bab05e` |

不得把兄弟仓库的 `build/` 内容、未跟踪文件或工作区当前状态当作冻结依据。导入器是维护工具；`run_all.sh` 只读取本仓库内已提交的规范化 JSON 和测试夹具，不依赖兄弟仓库存在。

## 3. 证据分级与登记

证据分为三类：

1. `SOURCE_COMMITTED`：可由固定提交通过 `git show` 取得，并验证路径、来源提交和 SHA-256。
2. `HOST_SOURCE`：宿主机上的原始模型等输入。`model.safetensors` 必须以 `source/model.safetensors` 的逻辑名及 SHA-256 登记到 `artifacts/manifest.sha256` 后才能用于审计。
3. `QNN_RAW_EVIDENCE`：QNN 权重和常量字节、完整编码、最终输出及选定边界张量。它们必须打包归档、计算 SHA-256、以 `qnn-evidence/<文件名>` 登记，并记录生成提交、图版本、场景、张量名、形状、数据类型和编码。

来源例外（2026-12-08 批准）：兄弟仓库 `build/` 中的文件，只要其 SHA-256 能从固定提交内
的记录逐级核对，就可以打包成 `qnn-evidence/` 归档。可用的根记录是
`docs/validation/2026-12-07-qnn-phase0-3c-step-d-formal-d2/` 下的 `freeze.txt`、
`P1-sequence/rep-outputs.sha256`、`P2-sequence/rep-outputs.sha256`，哈希固定在
`tools/fixed/qnn_evidence.py`。归档内每个载荷必须是根记录、被可达记录列出、从可达 tar 取出，
或由可达图描述导出的逐行 scale；核对不上的一律不收。其余规则（不以 `build/` 或工作区
状态作冻结依据）不变。

manifest 语义固定为：裸文件名是现有设备输入，`evidence/<文件名>` 是通过本仓库验收门的设备结果归档，`source/<文件名>` 是不推送到设备的宿主来源，`qnn-evidence/<文件名>` 是不经过本仓库 PASS 判定的 QNN 原始证据。`manifest_inputs()` 只返回裸文件名；其余类别由各自的读取器显式选择。`tools/common/evidence.py` 继续只处理 `evidence/`；QNN 归档使用独立的结构与哈希验证器，不能调用 `evidence.py verify` 冒充本仓库验收通过。上述语义必须同步写入 `contracts/dynamic/acceptance.md`。

当前状态：`SOURCE_COMMITTED` 可用；`HOST_SOURCE` 尚未完成 manifest 登记；`QNN_RAW_EVIDENCE` 缺失。任何依赖后两类证据的判定必须保持阻塞状态。

## 4. 场景映射

| 本仓库场景 | QNN 编码来源 | 状态 |
| --- | --- | --- |
| short decode，L=0 | C512 L0 | 已解析 |
| short decode，L=1..511 | C512 stateful | 已解析 |
| long decode，L=3968..4095 | C4096 stateful | 已解析 |
| long 前缀第 0 行 | C4096 L0 | 宿主参考生成前缀时使用（2026-12-08 裁定）；其余用途仍只作诊断与控制，不映射 formal 场景 |
| T512 prefill | 无对应编码 TSV | `ENCODING_UNRESOLVED` |

规范化 JSON 必须保存完整来源路径、来源提交、文件 SHA-256 和继承根，不能只保存最终数值。

## 5. QNN 图的量化边界

参考路线必须显式表示以下不同数据类型和量化点，不能把整张图概括成“全部 U16”：

- 图中主要激活：逐张量 `UFIXED_POINT_16`。
- `k_expand`、`v_expand` 的 attention 消费边界：编译图转换后的 `UFIXED_POINT_8`，分别从 C512/C4096 的 `converted8.tsv` 读取编码。
- 两个 RMSNorm gamma：逐张量 `UFIXED_POINT_8` 常量。
- 两个 RMSNorm bias reshape：`SFIXED_POINT_32` 常量。
- q/k/v bias：逐张量 `UFIXED_POINT_16` 常量。
- `rope_sign`、`attention_scale`、`o_in_zero`：`UFIXED_POINT_16` 常量。
- `gqa_repeat`：INDEX 常量，只校验码值、形状和消费节点，不参与仿射量化。
- 投影和 FFN 权重：逐输出行 `SFIXED_POINT_8`。

`param_encodings` 为空的是 override JSON，不是 activation TSV。`position0-constants.tsv` 只给出 gamma/bias 的低精度摘要 scale，没有 offset；权重 scale 列为 0，也没有逐行 scale。因此冻结提交只能证明常量的数据类型、形状、消费节点和部分摘要，不能恢复完整编码或码值。

机器契约必须逐项列出上述常量，并分别记录 `dtype_status`、`encoding_status` 和 `code_status`。阶段 1 允许从已登记的 FP32 原值按具名舍入策略生成 `DERIVED_CANDIDATE`，但候选编码不得写成 QNN 真值；缺 FP32 原值、完整 scale/offset 或原始码值时保持 `EVIDENCE_MISSING`。完整常量编码和码值必须在阶段 2 采集。

## 6. 编码与舍入语义

统一采用 QNN 关系：

`real = scale * (code + offset)`

量化必须表达为带名称的策略：

`code = clamp(round_policy(real / scale - offset), qmin, qmax)`

对 `UFIXED_POINT_16`，`scale` 必须是有限正数，`offset` 必须是 `[-65535, 0]` 内的整数。量化、反量化和参考节点遇到非有限输入、非法编码、溢出或未解析依赖时必须 fail closed，不得产生部分输出或提交部分状态。

编码导入器必须拒绝非法 scale/offset、重复张量、缺失继承根、继承环、来源路径或哈希不符；任一错误使整个规范化产物无效，不允许跳过坏行继续生成。

冻结提交没有提供足以裁定激活量化的舍入模式、除法精度及表达式求值次序的原始证据。因此初始策略状态为 `ROUNDING_UNRESOLVED`。参考工具可以并列执行明确命名的候选策略，例如 FP32/FP64 除法、half-away/half-even，以及 `round(real/scale - offset)` 与 `round(real/scale) - offset`；但不得自动选择命中结果并把它写成契约。

权重候选算法按现有设计裁定记录：

1. 每行输入按有限 FP32 值解释，`amax = max(abs(row))`。
2. `scale = FP32(amax / 127)`。
3. 若 `amax == 0`，或存储后的 FP32 `scale == 0`，该行 scale 为 0 且码值全为 0。
4. 否则候选码值按 float64 直接比值 `float64(weight) * 127 / float64(amax)`、half-away-from-zero 舍入，再裁剪到 `[-127, 127]`。

冻结方向文档记录了 14,909,440 个权重中 3,847 个码值相差 1，以及上述候选公式可消除差异；但原始 QNN 权重字节和舍入实验输出不在允许来源中。因此这只是 `DOCUMENTED_CANDIDATE`，资格仍为 `ROUNDING_UNRESOLVED`，直到归档字节可独立复验。审计器必须按投影输出当前权重的 scale 差异、码值差异、最大码差和差异数量；它只生成报告和候选资产，不得覆盖现有 `weights.bin`。

## 7. Linear 与 bias Add

q/k/v 路线必须按图拆成两个边界：

1. `MatMul`：INT8 权重与输入激活完成矩阵乘，结果量化到 `q_matmul_split`、`k_matmul_split`、`v_matmul_split` 各自编码。
2. `Bias Add`：反量化 MatMul 输出与对应 `UFIXED_POINT_16` bias，在实数域按图语义相加，再量化到最终 `q`、`k`、`v` 各自编码。

Linear 参考原语不得把 bias 并入点积后只量化一次。其他存在独立 Add 的节点也按同一原则建模。中间累加精度、溢出和舍入均须由具名策略控制；缺少 QNN 原始边界输出时保持未裁定。

固定路线的 KV 以编码码值存储，并与有效长度作为一个事务提交。成功调用同时提交输出、新增 K/V 和新长度；任一量化、计算、拷贝或验证失败时，输出、K/V 内容和有效长度全部保持调用前状态。参考实现、设备实现和故障注入测试均须覆盖该规则。

## 8. 独立参考与首处分歧

参考实现按规范化边界逐节点产生：张量名、形状、数据类型、scale、offset、码值摘要和可选完整码值。它首先用于验证本仓库固定编码路线的内部一致性，不把当前动态 formal 输出当作 QNN 真值。

只有 `QNN_RAW_EVIDENCE` 归档同时包含场景输入、QNN 最终输出和足以二分定位的边界张量时，工具才允许报告“与 QNN 的第一处分歧”。比较顺序按图拓扑固定，结果包含前一通过边界、首个失败边界、两侧编码和首个不同码值。证据缺失时结果必须是 `EVIDENCE_MISSING`，不能退化为与独立参考的分歧并沿用同一名称。

## 9. 性能目标与资格

`contracts/fixed/qnn_target.json` 必须把目标绑定到：

- `subject_route: qnn_aligned_fixed_a16_v1`
- 明确的设备身份和场景映射
- 明确的性能 profile
- 数值资格状态

当前动态路线的结果对该目标一律输出 `TARGET_NOT_APPLICABLE`，不能得到 `TARGET_MET` 或 `TARGET_MISSED`。

结果包中的 route 以 `build-identity.txt` 的独立 `route` 字段为准，不从文件名或任意编译标志猜测。`scripts/build.sh` 必须写入该字段，并验证 `dynamic_a16_v1` 只能使用默认构建参数，`qnn_aligned_fixed_a16_v1` 必须且只能包含路线标志 `-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16` 以及对应 profile 明确允许的参数。结果包沿用现有 `build-identity.txt` 复制链路，因此 route 与源码提交、编译参数和执行件哈希一起归档。

验收分为两套机器契约：现有 `contracts/dynamic/acceptance.json` 只验收 `dynamic_a16_v1`；新增 `contracts/fixed/qnn_aligned_acceptance.json` 只验收 `qnn_aligned_fixed_a16_v1`，包含其编码输出、编码 KV、事务提交和固定路线数值门。`summarize.py` 先读取并校验 route，再选择对应验收契约；未知 route 或 route/flags 不一致直接失败。

QNN 性能目标的判定顺序固定为：先比较结果 route 与 `subject_route`，不匹配即 `TARGET_NOT_APPLICABLE`；匹配后再检查 profile、数值资格、QNN 基线和 `alpha`，任一未冻结即 `TARGET_PENDING`；全部满足后才计算 `TARGET_MET` 或 `TARGET_MISSED`。

性能 profile 分为 `balanced` 和 `latency`。冻结 formal 报告采用自定义 burst、无 polling、未锁频，只能登记为 `legacy_burst_no_polling` 候选，不能自动成为任一正式 profile 的门线。每个正式 profile 独立冻结 `alpha`，目标上限定义为 `limit_ms = qnn_p50_ms * (1 + alpha)`；`contracts/fixed/qnn_target.json` 的 `profiles.<name>.allowed_gap` 就是该 profile 的 `alpha`，不再保留全局 `allowed_gap`，也不另存第二个 alpha 字段。冻结前该值为 `null`，判定结果为 `TARGET_PENDING`。不得沿用现有 0.10 作为未经裁定的默认值。

数值资格至少要求：route 匹配、编码完整、舍入状态已裁定、输出准确度口径已冻结。KV 是否逐字节一致必须由对应固定编码图的证据决定，不继承当前动态路线的 FP32 KV 要求。`summarize.py` 必须实际读取这些资格字段并有单元测试覆盖。

同步修改 `contracts/dynamic/acceptance.md` 和 `docs/fixed/qnn-target-collection.md`，删除把动态路线 `2e-4`、FP32 K/V 逐字节一致直接套到 QNN 固定编码路线的表述。

## 10. 实施阶段

### 阶段 0：证据与契约

- 导入并规范化所有允许的提交内编码、转换边界、节点类别和常量元数据。
- 登记宿主模型来源；实现裸设备输入、`source/`、`evidence/`、`qnn-evidence/` 的隔离解析和测试。
- 导入器对非法编码、重复张量、缺根、继承环和来源哈希不符 fail closed。
- 将性能来源改为已提交的 formal 报告，并把历史值标为未资格候选。
- 给构建身份增加显式 route，建立动态与固定路线的验收分派；使 QNN 目标判定具备 route、profile、qualification 和 `alpha` 未冻结状态。
- 输出缺失原始证据的机器可读清单。

### 阶段 1：数值参考基础

- 实现 U16/U8/S8/S32 编解码、MatMul、独立 Bias Add、完整常量库存和 K/V U8 转换边界。
- 对舍入候选、非法 scale/offset、非有限输入、零行、scale 下溢、饱和、负半值和双重量化添加测试。
- 从已登记 FP32 原值生成常量候选编码，逐项标记 `DERIVED_CANDIDATE` 或 `EVIDENCE_MISSING`。
- 实现编码 KV 存储及输出、K/V、有效长度的原子提交，并用故障注入验证失败不提交。
- 生成当前 `weights.bin` 与权重候选的逐投影差异报告，不改写现有资产。
- short/long 生成逐边界参考；prefill 明确返回 `ENCODING_UNRESOLVED`。
- 在没有 QNN 原始张量时只报告“固定路线与独立参考”的一致性。

### 阶段 2：QNN 原始证据归档

- 从受控 QNN 运行取得权重字节、所有量化常量的原始码值和完整 scale/offset、short/long 最终输出及选定边界张量。
- 归档必须绑定来源提交、图版本、设备身份、输入哈希、张量元数据和文件 SHA-256，并至少备份一份。
- 归档以 `qnn-evidence/` 登记并由专用验证器复验结构和哈希，不要求通过本仓库的动态或固定路线验收门。
- 归档登记完成后，裁定权重和激活舍入策略，定位首处分歧。
- T512 只有在取得对应编码和原始证据后才能解除 `ENCODING_UNRESOLVED`。

### 阶段 3：设备实现与性能资格

- 以显式构建标志实现 `qnn_aligned_fixed_a16_v1`，在构建身份中写入 route，不替换默认动态路线。
- 固定路线走独立验收契约；动态路线继续走现有契约，两者结果不能交叉授予资格。
- 先完成数值资格，再在同 profile 下重采 QNN 与本实现。
- 冻结 `balanced`、`latency` 的 profile 和 `alpha`，之后才允许输出性能达标结论。

## 11. 完成条件

各实施阶段按下列判据验收：

1. 规范化契约覆盖 C512/C4096 的 U16 激活、K/V U8 转换、完整常量库存、MatMul 与 Bias Add 双重量化边界。
2. 每个来源字段可追溯到固定提交内的具体文件和 SHA-256；导入异常全部 fail closed；`run_all.sh` 不依赖兄弟仓库。
3. short、long、prefill 的映射和未解析状态均为机器可读。
4. U16 合法范围、非有限输入和错误不产生部分输出；固定路线的输出、编码 KV 和有效长度满足成功原子提交、失败完全不提交。
5. 舍入、完整常量编码/码值和 QNN 原始张量缺失时，工具稳定输出对应阻塞状态，不生成伪资格结论。
6. QNN 目标只适用于固定编码路线；route/profile/qualification/alpha 按固定顺序判定，动态路线不会跨语义得到达标结论。
7. 独立参考覆盖已知边界，并有异常、饱和、零 scale、下溢、双重量化和故障注入测试。
8. 权重审计生成逐投影差异报告且不覆盖 `weights.bin`。
9. 取得并以 `qnn-evidence/` 登记 QNN 原始证据后，才能把“首处分歧定位”和“舍入已裁定”列为完成项。
