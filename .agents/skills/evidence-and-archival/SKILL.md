---
name: evidence-and-archival
description: Use when packaging experiment outputs, registering or verifying entries in artifacts/manifest.sha256, reconciling archives against evidence reports, protecting evidence directories before cleaning build/, or re-deriving numbers quoted in docs. Not for judging numerical gates, performance verdicts, or changing implementation code.
---

# 证据归档、身份绑定与对账

## 职责与边界

本 Skill 负责让一份实验结果**可被第三方复算**，并让仓库里的归档、报告与文档数字保持一致。覆盖：

- 把原始输出、源码快照与执行件打包，并登记到 `artifacts/manifest.sha256`；
- 校验已登记归档的身份链与完整性；
- 对账：归档 ↔ 证据报告 ↔ 契约/文档引用；
- 清理 `build/` 前保护证据目录；
- 复算文档中引用的数字，修正口径表述。

不覆盖：数值门判定（见 [numerical-accuracy-comparison](../numerical-accuracy-comparison/SKILL.md)）、仓库路线的性能结论与晋级（见 [block-optimization](../block-optimization/SKILL.md)）、官方 QNN 性能目标的采集、复算与晋级（见 [qnn-performance-collection](../qnn-performance-collection/SKILL.md)）、实施与构建（见 [block-stability](../block-stability/SKILL.md)）、官方 QNN 执行映射分析（见 [qnn-htp-replication](../qnn-htp-replication/SKILL.md)）。本 Skill 不修改实现代码，也不定义或放宽门线。

## 1. 归档登记链路

正式结论的归档链路是：设备采集 → 结果包 → `summarize.py` 按契约判定 → `tools/common/evidence.py` 打包 → 人工登记 `artifacts/manifest.sha256` → `evidence.py verify` 复验。任一环节缺失时，结论只能降级为探索观察。

- 外部 model、weights、state 与 device-output 文件只有在其 SHA-256 与 `artifacts/manifest.sha256` 匹配时才被接受；未登记的外部输出不得包装成正式 reference。
- 归档位置与命名沿用仓库既有约定：设备证据在 `artifacts/qnn-evidence/<name>.tar.gz`，源码快照在 `artifacts/source/<name>-<date>.tar.gz`。
- 原始 profile 记录不经过 `evidence.py` 判定，只归档到仓库外路径，并在 `docs/performance-baseline.md` 登记 SHA-256。
- 登记是人工步骤：写错哈希或路径会让后续 `verify` 失败，且不会有自动提示。

## 2. 身份绑定

每份证据至少记录以下适用字段；不适用时明确写明，不要留成含义不清的空值。

| 类别 | 必需信息 |
| --- | --- |
| 目标 workload | graph/context 身份、block/config、KV 长度、token 数、stateful/reset、输入列表 |
| 外部数据 | hidden/state/weights/constants/mask/position tensors 的来源和 SHA-256 |
| QNN 软件 | SDK/runtime 版本；实际执行文件（`qnn-net-run`、`libQnnHtp.so`、`libQnnSystem.so`、HTP stub、HTP skel）的 SHA-256 |
| 设备 | 型号/SoC、DSP/HTP 版本、固件/build fingerprint、transport 选择；序列号按既有流程脱敏或只存 SHA |
| 仓库实现 | route、源码/build identity、编译开关、host 与 skel 哈希、输入 manifest 身份 |
| 采集条件 | 完整命令、profiling level/options、warm-up/repeats、DCVS、client vote/burst、锁频状态和采集时间 |
| 结果 | 原始输出路径、文件哈希、解析器/工具版本、派生统计的公式与过滤规则 |

分层绑定顺序：对象一致 → runtime 一致 → 设备一致 → 实验条件一致 → 归档完整。身份不完整时降级结论等级：可以描述“观察到的样本”，不可宣称是目标版本的确定映射或可复现基线。QNN 侧的补充判定见 [evidence-identity.md](../qnn-htp-replication/references/evidence-identity.md)。

## 3. 归档与报告对账

对账是**快照动作**，工作区仍在推进，每次使用都重新做：

1. 列举 `artifacts/manifest.sha256` 中登记的全部归档条目。
2. 列举 `docs/common/evidence/`、`docs/dynamic/evidence/`、`docs/fixed/evidence/` 下的报告。
3. 报告与归档的对应以**报告内登记的 SHA-256** 与 manifest 核对为准，不以文件名推断。
4. 分类处理：

| 情况 | 判定 | 处理 |
| --- | --- | --- |
| 有归档、有报告、SHA 可核对 | 可复算 | 可作为已有结论引用 |
| 有归档、无对应报告 | 结论未沉淀 | 只能作为可复算的原始证据，**不能**当作已有结论；先复算或补写报告 |
| 有报告、无对应归档 | 数字不可复算 | 标为缺口；不得据报告数字声称可复现 |
| 有归档与报告但 SHA 不匹配 | 身份不一致 | 分开报告，不合并周期或性能数据 |

按文件名 token 交集做的自动匹配只是筛查启发式，含假阳性与假阴性；结论必须回到 SHA 核对。

## 4. 清理 `build/` 前的保护

`build/` 全部被 `.gitignore` 忽略，删除不可逆。保护清单必须同时覆盖三类对象：

1. `scripts/`、`tests/`、`tools/`、`src/` 中硬编码引用的目录（含前缀引用，例如同一实验的多个变体目录）。
2. git worktree 与嵌套仓库克隆。直接 `rm` 会破坏 git 元数据，必须用 `git worktree remove`。
3. 被 `docs/` 或 `contracts/` 证据文档引用、但未在 `artifacts/manifest.sha256` 登记的目录。这类是隐藏风险：脚本零引用、仅文档引用，删除后文档中的实测数字与路径无法复算。

补充规则：

- 顶层 `*.tar.gz` 默认视为未归档证据予以保留。
- 保护清单**不可硬编码复用**：目录名随实验推进变化，每次都要重新交叉扫描「源码引用 ∪ 文档引用 ∪ manifest 未登记」三者再定保护集。
- 执行前先出清单并逐项确认；优先 dry-run。

## 5. 复算文档数字

报告中的 SHA、表内数字与计数口径必须能从归档复算。

1. **先确认归档文件在本机可访问**，并校验 SHA-256 与 `artifacts/manifest.sha256` 一致。登记不等于文件在本机：manifest 登记项与磁盘文件可能不一致（部分归档只登记哈希，文件在仓库外备份）。缺失时明确报告“不可复算”并指出外部备份位置，不得改用其他数字、跳过校验或改用相邻归档。
2. 从归档解压所需成员到 `build/` 下的**全新目录**；目标已存在时不得覆盖。本仓库 PATH 中的 `tar` 不是 GNU tar，标准 flag 会被误解析，统一用 `python3` 的 `tarfile` 模块列出与提取。
3. 复算时写清过滤口径：统计范围、字段映射、去重方法、分母定义。口径不写清的数字视为不可复算。
4. 同一对象可能存在多种口径（例如按 resource flag 聚合的 cycles 与 profile 记录的 node cycles）。报告必须说明用的是哪一种，并明确不同口径不可相加、换算或直接比较。
5. 发现口径表述有误时：**修正表述并追加修正记录小节，不改写历史数字**。修正记录要写明原表述、正确口径、复算方法与归档哈希。
6. 复算一致的部分也要写明，避免下次重复怀疑。

## 6. 可用工具

- `tools/common/evidence.py`：打包与 `verify` 复验正式验收记录。
- `tools/common/verify_bundle.py`：结果包校验。
- `tools/fixed/qnn_evidence.py`：QNN 证据归档的身份链与完整性校验（`verify`）。
- `tools/common/summarize.py`：按契约判定结果包；本 Skill 只使用其产物，不在此判门。

使用前先读脚本确认参数与副作用；生成物只写 `build/`。

## 停止条件

- 归档未登记或哈希与 manifest 不匹配；
- 报告数字无法从归档复算，且结论依赖该数字；
- 清理操作会删除被文档引用但未归档的证据目录；
- 命令将覆盖已有 build 数据或破坏 worktree/嵌套克隆。

## 交付格式

- **范围**：涉及的归档、报告、目录与时间点。
- **身份**：route、build/source、设备、输入与归档的哈希绑定情况。
- **对账结果**：可复算 / 结论未沉淀 / 数字不可复算 / 身份不一致 的分类计数与清单。
- **缺口与风险**：未登记归档、未复算数字、清理影响面。
- **不可外推**：说明本次对账不能证明的数值、性能或模型质量结论。
