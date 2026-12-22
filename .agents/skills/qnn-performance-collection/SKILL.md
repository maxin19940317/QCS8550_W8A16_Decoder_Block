---
name: qnn-performance-collection
description: Use when collecting, reproducing, verifying, or promoting official QNN performance targets (short / long / T512 prefill) for qnn_aligned_fixed_a16_v1, including protocol readiness checks, timing-scope recomputation from steps.tsv, archive registration, and baseline_ms promotion in qnn_target.json. Not for analysing QNN HTP execution mapping, for optimising repository routes, or for judging numerical gates.
---

# QNN 官方性能目标的采集、复现与晋级

## 职责与边界

本 Skill 负责让"官方 QNN 在某个场景下的耗时与性能档位"成为**可复算、可晋级**的结论。覆盖：

- 采集前的协议与能力就绪检查；
- 计时口径的复算（从归档的 `steps.tsv` 还原 p50/min/max）；
- 归档、登记与复验；
- `contracts/fixed/qnn_target.json` 的晋级条件。

不覆盖：

- QNN HTP 执行映射、optrace/skel 分析 → [qnn-htp-replication](../qnn-htp-replication/SKILL.md)
- 数值门判定与首处分歧定位 → [numerical-accuracy-comparison](../numerical-accuracy-comparison/SKILL.md)
- 仓库路线的优化假设与晋级 → [block-optimization](../block-optimization/SKILL.md)
- 通用归档对账、build 清理保护 → [evidence-and-archival](../evidence-and-archival/SKILL.md)
- 实施与构建 → [block-stability](../block-stability/SKILL.md)

采集**执行**在兄弟工程 `QCS8550_Decoder_Quant` 完成；本仓库不增加 QNN 转换或运行流程，只做协议、登记、判定与复算。

## 1. 前置条件检查（任一不满足即停止）

按顺序核对，全部通过才允许进入采集。核对对象是机器可读契约，不是文档描述。

1. **协议签核覆盖目标场景**。读 [qnn_collection.json](../../../contracts/fixed/qnn_collection.json)：
   - `status` 为 `FROZEN` 且 `formal_collection_ready` 为 `true`；
   - 顶层 `signoff.scenes` 或 `long_collection.signoff.scenes` 包含目标场景；
   - `scenes.<场景>.status` 不是 `Q3_PENDING` 之类的未决状态；
   - `profiles.<档位>.scenes` 包含目标场景（`latency` 当前为 `null`）。
2. **场景绑定完整**。该场景必须有 `collector_sha256`、`numeric_reference_identity_sha256`、`device`（product/arch/fingerprint/serial_sha256）、对应 hidden 的 SHA-256。缺任一项则数据无法绑定身份。
3. **数值门已裁定**。[qnn_aligned_acceptance.json](../../../contracts/fixed/qnn_aligned_acceptance.json) 的 `numeric` 覆盖该场景，且 [qnn_target.json](../../../contracts/fixed/qnn_target.json) 中该场景的 `qualification.numeric` 不是 `PENDING`。门未裁定就无法判定数值合格。
4. **图与 runner 能力满足场景语义**。T512 特有：
   - QNN T512 图输出 hidden、K 和 V，**不得**用仅输出 hidden 的旧 T128 slice 时间代替；
   - Host 一次提交 512 行 K/V，并把有效长度从 0 原子推进到 512；
   - 紧接一次 decode，证明能消费该缓存并把有效长度推进到 513；
   - KV 容量与编码符合 [prefill KV 契约](../../../docs/fixed/specs/2026-12-10-qnn-prefill-kv-contract.md)（容量 4096、编码 profile `c4096`）。
5. **步骤 C smoke 已通过**且绑定本轮二进制身份。
6. **设备身份匹配**。`device.fingerprint`、`serial_sha256` 与契约一致；显式指定 transport。
7. **归档目标可写**。本 Skill 采用仓库内归档 `artifacts/qnn-evidence/`（与 12-16/12-17 的 fixed-p2 系列一致）。`docs/fixed/qnn-target-collection.md` 中"归档保存在仓库外并做第二份备份"是另一类历史约定；两者并存时以报告内登记的 SHA-256 为准。

## 2. 计时口径（复算与判定的唯一依据）

口径以 `qnn_collection.json` 的 `collection` 段为准，不要从报告文字反推：

| 项 | 值 |
| --- | --- |
| 模式 | `formal` |
| 时钟 | `host_monotonic` |
| 起点 | `before_per_call_input_preparation`（每次调用准备输入前） |
| 终点 | `after_caller_output_kv_and_length_commit`（调用方输出、KV 写槽与有效长度提交完成后） |
| 每次重复 | `sum_measured_call_intervals`（先对本次重复内全部合法调用求和） |
| 预热 / 采样 | 1 次预热 + 5 次正式重复 |
| 统计量 | `p50_ms`、`min_ms`、`max_ms` |
| 未锁频 | 结果分类为 `ADVISORY` |

场景调用定义（`scenes.<场景>.calls`）：

- `short`：capacity 512，0→512，`measured` 段 512 次 rows=1 调用。
- `long`：capacity 4096，3968→4096，`measured` 段 128 次 rows=1 调用。
- `prefill`：capacity 4096，`measured` 段 1 次 rows=512 调用，另有 `next` 段 1 次 rows=1 调用；**prefill 与 next 分别报时**，prefill 的 p50 用 T512 那一次调用。

计时窗外（不得计入）：输入文件读取、会话建图、初始 KV 装载、重复间重置、仅供校验或归档的额外副本、写盘。交付输出所需的拷贝计入。

正式样本排除规则：缺步、重复步、时间重叠、失败调用、提交后长度异常的重复，都不能计为正式样本。

## 3. 复算（从归档还原报告数字）

1. 确认归档在本机可访问并校验 SHA-256 与 `artifacts/manifest.sha256` 一致。**登记不等于文件在本机**：先核对文件存在性，缺失时明确报告"不可复算"并指出外部备份位置，不得改用其他数字或跳过校验。
2. 解压到 `build/` 下的全新目录；目标已存在时不得覆盖。本仓库 PATH 中的 `tar` 不是 GNU tar，标准 flag 会被误解析，统一用 `python3` 的 `tarfile` 模块列出与提取。
3. 读 `capture/<scene>/sequence/process1/out/steps.tsv`：

   ```text
   # load_phase_wall_ms 500.528
   repetition  position  graph  wall_us  cpu_us  T  start_ns  end_ns  length  ok
   ```

   首行注释是装载阶段耗时，不计入。`repetition` 为重复号（预热通常为 0），`ok` 标记调用是否成功，`length` 是提交后有效长度。
4. 按场景调用定义筛选 `measured` 段：按 `repetition` 分组，对每组内合法调用的间隔求和得到该重复的总时长；预热重复排除；再对 5 次正式重复取 p50、min、max。优先用 `start_ns`/`end_ns` 差值；用 `wall_us` 时注意其已是取整值。
5. 校验样本合法性：每组步数与场景定义一致、`ok` 全为真、`length` 连续且终值符合 `final_length`、时间区间不重叠。
6. 数值侧用既有工具复算，不要手算：short 用 `python3 tools/fixed/check_qnn_short_numeric.py --formal <归档> <reference_dir>`。prefill 的数值复算入口以仓库当前实现为准；没有对应工具时明确标为"未复算"，不得用手工摘录替代。
7. 复算报告要写清口径：筛选条件、求和顺序、统计量定义、排除的样本及原因。口径不写清的数字视为不可复算。

## 4. 归档与登记

1. 归档至少包含：逐步计时（`steps.tsv`）、`identity.txt`、输出张量与 `outputs.sha256`、命令与 `files.sha256`、`freeze.txt`、协议文件、`state_before/after`、环境记录。
2. 打包为 `artifacts/qnn-evidence/<name>.tar.gz`。
3. 计算 SHA-256，以 `<sha256>  qnn-evidence/<name>.tar.gz` 登记到 `artifacts/manifest.sha256`。登记是人工步骤，写错会让后续复验失败且无自动提示。
4. 用 `tools/fixed/qnn_evidence.py verify` 复验身份与完整性。
5. 报告写入 `docs/fixed/evidence/`（单路线）或 `docs/common/evidence/`（跨路线对照），并登记归档哈希、兄弟工程提交、SDK、图哈希、设备身份。文档中不粘贴原始输出。
6. 建议同时保留一份仓库外备份，并记录两份哈希一致。

## 5. 晋级 `qnn_target.json`

只有同时满足以下条件才可晋级，缺一不可：

1. 该场景完成前置条件检查，数值通过已冻结门，归档复验通过；
2. `qualification` 的 `identity`、`numeric`、`collection` 三项均为 `PASS`；
3. `evidence` 指向已登记归档；
4. `qualified` 改为 `true`；
5. `baseline_ms` 填归档中**五次正式重复的 p50**，不使用最小值、单次值或 kernel 时间；
6. 该性能档的 `allowed_gap` 已冻结。

`allowed_gap` 为 `null` 时，场景上限 `baseline_ms × (1 + allowed_gap)` **不可计算**，不得声称达成或未达成目标。`policy` 为 `informational_until_qualified` 时，未取得资格的候选值不得填入正式性能档。

`legacy_candidates` 不属于任何正式性能档，保留历史标签，不参与晋级。

## 6. 停止条件

- 协议未签核该场景，或场景状态仍为未决（如 `Q3_PENDING`）；
- 数值门未裁定，或该场景 `qualification.numeric` 为 `PENDING`；
- 场景绑定缺 collector / 参考身份 / 设备 / hidden 哈希；
- 图或 runner 不满足场景语义（例如用旧 T128 slice 时间代替 T512 完整调用）；
- 归档未登记、哈希与 manifest 不匹配，或文件不在本机；
- 计时样本不合法（缺步、重复步、时间重叠、失败、长度异常）；
- 采集会覆盖已有 build 数据，或需要在本仓库新增 QNN 运行流程。

## 7. 交付格式

- **范围**：场景、性能档、route、归档与时间点。
- **前置检查**：逐项通过/未通过及依据字段。
- **身份**：协议、SDK、图 context、runner、collector、设备、hidden 与归档的哈希绑定。
- **计时结果**：每次重复的总时长、p50/min/max、样本合法性检查、是否 ADVISORY。
- **数值结果**：使用的复算工具、门线来源、超限行数。
- **晋级状态**：三项资格、`baseline_ms`、`allowed_gap`、是否可晋级。
- **缺口与不可外推**：未复算项、未裁定门线、不能推出的结论（其他场景、模型质量、持续运行、功耗）。

## 8. 场景状态快照（2026-12-17，使用前重新核对契约）

| 场景 | 协议 | 数值门 | `qnn_target.json` |
| --- | --- | --- | --- |
| short / balanced | 已签核 | 已冻结 | `qualified: true`，`baseline_ms` 2181.915213 |
| long / balanced | 已签核（`long_collection`） | 已冻结 | `qualified: true`，`baseline_ms` 2679.736771 |
| prefill / balanced | **未签核**（`Q3_PENDING`） | **未裁定** | 三项资格 `PENDING`，`baseline_ms` 为 null |
| 全部 / latency | `profiles.latency` 为 `null` | — | 三场景均 `PENDING` |

两个档的 `allowed_gap` 均为 `null`。prefill 的独立参考已有候选（[q3-prefill-reference-candidate](../../../docs/fixed/evidence/q3-prefill-reference-candidate.md)），但 T512 侧不能复用现有单 token C++ 参考，位置 512 的 decode 半边可复用且已逐码验证。
