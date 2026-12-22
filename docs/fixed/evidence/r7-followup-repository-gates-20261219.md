# R7 仓库布局闭环与候选准入审查

## 结论与范围

**PASS：仓库布局闭环。BLOCKED：正式生产验收，未晋级候选。**
本轮影响 common 布局检查（同时覆盖 dynamic/fixed），不改变数值表达式、量化节点、
Oracle、失败提交语义、默认构建或合同门线。未提交、未推送、未操作设备。
读取 AGENTS、sm8550 路由/共同规范、block-stability 两 route 及 R7 execution 报告；
route 附录为历史快照，正式准入以下述当前源码为准。

改动仅为 `tools/common/check_repository.py`、`tests/common/test_repository_layout.py`、
本文，以及授权的 qwen 目录迁移；辅助记录放在 `build/r7-followup-repository-gates-20261219/`。
未修改 `src/fixed`、`scripts/build.sh`、`summarize.py`、`verify_bundle.py` 或 manifest。
迁移前建立的 739 个范围外文件 SHA-256 快照复核无变化（含已有 dirty/未跟踪文件）；
不代表工作区 clean，也不替其他并行任务背书。

## 布局修复证据

OBSERVED：迁移前 `git ls-files -- src/qwen_w8a16_v2` 为空；
`git status --short --untracked-files=all -- src/qwen_w8a16_v2` 列出 13 个未跟踪文件。
目录只有普通文件，无链接或特殊节点，共 3,106,125 字节。
内容为独立 C 参考、Makefile、合成测试历史输出、CSV、生成脚本与静态 trace；
README 明示不是可直接运行的 DSP 成品，也没有真实 QNN golden 对比。
本轮没有运行其 Makefile，原测试日志仅为历史文件，不算本轮测试证据。

在排除 `.git/`、`build/` 的仓库可见文件中搜索 `qwen_w8a16_v2`，迁移前仅命中
`docs/fixed/evidence/t512-qnn-fixed-memory-stages-20261217.md:19` 的历史测试记录链接；
没有默认构建引用。原链接 `../../../src/qwen_w8a16_v2/test_results.txt` 从文档所在目录
解析也不是仓库根的 src。该用户已有文档不在本轮修改范围，保留原字节；当前有效记录为
[归档测试记录](../../../../build/r7-followup-repository-gates-20261219/qwen_w8a16_v2/test_results.txt)。
这里提供迁移映射，不声称旧文档链接已经修复。

原始布局检查 exit 1，列出该目录 13 项 `path outside common/dynamic/fixed`。
整个目录同文件系统 rename 至
`build/r7-followup-repository-gates-20261219/qwen_w8a16_v2/`，不删内容，不留 src 链接，
不加入新模型默认路线。该位置受现有 `/build/` 忽略规则保护；没有放宽规则。

另复现检查器缺陷：原 `git ls-files` 按行读取会把 Git 引号/转义当成文件名，
中文文件名和含换行文件名被 exists 检查跳过，违规路径误报 PASS。
新实现用 `git ls-files -z` 和 NUL 分隔，保留原所有路径限制。
新增回归覆盖未跟踪实验、两种特殊文件名，以及忽略归档允许而强制跟踪 build 文件仍拒绝。

## 字节保全与恢复

迁移前逐文件清单 `qwen-before.json` 已落盘后才 rename；迁移后重新读取所有文件生成
`qwen-after.json`，路径集合、大小、SHA-256 全部一致。
两个 JSON 的 SHA-256 均为
`af5332dbeb49681496e77a9d396425268ccc9e756a1cae65e15b62330aa9c9b4`。
以下清单也保存在本文，避免仅靠被忽略的 build 清单追踪原始字节：

| 文件 | SHA-256 |
| --- | --- |
| Makefile | `7648d244c9acfbdc3bf9dcc432997336186a1d58f3e9da6c4bfbceaacfcce991` |
| README.md | `a6424089654b3864e21c3115bc8805392de095767bb1be27d0f8ee2677d9d089` |
| attention_lowering.csv | `09dbd4f741abee895965b98ec34024174ec612d581682884282921f629de493d` |
| generate_schedule.py | `daecc72350c52acb742671eab417fa80e087e782c91046fbd653a22eed81f0c9` |
| hmx_tiles.csv | `43bcf0f1cd7c2b6995b8548e3ce5c36b91d24c9b457b9135b78ad4910e894600` |
| sanitizer_results.txt | `044cc0f8ffc720a940cdc5e60678b2a375e97814e007012e06a6e8bb59bb2d45` |
| tensor_encodings.csv | `19d54c1dd63f5e4e13232ef7b6cb3c85a7708c2a385fa5c05cc1a026c22e9db6` |
| test_results.txt | `13593228dfad62e4db830a865641c32b1ee7d338edc91bd354c6cbefdd45de31` |
| test_w8a16.c | `0fbf92de50c06d7d7e7ecda5008deb4709f1d955ebb2145f2da36c82b4e636f4` |
| trace_schedule.c | `38eed26c2e2ac452af0b19d211f74f222735ca4ec684f622f9a4b2cd44ca9189` |
| trace_schedule.h | `28a0ffca99a5b0544880aef970b531477c645c3d2fd39556182187bc070e0091` |
| w8a16.c | `13be8b101a2bcb124718664b1fe1494c654a2957507d9421cd1dd4273ad6a6b4` |
| w8a16.h | `933dcbcd33f0d27b67cbfc44f0c4462238881f4ce5c5ab9817f983f48c620cce` |

恢复命令（WSL 仓库根执行；**本轮未执行**；恢复后会再次触发布局拒绝）：

```bash
python3 - <<'PY'
import json
import sys
from pathlib import Path
archive = Path('build/r7-followup-repository-gates-20261219')
sys.path.insert(0, str(archive.resolve()))
from archive_qwen import inventory
source = archive / 'qwen_w8a16_v2'
target = Path('src/qwen_w8a16_v2')
expected = json.loads((archive / 'qwen-before.json').read_text())
assert not target.exists() and not target.is_symlink(), 'refuse overwrite'
assert inventory(source) == expected, 'archive changed'
source.rename(target)
assert inventory(target) == expected, 'restore mismatch'
print('PASS: restored all 13 files')
PY
```

归档为本地可逆保存，不是已登记的外部模型/设备证据；manifest 未修改。
不要清理此 build 目录。没有声称远端备份或正式归档分发完成。

## 正式 acceptance 只读审查

OBSERVED：`tools/common/summarize.py:103` 的 `check_build` 是当前 build 门：

1. `source_commit` 必须是 40 位小写十六进制；两侧 flags 必须存在。
2. dynamic 不允许 `-DDECODER_BLOCK_`；fixed 对 DSP/host 分别抽取此类宏，
   必须精确等于单元素 `[-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16]`，包括顺序和数量。
   因而 TURBO、T512、COPY4 等候选宏会被拒绝。构建脚本允许构建不等于正式验收允许。
3. 要求唯一 build.sh 哈希及路线必需源码记录；所有记录在仓库前缀内的源码必须匹配
   `git show <source_commit>:<path>` 的 SHA-256，缺失文件同样拒绝。
4. 实际运行 host/skel 输入哈希必须与 build identity 对应；输入另由 manifest 门绑定。

`scripts/build.sh:405` 写 HEAD 和实际源码哈希，不拒绝 dirty 构建。
checker 没有直接检查全仓 `git status`：**拒绝的是记录的构建源码偏离 commit**，
无关文档 dirty 并不因此拒收；未完整记录的依赖也不能由此宣称已验证。
`verify_bundle.py:68` 检查 bundle 完成性和文件，不替代正式 build 门。
fixed 数值 JSON 没有候选 flags 白名单，当前限制在 checker；仅修改 JSON 不能完成准入。

本轮只读调用原 `check_build`，读取现存 `final-decode`，得到
`build flags differ from the route`。该 identity SHA-256 为
`3c4573d4fb49f4b5448bb22791e9165cc361310aa58e84a47d3ef423f6a694d9`，
source_commit 为 `7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`。
独立逐项核对其 29 个仓库源码记录，28 个不匹配该 commit（含不存在的已记录文件），
完整路径列表见 `review-gates.json`。没有替换 flags 来让正式 checker 越过首个失败，
没有重写 identity 或伪造 commit；这是第二道门的独立证据，不是另一次正式全验收。

## 可审阅候选准入方案（提案，未实施）

建议两阶段、两个独立结论，保留现有正式入口及 FAIL：

| 门禁 | 具体准入要求 | 当前归属/状态 |
| --- | --- | --- |
| 候选冻结 | 独立 candidate ID；完整 DSP/host flags、源码快照逐文件 SHA、真实 base commit、差异文件与新文件、构建工具/SDK、host/skel 和参考哈希；dirty 明示，不冒充 clean | repo 可处理；当前历史 identity 仅作审查输入 |
| 开关审查 | 以本轮 `review-gates.json` 完整 flags 数组为 R7 历史提案输入，逐宏审查依赖、互斥、数值/资源影响；固定精确列表，拒绝未知/重复/缺失/两侧不符；profile/dump 与性能样本分开 | repo 待主线审阅，不自动认可全部历史 flags |
| 候选判定 | 将来新增独立候选入口/候选配置，输出 `candidate_review` 与 `production_acceptance` 两个字段；即使候选通过，未获正式批准仍为 BLOCKED | repo 后续任务，本轮只交付设计 |
| 源码闭环 | 候选必须能从真实 base 加归档差异重建全部记录字节；正式发布由有权限维护者真实提交已审阅变更，在干净独立 checkout 重新构建采集；禁止改旧 identity 冒充新构建 | repo 可处理；本轮无提交授权，不执行 |
| 正式配置审批 | 另起可审阅变更，明确 candidate 到正式配置的映射和批准记录，再决定正式 checker 是否支持该精确配置；保持原数值阈值与旧默认拒绝行为 | repo 待批准，不自动改合同/白名单 |
| 正反例回归 | 默认仍可验收；额外宏、重复宏、错误 route、dirty 已记录源码、丢失依赖、错误 host/skel、篡改输入必须失败；候选通过不得产生 production PASS | repo 可实现；本轮未新增 acceptance 行为 |
| 正确性与隔离 | 独立 Oracle、失败不提交、short/long 正式六轮与 KV、T512 节点/接续；dynamic 默认反汇编隔离；冻结原门线 | 主线 RMS/运行时负责，本轮不重跑 |
| 性能证据 | 同设备/工作点、温度、输入、精度和测量边界的完整调用 wall；无插桩 A/B，保留每轮、失败与 identity；不拼接独立 p50 | 主线设备负责，本轮 N/A |
| 17 节点 HTP | 真实目标 HTP 节点输出、编码/形状/节点映射、输入模型与工具身份、SHA 与获批 manifest 登记；CPU 40 张量或 x86 emulator 不替代 | 外部采集依赖 BLOCKED |
| 栈与高水位 | 每线程合法 stack base/size、完整调用及错误路径高水位、外部运行库帧上界和余量；查询 -1 仍未知 | 外部 SDK/设备可观测性依赖 BLOCKED |

DERIVED：移走实验目录和修复文件名读取只能关闭 repo 布局门；不能解除上述 flags、
源码身份、真实 HTP 或完整栈门。UNKNOWN：本轮未核实新的设备证据或主线 RMS 后续状态。
历史 `final-decode-summary/verdict.tsv` 仍为 build FAIL / acceptance FAIL；数值 PASS 不替代总门。

## 实际命令与结果

以下从 WSL 仓库根执行；初次迁移/审查脚本使用排他新建记录，不能原地重复执行覆盖证据。

```bash
python3 tools/common/check_repository.py
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest common.test_repository_layout.RepositoryLayoutTest.test_untracked_experiment_and_quoted_paths_are_rejected
python3 build/r7-followup-repository-gates-20261219/archive_qwen.py
python3 tools/common/check_repository.py
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest -v common.test_repository_layout
python3 build/r7-followup-repository-gates-20261219/review_gates.py
```

- 修复前：checker FAIL（13 个路径）；新增特殊文件名回归 FAIL（2 个 subtest），复现缺陷。
- 修复后：checker PASS；布局测试 7/7 PASS；逐文件迁移核验 13/13 PASS。
- 只读门审查 PASS（成功复现预期拒绝，不是正式 acceptance PASS）；范围外 739 文件保持一致。
- 日志：`migration.log`、`check_repository.log`、`test_repository_layout.log`、`review-gates.log`；
  清单：`qwen-before.json`、`qwen-after.json`、`protected-before.json`、`review-gates.json`，均在上述 build 目录。
- N/A：DSP 编译与 dynamic 反汇编比较，本轮未改生产源码/构建链。
- NOT RUN：正式设备重采集、性能、模型质量、完整 acceptance 重跑；本轮仅仓库布局与只读门审查。
- BLOCKED：生产晋级；外部 17 节点 HTP 与完整 runtime stack/high-water 依赖仍未解除。
