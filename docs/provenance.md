# 来源与迁移约束

本工程的代码来源固定为历史仓库
`/home/maxin/Code/QNN/QCS8550_Decoder_Quant` 的提交
`52aae82b78f806693c5601d2700bf591087a5c32`。

迁移工具只通过 `git show <commit>:<path>` 读取 Git 对象，不读取历史仓库的
工作区。源文件、目标路径和源字节 SHA-256 记录在
`artifacts/source-files.sha256`。该清单是迁移来源的事实记录，不表示所有
来源文件都会以原名进入最终仓库。

设计草案原计划引用一份同日的单 Block 性能报告，但该文件不在固定提交中。
为避免从未提交工作区补取资料，来源证据改为固定提交中实际存在的归因报告，
并与 attention、Linear、prefill 和 FFN 的晋级记录共同绑定。当前性能基线将在
本工程中根据这些已提交记录重新整理，缺失的原始文件明确标为未复验。

迁移允许的修改仅包括路径移动、去除历史代号、符号一致重命名、include 调整
和构建入口整合。DSP 算术、并行划分、预取距离、RPC 数据面和失败原子性不得在
迁移提交中改变。

## 固定输入的来源

测量口径：主机侧按完整模型语义取得目标 Block 的输入隐状态，设备侧只运行并计时
该 Block。目标是 `model.layers.12`（从 0 开始索引，即第 13 个 Decoder Block），它的
输入也就是 `model.layers.11` 的输出。以下文件和脚本都在历史仓库中，本仓库只保存
最终输入的哈希。原始 `model.safetensors` 的 SHA-256 为
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。

### 生成链

1. 语料：历史仓库提交 `828bf3b01c16acae15dd512289b3d7d02f607a98` 中的 53 个中文
   实验报告文件按清单顺序直接相连（252496 字节）；清单见该仓库
   `docs/validation/2026-12-04-qnn-phase0-34-offline/corpus-b-identity.tsv`；
2. 分词：104972 个 token，不插入特殊 token，token 文件 SHA-256
   `c4775e7473a7505a716af6434e1b837e1d1ac5ee04c56bc482850a9196f4f29f`；
3. 切片：两个相互独立的序列，位置都从 0 开始（token 区间为左闭右开）；
4. 取值：`tests/qnn_phase0/hidden_dump.cpp` 用 llama.cpp（CPU）和 F32 GGUF
   （SHA-256 `ae4731c3387298c46af8c8f699bf806bae2a4c3b75fcc0a0c8009c7c71a69342`）
   取张量 `l_out-11`，即 `model.layers.11` 的输出；llama.cpp 提交为
   `412a363c655b479279d3050d0d1c67a5733697b4`（`make_hidden.sh` 构建时强制核对，当前
   检出一致）。生成入口是 `stateful3c_x86.py`，当时的仓库提交为
   `145aecfdeb3bb3213d3faf6e30e58717c8c51fdd`。

| 本仓库文件 | 历史名称 | token 区间 | 行数 | 该段 token 清单 SHA-256 |
| --- | --- | --- | ---: | --- |
| `hidden_short.f32` | `P1.f32` | 49152 到 49664 | 512 | `8313c5fc609faaf9888e281a4e3a43cbcb3248b3cf8d08735d34f934fc269b8a` |
| `hidden_long.f32` | `P2.f32` | 53248 到 57344 | 4096 | `17f4f0d769a581288c003fe10b732cb3fee0feaebaeb9f270dcd4d07ce13e936` |

“token 清单”指该段 token ID 每行一个、末尾带换行的文本。两个隐状态文件的
SHA-256 见 `artifacts/input-sources.sha256`，模型哈希也登记在该清单中。

### 复核

2026-12-07 复核两项：生成时记录的两段 token 与语料对应区间逐项一致；用
`tests/qnn_phase0/check_hidden.py`（numpy，从原始 safetensors 做嵌入和第 0 到 11 层
前向，不经过 llama.cpp）重算后与现有文件比较，上限为相对 L2 `1e-4`。

| 文件 | 相对 L2 | max_abs |
| --- | ---: | ---: |
| `hidden_short.f32` | `6.064e-07` | `4.883e-04` |
| `hidden_long.f32` | `7.204e-06` | `4.916e-04` |

### 解释范围

- 第 0 到 11 层按 FP32 计算，输入不反映这些层量化后的误差；
- 语料只代表中文实验报告这一类文本，且不含对话模板和特殊 token；
- `hidden_next.f32` 是长序列的第 512 行（从 0 起），而 T512 prefill 提交的是短序列
  的 KV。因此 prefill 之后的那一步只检验能否消费已提交的缓存，不是同一文本的续写；
- 上述 token 文件和脚本没有复制进本仓库；历史仓库中被忽略的生成目录一旦清理，
  只能按生成链重新生成。
