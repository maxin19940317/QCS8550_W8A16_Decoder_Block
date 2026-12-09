# 软件设计说明书 v1.2 更新设计

## 目标

以兄弟仓库 `QCS8550_Decoder_Quant` 的
`2026-12-04-qcs8550-quant-decoder-software-design-v1.1-external-review.docx`
为模板，在本仓库生成 v1.2 外部评审版。文档面向未参与项目的架构、算法、系统和
测试人员，说明当前单量化 Decoder Block 的实际设计、验证结论和证据边界。

## 内容边界

- 只把当前 `HEAD` 已提交行为和 `artifacts/manifest.sha256` 已登记证据写成既成事实；
- 工作区未提交的 HMX probe 只可列为后续工作，不得表述为已实现或已验证；
- 设备结论必须绑定归档、提交、设备身份和判定契约；
- 性能按场景报告完整调用 wall，不换算为完整模型 token 吞吐；
- 动态 W8A16 默认路线与 QNN 对齐固定编码路线分开陈述，资格不得互借；
- 模型质量、锁频、功耗、热稳定性和持续运行保持未测。

## 文档策略

采用继承式修订：保留 v1.1 的封面、外部评审定位、14 章结构、附录、表格风格、
页眉页脚和目录体系，在原位置更新内容。输出文件为
`docs/design/2026-12-08-qcs8550-quant-decoder-software-design-v1.2-external-review.docx`。

主要更新如下：

1. 将总体状态改为动态 W8A16 默认路线已完成短 KV、长 KV 和 T512 prefill formal
   验收，时间数据因未锁频仍为 ADVISORY；
2. 用当前 FastRPC 会话、DSP 常驻 KV、失败原子性和 Host staging 语义替换旧 QNN
   图执行数据流；
3. 写明默认 HVX attention 预取、历史达到 64 行时四 worker attention、四 worker
   投影、8-token prefill 和 prefill FFN 四 worker；
4. 用提交 `ee5770b` 的 formal 结果更新正确性、KV 和性能章节；
5. 将 QNN 章节改为独立对标与固定编码研究状态，记录证据已限定权重、常量和编码，
   第一处分歧位于 `rms1`，T512 编码仍未解决，路线状态为 `NOT_READY`；
6. 在风险、检查表和证据边界中删除已经闭合的问题，保留模型质量、锁频、功耗、热、
   QNN 内部算法和固定路线 T512 等未决项。

## 事实来源

正文数字和状态以本仓库的契约及已提交报告为准，主要包括：

- `contracts/common/decoder_block.md`、`activation_format.md`、`weight_format.md`；
- `contracts/dynamic/acceptance.md`、`qnn_aligned_numeric.md`；
- `docs/common/evidence/migration-report.md`、`qnn-evidence-adjudication.md`；
- `docs/performance-baseline.md`、`docs/provenance.md`；
- `artifacts/manifest.sha256`。

## 验证

- 检查文档中的提交号、归档哈希、场景范围、性能值和门值与来源逐项一致；
- 检查 DOCX 无意外修订、批注、损坏关系或丢失样式；
- 更新目录字段并渲染最终 DOCX，逐页检查分页、表格换行、字体、页眉页脚和裁切；
- 对无法通过捆绑渲染器完成的环境限制，使用本机 Word 导出 PDF，并明确记录限制。
