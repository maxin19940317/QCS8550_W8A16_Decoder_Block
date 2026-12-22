# 2026-12-16 / 12-17 证据索引

本文是 2026-12-16 的仓库快照索引，只列报告与归档入口，**不复制**门值、结论数字或状态判定；结论一律以各报告原文为准。身份绑定规则见 [evidence-identity.md](evidence-identity.md)；归档与报告的对账规则、manifest 登记与 build 清理保护见 [evidence-and-archival](../../evidence-and-archival/SKILL.md)。

使用前必须重新列举 `docs/common/evidence/`、`docs/dynamic/evidence/`、`docs/fixed/evidence/` 与 `artifacts/manifest.sha256`：fixed 路线的实验与报告仍在推进，本索引会落后。

## 按问题加载（common/evidence）

| 当前问题 | 报告 | 归档（`artifacts/qnn-evidence/`） |
| --- | --- | --- |
| QNN 长 KV K5 graph-node 级 HMX/HVX 参与与计数口径 | [K5 optrace 复算](../../../../docs/common/evidence/qnn-c4096-k5-optrace-review-20261216.md) | `qnn-fixed-p2-rope-mul-cache-interleaved-20261216.tar.gz` |
| QNN 与 fixed 当前 P2 路线交错对照 | [当前 P2 交错复测](../../../../docs/common/evidence/qnn-aligned-fixed-p2-current-interleaved-20261216.md) | `fixed-p2-qnn-interleaved-current-20261216.tar.gz` |
| AV 输出 fast-code | [AV fast-code](../../../../docs/common/evidence/qnn-aligned-fixed-p2-av-fast-code-20261216.md) | `fixed-p2-av-fast-code-abba-20261216.tar.gz` |
| AV head-pair gather | [AV head-pair](../../../../docs/common/evidence/qnn-aligned-fixed-p2-av-headpair-abba-20261216.md) | `fixed-p2-av-headpair-abba-20261216.tar.gz` |
| AV 概率和融合 | [AV psum fused](../../../../docs/common/evidence/qnn-aligned-fixed-p2-av-psum-fused-20261217.md) | `fixed-p2-av-psum-fused-abba-20261217.tar.gz` |
| AV 列和缓存 | [AV sum cache](../../../../docs/common/evidence/qnn-aligned-fixed-p2-av-sum-cache-20261216.md) | `fixed-p2-av-sum-cache-abba-20261216.tar.gz` |
| fixed QK 四行归约 | [QK reduce4](../../../../docs/common/evidence/qnn-aligned-fixed-p2-qk-reduce4-20261216.md) | `fixed-p2-qk-reduce4-abba-20261216.tar.gz`、`qnn-p2-formal-reduce4-20261216.tar.gz` |
| 合并 projection dispatch | [proj batch](../../../../docs/common/evidence/qnn-aligned-fixed-p2-proj-batch-exploratory-20261216.md) | `fixed-p2-proj-batch-abba-exploratory-20261216.tar.gz` |
| 投影 FP32 重定标 | [proj fp32q](../../../../docs/common/evidence/qnn-aligned-fixed-p2-proj-fp32q-20261216.md) | `fixed-p2-proj-fp32q-20261216.tar.gz` |
| 投影倍率缓存 | [proj multiplier cache](../../../../docs/common/evidence/qnn-aligned-fixed-p2-proj-multiplier-cache-20261216.md) | `fixed-p2-proj-multiplier-cache-abba-20261216-v2.tar.gz` |
| RoPE 重复右操作数缓存 A/B | [RoPE mul cache A/B](../../../../docs/common/evidence/qnn-aligned-fixed-p2-rope-mul-cache-abba-20261216.md) | `fixed-p2-rope-mul-cache-abba-20261216.tar.gz` |
| RoPE 缓存交错复测 | [RoPE 交错复测](../../../../docs/common/evidence/qnn-aligned-fixed-p2-rope-mul-cache-interleaved-20261216.md) | `qnn-fixed-p2-rope-mul-cache-interleaved-20261216.tar.gz` |
| RoPE 子阶段 profile | [RoPE op profile](../../../../docs/common/evidence/qnn-aligned-fixed-p2-rope-op-profile-20261216.md) | `fixed-p2-rope-op-profile-20261216.tar.gz` |
| fixed gate/up 投影切 HMX | [HMX FFN R1](../../../../docs/common/evidence/qnn-aligned-fixed-hmx-ffn-r1-20261216.md) | 本快照未见同名归档 |

## 按问题加载（fixed/evidence）

| 当前问题 | 报告 |
| --- | --- |
| T512 AV 前缀和探索 | [t512-av-prefix-smoke](../../../../docs/fixed/evidence/t512-av-prefix-smoke-20261216.md) |
| T512 七投影全尺寸探针 | [t512-full-project-probe](../../../../docs/fixed/evidence/t512-full-project-probe-20261216.md) |
| T512 后 position 512 逐码复验 | [t512-next-exact](../../../../docs/fixed/evidence/t512-next-exact.md) |
| T512 G1 softmax 真机探针 | [t512-softmax-g1](../../../../docs/fixed/evidence/t512-softmax-g1.md) |
| Q3 T512 独立参考候选 | [q3-prefill-reference-candidate](../../../../docs/fixed/evidence/q3-prefill-reference-candidate.md) |
| QNN HTP short P1 的 SysMon 利用率 | [qnn-htp-sysmon-utilization-rerun](../../../../docs/fixed/evidence/qnn-htp-sysmon-utilization-rerun-20261215.md) |
| 静态激活尺度敏感性（CPU 研究） | [static-scale-sensitivity](../../../../docs/fixed/evidence/static-scale-sensitivity.md) |
| QNN 原始证据裁定 / 权重候选审计 / 宿主参考 | [qnn-evidence-adjudication](../../../../docs/fixed/evidence/qnn-evidence-adjudication.md)、[qnn-weight-candidate-audit](../../../../docs/fixed/evidence/qnn-weight-candidate-audit.md)、[qnn-fixed-reference-report](../../../../docs/fixed/evidence/qnn-fixed-reference-report.md) |
| fixed HMX 真机探针 | [hmx-fixed-probe](../../../../docs/fixed/evidence/hmx-fixed-probe.md) |

## 已登记归档但本快照未见对应报告

以下归档在 `artifacts/manifest.sha256` 的 `qnn-evidence/` 下登记，但 `docs/common/evidence/`、`docs/dynamic/evidence/` 与 `docs/fixed/evidence/` 中未见主题对应的报告。它们只能作为可复算的原始证据，**不能**当作已有结论引用；使用前先确认是否已有报告，或自行复算后再下结论。

`fixed-p2-attention-softmax-lut-abba-20261215`、`fixed-p2-av-psum-abba-20261215`、`fixed-p2-kvgroup-abab-20261216`、`fixed-p2-qk-int-multiplier-abba-20261216`、`fixed-p2-qk-prefetch-abba-20261215`、`fixed-p2-qk-prefetch-distance-abba-20261215`、`fixed-p2-qk-query-vector-abba-20261217`、`fixed-p2-qk-unroll4-abba-20261216`、`fixed-p2-qk-unroll4-static-expansion-abba-20261216`、`fixed-p2-softmax-lut-output-reuse-abba-20261217`、`fixed-p2-softmax-max-hvx-abba-20261217`、`fixed-p2-softmax-recip-abba-20261216`、`qnn-fixed-p2-interleaved-20261215`、`qnn-fixed-p2-softmax-recip-interleaved-20261216`。

该清单不保证完整：按归档名与报告名的 token 交集人工核对得到，未逐一打开归档确认内容。

## 与 2026-12-15 案例的关系

- [case-study-2026-12-15.md](case-study-2026-12-15.md) 的 P1/P2 数字与身份仍然有效。12-16 的 K5 报告把 HMX/HVX 参与推进到 graph-node 级，并修正了事件计数与标签命中口径；引用 12-15 的 resource-flag cycle 聚合值前，先读 K5 报告的口径说明。
- 12-16 A1/A2 的 `identity.txt` 记录的 `libQnnHtpV73Skel.so` SHA-256 与 12-15 相同，见 [evidence-identity.md](evidence-identity.md)。

## 使用规则

1. 先按 [evidence-identity.md](evidence-identity.md) 绑定身份，再读报告。
2. 报告与归档的对应以报告内登记的 SHA-256 与 `artifacts/manifest.sha256` 核对为准，不以文件名推断。
3. 报告的结论状态（晋级、拒绝、未晋级、撤回）只从报告原文读取；本索引不复制状态。
4. 需要引用具体数字时回到报告与归档复算，不从本索引转述。
