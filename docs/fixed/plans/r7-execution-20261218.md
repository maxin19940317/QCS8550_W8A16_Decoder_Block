# R7 执行记录

## 冻结基线

- TURBO 工程基线：**91.8578385 ms**，COPY4 + CHUNK256 + FFN_GROUP4。
- 基线归档：`artifacts/source/t512-project-producer-copy4-abba-20261218-v2.tar.gz`。
- SHA-256：`d6ad24966506ed70b331872b27fbff03aba64d9b33d9c14b8c1c536668535a71`。
- 原始无插桩候选 f1/f2/h1/h2，rep1..5，共 n=20；保留旧原始样本，不用修复后数据覆盖。
- Adaptive/DCVS 的历史 277.632 ms 单独保留，不与 TURBO 计算 kernel speedup。
- 80 ms 是研发探索目标，不是验收门线，也不是承诺的测量结果。

## 执行边界

本轮先完善 RMS 合法运算域、会话所有权、投档失败清理、频率证据和正式验收。
隔离的 P2 候选可以开发和测试；P1 未闭环前禁止晋级生产默认。
保留原 Oracle、原 guard 误差门线、节点编码和失败不提交语义。
TURBO、Adaptive、诊断构建分别建立修复后的同源码身份与实测记录。
实际频率、外部函数栈、QNN 证据缺失必须单独标明，不以旧报告或 Host 模型替代真机证据。

## 当前状态

| 项目 | 状态 |
| --- | --- |
| R7 冻结归档哈希 | PASS，已复核 |
| RMS / INPUT 中间域证明与反例回归 | PASS：Host、V73 SIM、V73 真机已测域；保留精确 Oracle |
| RPC 所有权与 Busy Destroy | PASS：服务层互斥、DSP 线程绑定、客户端 staging、真实 RPC 竞争/重试 |
| Power Vote 失败清理 | PASS：可重试 release RPC、Host/V73 注入、正常真机释放；真实 HAP 失败注入未执行 |
| 实际工作点、Decode | 已采 Q6/BIMC；short/long 六项数值门 PASS，但正式总验收因构建契约 FAIL |
| 17-node HTP QNN、完整栈高水位 | BLOCKED：缺真实 17 节点证据、外部栈无上界/高水位证据 |
| Projection、SwiGLU、AV 独立实验 | ABBA 已完成；无性能变体晋级；80 ms 未达 |
| 生产默认晋级 | BLOCKED |

原始工作区状态及修改前快照：`build/r7-execution-20261218/`。
最终证据、数字与剩余事项：`docs/fixed/evidence/r7-execution-20261219.md`。
