# QNN P2 长 KV：合并 projection dispatch 探索结果

## 问题与假设

在 multiplier-cache control 上，将同输入的 Q/K/V 与 Gate/Up projections 合并到一次 worker dispatch，尝试减少 semaphore barrier 和重复 centered-input 准备。该变化只在 fixed experimental build 中启用；它不是默认行为。

## 证据范围

- 场景：P2，KV 长度 3968→4096；每 formal repetition 为 128 次单 token RPC，rep0 为 warm-up。
- 归档的 A1/A2 control 与 B1/B2 candidate 使用相同 manifest 输入。raw outputs、profile、完整 build identity、host/skel 二进制和 disassembly 均在 [探索归档](../../../artifacts/qnn-evidence/fixed-p2-proj-batch-abba-exploratory-20261216.tar.gz)；设备时钟未锁。
- 归档包含 build identities 与已生成的 binaries，但**不包含 candidate source snapshot 或已删除的 batch 单元测试源码**。因此这是有完整设备输出身份绑定的历史观测，不是可从当前源码重建的实现证据。
- candidate/control 的 hidden、K、V outputs 跨所有正式重复逐字节一致；对 manifest 注册 QNN reference 的数值门均为零拒绝行。该结论仅限本次 P2 张量。

## 结果

| 汇总 | multiplier-cache control | batch candidate | candidate 改善 |
| --- | ---: | ---: | ---: |
| pooled，10 个正式样本 P50 | 898.171537 ms | 891.289216 ms | 0.7663% |
| pooled 范围 | 867.239057–938.121517 ms | 883.739220–899.714267 ms | 重叠 |
| A1/B1 P50 | 914.570726 / 891.099263 ms | — | 2.5664% |
| A2/B2 P50 | 891.377137 / 891.479168 ms | — | -0.0114% |

PROJECT ticks 仅下降约 **1.0673%**；MIDDLE ticks 下降约 **9.8875%**，但后一项没有转化为稳定的完整调用改善。样本区间重叠，分组收益不一致。

## 结论

合并 dispatch 的 pooled wall 改善不足 1%，第二组没有可见收益，未证明能稳定降低完整调用时间。额外分支和同步复杂度不值得保留；batch build flag、dispatch API 和测试已从当前工作树移除。历史 build/output 与身份摘要的 SHA-256 为 `3c642c029244e555c191a01b1424ab2d1be6e5738ec472ba04fce92938f11d3b`，已登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。
