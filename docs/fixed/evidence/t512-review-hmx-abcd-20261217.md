# Fixed T512 HMX A/B/C/D 分段探针

## 问题与状态

路线为 `qnn_aligned_fixed_a16_v1`、空 KV T512 prefill。目标是验证 review 中
“细粒度 HMX API + Accumulator Readback + Requantization Epilogue”联合假设，
避免只凭调用次数推断瓶颈。

状态：**诊断通过，当前方向已定位**。这是一轮带分段计时的真实 HMX 探针，不是
生产路径性能 A/B，也不改变默认实现。真实七投影 fixture 的 6,488,064 个最终码
全部匹配；设备未锁频、未采 HMX active time 或有效频率，结果为 ADVISORY。

## 方法

显式诊断宏 `FIXED_PREFILL_FULL_PROJECT_DETAIL` 只应用于
`tests/fixed/probes/t512_g2/full_project_probe.c`。生产源码不加 profile 宏。
每个 64 行 tile 对连续工作区批量计时，不在每次 Micro GEMM 调用内读取时钟：

- A：连续 K-loop 的 `hexkl_micro_hmx_mm_u8i8`；
- B：A 加 accumulator clear 和 `hexkl_micro_hmx_acc_read_int32`；
- C：B 加双平面 merge 和 projection requantization；
- D：C 加 activation packing 和 packed-weight 写 VTCM。

D 等于本探针中的完整生产投影分段之和，不包括 fixture 读取、执行件加载、
逐码检查、RPC 或外层 block。C/D 包含同一个真实 requantization；嵌套段不重复计入。
每个样本先合并所选算子，再对 rep1–5 取 p50；rep0 为预热。
QTimer 按 19.2 MHz 转换为毫秒。

构建使用 T512 projection precompute/integer/cache 的当前标量重定标路径，没有
启用已拒绝的 `PROJ_DIRECT` 或 `PROJ_HVX`。fixture 是 manifest 登记的
`source/t512-full-project-code-fixture-20261216.tar.gz`，SHA-256
`f3f3444a7728a18803625b4c5fff784df55223be6c4097494229d66cd9bc5ca1`。
设备为 QCS8550 / kalama、transport 1，serial SHA-256
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。

## A/B/C/D 结果

Gate、Up、Down 合并后：

| 段 | p50 | 范围 |
| --- | ---: | ---: |
| A：HMX K-loop | 8.678 ms | 8.675–8.686 |
| B：clear + K-loop + readback | 12.716 ms | 12.703–12.728 |
| C：B + merge + requant | 1058.643 ms | 1051.825–1062.264 |
| D：完整探针投影段 | 1151.186 ms | 1147.424–1155.747 |

七投影合并后的 A/B/C/D p50 分别为 9.915 / 14.755 / 1203.135 / 1313.088 ms。
Gate/Up/Down 三项单独结果：

| 投影 | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Gate | 2.915 | 4.756 | 486.172 | 515.538 |
| Up | 2.912 | 4.748 | 486.615 | 515.992 |
| Down | 2.853 | 3.210 | 84.646 | 121.053 |

最主要的跃迁是 B → C，而不是 A → B：

- FFN 的 A 仅为 D 的约 0.75%；
- FFN 的 B 仅为 D 的约 1.10%；
- B → C 增加约 1045.928 ms，包含 merge、两层标量 requant 和其复制；
- C → D 增加约 92.542 ms，包含 activation packing 与权重写 VTCM。

因此本轮真实形状数据**不支持**“Micro API 或 accumulator-readback API 是首要瓶颈”；
它支持继续验证 projection merge/requant epilogue。该结论只覆盖本探针的 API wall，
不能推出 HMX active time、HMX utilization 或硬件峰值。

## 判定和下一步

1. 停止为当前 Micro API 调用次数单独设计优化；24 万次是静态调用数，
   但本次完整 A 段不到 10 ms。
2. 下一单一候选必须只改变 projection 的 merge/requant epilogue，保留 HMX 与
   当前权重/激活搬运不变。先证明 INT32 范围、逐码误差护栏和失败原子性。
3. 不能复用已拒绝的 `PROJ_DIRECT` 标量产码实现；它曾在真实七投影探针回退
   29.714%。新的 HVX epilogue 必须单独通过全尺寸逐码、同形状 A/B 和整块 ABBA。
4. 在 projection epilogue 后若仍有收益预算，再做 gate/up 共用 activation packing；
   FFN group 权重复用与 VTCM planner 不在本轮合并进同一候选。

全部六次构建中每次 6,488,064 个最终码与 fixture reference 零差。Hexagon 编译
使用 `-Wall -Wextra -Werror` 并通过。A/B/C/D 汇总器有缺段和覆盖范围回归测试。
复验：

```bash
python3 tools/fixed/summarize_t512_projection_detail.py \
  build/t512-review-hmx-abcd-20261217/report.txt
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest \
  fixed.unit.test_summarize_t512_projection_detail
```

原始报告、summary、执行件、构建/工具链/设备/fixture 身份和源码快照将归档登记；
本报告数字必须以归档内 report 重新计算，不以跨轮 profile 相减。
