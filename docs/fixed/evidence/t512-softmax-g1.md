# 固定编码 T512 的 G1 Softmax 真机探针

日期 2026-12-14。探针对固定 DSP 候选的因果 softmax 单独计时，调度复用 fixed 的
四 worker 池。运行使用同一 QCS8550 和 TURBO 投档，时钟未锁定。一次预热后轮换两臂，
各采五次完整 worker 调用墙钟。

## 算术与参考

从已登记 Q3 smoke 图的身份记录验证 `graph_net.json` 和 `graph.bin`，再用独立宿主
参考对已登记 `hidden_short.f32` 重放。输入为 14 个 head 的 T512 定点
`masked_qk_ncf`，概率为 offset 0、scale 1/65536 的 U16。宿主参考的所有因果掩码
外概率码为零，因此探针仅遍历 **1,838,592** 个可见分数。

实验内核每行找最大值，用 Q15 指数表查权重，再用一个整数倒数和一次修正得到
`floor(weight × 65536 / sum)`。向量臂用 HVX 归一化 64 个 U16 码，查表在普通
内存，行尾按同一整数规则处理。原固定 decode 的 `fixed_softmax` 保持独立。

## 结果

| 路径 | p50 | min–max | 可见概率码差异 |
| --- | ---: | ---: | ---: |
| 标量定点 | 10.879 ms | 10.793–12.427 ms | 0 |
| HVX 定点 | **4.819 ms** | **4.778–4.864 ms** | 0 |

HVX 达到 **5 ms 的 G1 探针预算**。设备实际导出的 1,838,592 个因果 P16 码，经
归档复验与独立宿主参考逐码一致。该段计时覆盖行最大值、查表、sum、归一化、输出
P16 和 worker 派发。图加载、输入文件读写和 fixture 展开分别在采样区间外。
QK 排布与执行、AV 消费 P16、C4096 KV 提交和整块 wall 需在 G2/G3 与完整候选中验证。
当前数值结论限于本次图、输入和宿主参考。

## 归档与复算

`source/fixed-t512-softmax-g1-20261214.tar.gz` 已登记，包含 fixture、设备实际
P16 输出、计时、执行件及源码身份。归档与上游 smoke 归档放在同一目录。仓库根运行
`python3 tests/fixed/probes/t512_softmax/replay.py <归档路径>` 可复算。宿主另有
96 个整数内核用例，原 fixed RPC、Host 和 Hexagon 模拟器 block 回归均通过。
