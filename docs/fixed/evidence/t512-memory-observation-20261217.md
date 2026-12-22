# Fixed T512 内存路径与 SysMon 观测

## 范围和身份

对象是空 KV T512 prefill，之后接 position 512 decode。fixed 使用上一轮
SwiGLU 四路候选的无 profile 执行件；build identity SHA-256 为
`22a64adbfb6b85cdf6613fecc4a77ff26a70f392290db801284f0673ea291bc8`。
它是含 `AV_PANEL`、`FFN_GROUP=4` 等开关的实验组合，**不是默认构建**。
设备为 QCS8550 / kalama，transport 1，序列号 SHA-256 为
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
权重、T512 参数及两个 hidden 输入均核对 manifest；执行件、设备副本和源码身份
随归档保存。无客户端投档，时钟未锁定。

对照是仓库外 T512 `optrace.json`，SHA-256
`02ca7e67192df16158c999e78c3e18592dcfdc232311fec4fce02eb733b31f11`，
身份和边界见 [QNN trace 说明](../../dynamic/evidence/t512-qnn-comparison.md)。
这里比较实现结构与同名观测，不把 QNN 模型计数、fixed 软件字节数和 SysMon
总线事件混成同一种计数，也不宣称两个运行具备正式性能对比资格。

## 分配与显式搬运

fixed 会话一次请求连续 VTCM；按照已绑定源码的偏移、4 tile 分组及该执行件中
HexKL `config_size=16384` 的反汇编，**请求大小为 2,678,784 B**。QNN trace 的
`VTCM alloc` 最大记录是 **3,932,160 B**，且分配记录随时间增减。这是请求与
trace 中记录的分配峰值，不证明系统实际驻留或两侧统计机制相同。

fixed 的 `qk`、`score`、`probability` 会话缓冲各申请 917,504 B；group=4 的
`gate`、`up`、`product` 各申请 2,490,368 B；投影 INT64 合并缓冲申请
9,961,472 B。这些是普通堆对象的逻辑大小，不是实测 DRAM 流量。

下表按源码循环、固定形状及本候选 flags 逐阶段推导一次成功 T512 的**部分逻辑
字节数**。激活和权重列是程序显式写入 VTCM 的字节；读回列是两平面 INT32
累加器读回的 VTCM 目标区域大小。它们不包含 HMX 内部读写、普通堆全部访问、
缓存行为、DMA 或总线事务；不能当成 VTCM/DRAM 实测总流量。

| 阶段 | 激活写 VTCM B | 权重写 VTCM B | 累加器读回目标 B |
| --- | ---: | ---: | ---: |
| Q | 917504 | 6422528 | 3670016 |
| K | 917504 | 917504 | 524288 |
| V | 917504 | 917504 | 524288 |
| O | 917504 | 6422528 | 3670016 |
| gate | 917504 | 8716288 | 19922944 |
| up | 917504 | 8716288 | 19922944 |
| down | 4980736 | 8716288 | 3670016 |
| QK | 917504 | 2064384 | 16515072 |
| AV | 4128768 | 2064384 | 3670016 |

例如 AV panel 每个 head 分低、高两平面写入，64 行 tile 的可见宽度依次为
64、128、…、512，因而共 `14 × 64 × 2 × (64 + … + 512) = 4,128,768 B`。
七投影权重写入合计 40,828,928 B，与此前同调度的
[权重复用记录](t512-ffn-reuse-20261216.md)一致。QNN 的 3,145,728 B 是一次
`VTCM write` **counter 最大记录**，不是整次调用累计值，不能与上表直接相减。

## 同步 AXI 采样

SysMon 10.0.29 默认模式、DCVS enabled、1 ms 请求间隔、每组 1000 样本；
原始 parser 输出列为 `AXI_RD_BW_128B (MBps)` 和 `AXI_WR_BW_128B (MBps)`。
它们是 SysMon 的 CDSP 系统级事件，不是 fixed 进程或单节点的专属计数。
每轮六次 prefill/next，其中 rep0 预热、rep1–5 观测；采样本身会扰动执行，
不以此代替无 profile 的性能 A/B。

ARM `CLOCK_MONOTONIC` 与 19.2 MHz `CNTVCT` 在运行前后各用夹取读数校准；
两次偏移的变化小于 0.1 ms。按 SysMon `Raw Timestamp` 与该计数器同域的假设，
只纳入完整落入每次 host prefill 调用区间的采样，重复时间戳按关键字段一致去重，
重叠区间不重复计时。每次调用中实际覆盖 **97.99%–99.50%**，缺失部分不外推。
这是 sampled-window 均值，不是精确完整调用均值或总字节数。

| rep | 调用 ms | 覆盖率 | 已采样读 MB/s | 已采样写 MB/s | 已采样 Q6 MHz | 已采样 BIMC MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1780.238 | 98.79% | 105.456 | 66.254 | 460.80 | 547.35 |
| 2 | 1815.897 | 98.44% | 103.492 | 65.568 | 460.80 | 621.01 |
| 3 | 1794.019 | 99.46% | 103.922 | 65.680 | 460.80 | 547.35 |
| 4 | 1772.333 | 99.50% | 105.189 | 66.578 | 460.80 | 547.35 |
| 5 | 1834.154 | 97.99% | 102.848 | 65.159 | 460.80 | 620.66 |

五次已采样均值的 p50 分别为读 **103.922 MB/s**、写 **65.680 MB/s**；
这是先对各次已采样区间加权求均值、再对五次取中位数，不是整次流量或可持续
带宽占比。频率列同样是各次采样加权均值，不代表 HMX 频率。

首次试采仅覆盖 13.95%–24.74%，故不以它的均值代表调用；原始结果仍保留。
两轮 24 次 prefill/next 调用均成功，72 张最终 hidden/K/V 与绑定的独立 CPU
参考逐字节一致。该检查不等同于 QNN 数值签核或模型质量验证。

## 与 QNN 对应及剩余差异

- **已确认的结构差异**：QNN trace 包含概率 `Concat`、`SlicePad` 和
  `flat_to_vtcm`，fixed 按 64 行 tile 和 head 分块交接；fixed 的软硬件数据布局、
  缓冲生命周期及提交方式不是 QNN runtime 的逐事件复刻。
- **尚无同口径结论**：QNN 的 `VTCM read/write`、`DRAM read/write` 最大记录
  无法从 fixed 的上述逻辑计数或 SysMon 系统级 MB/s 推导。两个方案的物理 DRAM
  事务总量、各节点 AXI、VTCM 实测读写和带宽利用率仍未知。
- **下一步**：先为 fixed 加逐阶段 QTimer 事件边界和更完整的显式搬运计数，
  在同输入和设备条件下采集同窗 SysMon；保留原始时间戳与计数器定义。即便如此，
  系统级 AXI 也不能自动归因给单个并发节点，QNN counter 的语义仍需独立核实。

逐节点事件、五个峰值的并发关系和阶段结构差异复算见
[T512 分阶段核对](t512-qnn-fixed-memory-stages-20261217.md)。

## 归档与复验

设备输出、执行件、参考、源码快照和复算脚本归档为
`artifacts/source/fixed-t512-memory-observation-20261217.tar.gz`，已登记 manifest，
SHA-256 `30c8a9fee30dd577a039e241a84303d3efb9c7c74dbf6604ec1fc929a5fa5cd1`。
SysMon 原始记录和 parser 输出保存在仓库外
`/home/maxin/Code/QNN/QCS8550_evidence/fixed-t512-memory-sysmon-20261217.tar.gz`，
SHA-256 `6346eab94967556ba1a26ef9d570c2abf3eabebf2d4aac0dcf35f4bbf55c8c86`。
前者为 Git 忽略的本地归档，两者均不因登记而自动进入版本控制。

在仓库根目录执行；先验证两份归档身份，再运行归档内的复算脚本：

```bash
printf '%s  %s\n' 30c8a9fee30dd577a039e241a84303d3efb9c7c74dbf6604ec1fc929a5fa5cd1 artifacts/source/fixed-t512-memory-observation-20261217.tar.gz 6346eab94967556ba1a26ef9d570c2abf3eabebf2d4aac0dcf35f4bbf55c8c86 /home/maxin/Code/QNN/QCS8550_evidence/fixed-t512-memory-sysmon-20261217.tar.gz | sha256sum -c &&
python3 -c 'import sys,tarfile; t=tarfile.open(sys.argv[1],"r:gz"); exec(compile(t.extractfile("replay.py").read(),"replay.py","exec"))' artifacts/source/fixed-t512-memory-observation-20261217.tar.gz /home/maxin/Code/QNN/QCS8550_evidence/fixed-t512-memory-sysmon-20261217.tar.gz artifacts/manifest.sha256
```
