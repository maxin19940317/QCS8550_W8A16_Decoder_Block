# Fixed T512 attention 分阶段内存观测

## 范围和身份

对象是空 KV T512 prefill，之后接 position 512 decode。构建在上轮 SwiGLU 并行
候选上增加 `--profile` 和显式 `DECODER_BLOCK_FIXED_T512_MEMORY_TRACE`；其他
目标开关不变。构建身份 SHA-256
`931f6885f4d73aa2036851ea2d1b64b680d1242a3c7bbd972f6ef44fd4d76621`。
这不是默认构建，也不是无插桩性能 A/B。设备 QCS8550 / kalama、transport 1，
序列号 SHA-256
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
权重、T512 profile 和两个 hidden 的 SHA 与 manifest 匹配；构建和设备上的
执行件哈希一致。无客户端投档，时钟未锁，结果为 ADVISORY。

每次调用记录 8 个 64 行 tile 的 QK、score、softmax 和 AV 起止 QTimer，以及
QK/AV 中选定显式操作的字节数。计数在操作实际执行后累加：
激活两平面写 VTCM、打包权重写 VTCM、HMX 累加器读回的 VTCM **目标区域**。
它们不是 HMX 内部读写、全部软件访问、实际 DRAM 事务或硬件流量计数。
score/softmax 的这三列为 0 仅表示未在该阶段统计这些 HMX 操作，不表示没有内存访问。
诊断字段仅在成功的 T512 响应中返回；该 profile 路径和既有 profile 一样只支持
同一时刻一个会话，不能作为并发会话计数器。

共 6 组调用，rep0 预热、rep1–5 观测。全部 12 次 prefill/next 成功，
36 张最终 hidden/K/V 与绑定的独立 CPU 参考逐字节一致。新增主机测试验证
非有限输入、非法形状不提交输出或推进 KV，也不返回残留 trace；另验证 trace
时序和输出格式。stack audit 主调用链 6,840 B、worker 1,936 B，分别小于
8,192 B、4,096 B；dynamic 默认的 114 个函数规范化反汇编一致。
最终张量一致不是 QNN 中间码签核或模型质量结论。

## 分阶段结果

每次先累加该次 8 个 tile 的同一阶段 wall，再对 rep1–5 取 p50；
各阶段独立取中位数，不将它们相加当作整次调用 p50。
QTimer 使用 SDK `HAP_perf_get_qtimer_count` 的 19.2 MHz 全局计数；
完整 host 调用 p50 为 **1,811.590 ms**，包含插桩与 SysMon 扰动。

| 阶段 | 8 tile 总 wall p50 ms | 选定激活写 VTCM B | 选定权重写 VTCM B | 累加器读回目标 B |
| --- | ---: | ---: | ---: | ---: |
| QK | 137.835 | 917,504 | 2,064,384 | 16,515,072 |
| score lookup | 74.999 | 未统计 | 未统计 | 未统计 |
| softmax / AV panel | 24.907 | 未统计 | 未统计 | 未统计 |
| AV | 149.099 | 4,128,768 | 2,064,384 | 3,670,016 |

六次运行的 QK/AV 计数完全相同，也与上一轮静态模型一致。QK 的读回目标是 AV 的
4.5 倍；这只描述本候选选定操作的逻辑目标字节，不能推断物理 VTCM 流量。

| tile（可见上限） | QK wall p50 ms | QK 权重写 / 读回目标 B | AV wall p50 ms | AV 激活写 / 权重写 / 读回目标 B |
| --- | ---: | ---: | ---: | ---: |
| 0（64） | 8.169 | 57,344 / 458,752 | 17.247 | 114,688 / 57,344 / 458,752 |
| 7（512） | 27.132 | 458,752 / 3,670,016 | 20.207 | 917,504 / 458,752 / 458,752 |

本候选 QK 随可见宽度增加输出 tile，选定读回目标相应增大；AV 则每 head 输出
宽度固定，但激活和权重写入随可见宽度增加。表中两端 tile 的时间是各自五次
中位数，不是配对差，也不能仅凭它归因到某一项搬运。

## 同窗 SysMon

SysMon 10.0.29、CDSP、1 ms 请求间隔、每组 1000 样本。ARM
`CLOCK_MONOTONIC` 前后夹取 19.2 MHz `CNTVCT`；校准偏移漂移小于 0.1 ms。
将 DSP QTimer、ARM `CNTVCT` 与 SysMon `Raw Timestamp` 视为同域是本次对齐
假设；每个阶段均落在对应 host 调用窗内，但这不是三个接口时钟域完全一致的证明。
只纳入完整落入阶段窗的采样，重复时间戳核验后去重，重叠部分不重复计时。
不外推未覆盖区间；短窗口有边界截断，softmax 覆盖尤其有限。

各行先分别计算每次调用的采样时间加权均值，再对五次取 p50。覆盖率范围为
五次中每次的已采样时间 / 阶段总时间：

| 阶段 | 覆盖率范围 | 已采样读 MB/s p50 | 已采样写 MB/s p50 |
| --- | ---: | ---: | ---: |
| QK | 80.86%–92.19% | 74.978 | 98.138 |
| score | 86.94%–90.05% | 149.442 | 35.126 |
| softmax / panel | 67.60%–72.50% | 348.509 | 126.192 |
| AV | 93.81%–95.15% | 33.329 | 11.261 |

五次完整调用的采样覆盖率为 **98.61%–99.44%**。各阶段已采样时段的 Q6 均值
均为 460.8 MHz，BIMC 均值均为 547.35 MHz；这不是 HMX 时钟。
SysMon 是 CDSP 系统级事件，非进程或节点专属流量；表中不是完整阶段平均、
累计流量或可持续带宽利用率。采样周期和不足覆盖也会影响不同阶段的比较。

## 与 QNN 差异及边界

[前一轮逐节点核对](t512-qnn-fixed-memory-stages-20261217.md)观察到 QNN 的
概率 Concat、flat_to_vtcm 等图节点；fixed 的 score → softmax/panel → AV
按 tile 衔接。本轮新增实测确认了 fixed 的分段时间、执行路径上的选定搬运和
系统级同窗采样，但**没有**获得 QNN counter 的语义或对应的 fixed 硬件 VTCM
counter，不能将两者峰值相减、证明某节点造成 QNN 峰值，或据此宣称性能根因。
QNN 中间码与阶段精度、各节点专属 AXI 以及硬件 VTCM 实测读写仍未知。

## 归档与复验

结果、源码快照、构建身份、执行件、输出和复算工具：
`artifacts/source/fixed-t512-memory-stages-20261217.tar.gz`，manifest SHA-256
`adb46de8ed21dc3d902455278535fffc810d3d74a0217f90442084a89f8b3acc`。
原始 SysMon、parser、校准和采集 helper 保存在仓库外
`/home/maxin/Code/QNN/QCS8550_evidence/fixed-t512-memory-stages-sysmon-20261217.tar.gz`，
SHA-256 `39596b157a9c8ead2fce417076d1883f0811dcefd497727934c564e573f388ba`。
结果包被 Git 忽略，两份本地归档都不会因登记而自动进入版本控制。

在仓库根执行；复算脚本核验两份 manifest 登记的结果包及 SysMon 归档、
各成员、源码、构建、输入、设备、36 张输出、192 个阶段、逻辑计数与对齐：

```bash
python3 tools/fixed/replay_t512_memory_stages.py \
  artifacts/source/fixed-t512-memory-stages-20261217.tar.gz \
  /home/maxin/Code/QNN/QCS8550_evidence/fixed-t512-memory-stages-sysmon-20261217.tar.gz \
  artifacts/source/fixed-t512-memory-observation-20261217.tar.gz artifacts/manifest.sha256
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest \
  common.test_build_contract fixed.fake_adb.test_run_fixed \
  fixed.unit.test_summarize_t512_memory_stages fixed.unit.test_summarize_t512_sysmon \
  common.unit.test_compare_disassembly
bash tests/fixed/unit/test_fixed_memory_trace.sh
```
