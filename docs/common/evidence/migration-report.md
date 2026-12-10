# 独立工程迁移报告

日期：2026-12-07。

## 来源

- 历史仓库：`/home/maxin/Code/QNN/QCS8550_Decoder_Quant`；
- 固定提交：`52aae82b78f806693c5601d2700bf591087a5c32`；
- 读取方式：仅 `git show <commit>:<path>`；
- 白名单：55 个源文件，逐文件 SHA-256 与新路径见
  `artifacts/source-files.sha256`。

固定提交中不存在设计草案最初引用的单 Block 性能报告，因此没有从脏工作区
补取；第六份来源证据改用固定提交内实际存在的分段归因报告。

## 已验证

- 新仓库为独立 Git 历史，默认路线只有逐输出通道 INT8 权重与逐 token INT16
  激活；
- 默认宏：HVX attention 加预取、gate/up 四 worker、down 四 worker、
  prefill 块 8、prefill FFN 四 worker，decode 不启用该 FFN 拆分；
- Host 故障注入 8 项通过，失败不提交调用者输出；
- fake-adb 覆盖成功、设备停止、拉取失败、缺输出和缺完成标记；
- 结果包校验器能拒绝缺标记、空输出、哈希不一致和符号链接；
- Hexagon 模拟器 attention 64 项通过；
- 默认和 profile 均由 SDK 6.6.0.0、工具 19.0.07、NDK r25c 成功构建；
- 默认构建栈审计：调用链 1224 字节，上限 8192；worker 752 字节，上限
  4096；
- profile 构建栈审计：调用链 1384 字节；worker 752 字节；
- 固定提交旧执行件与新默认执行件的 7 个关键函数反汇编一致，标准化只移除
  地址并映射更名符号。比较覆盖 Block 调用、worker、Linear 点积、amax、
  激活量化、输出缩放和 RPC run。
- 最终设备镜像从历史归档按哈希复用，`weights.bin`、`constants.bin`、短序列
  和长序列 hidden state 均与 `artifacts/manifest.sha256` 一致；
- 新仓库提交 `57e6c0f` 的默认构建在 kalama、transport 1 上完成三场景
  smoke，输入在 Host 与设备侧的哈希清单逐字节一致，结果包校验通过；
- smoke 测量区间为：短 KV 512 次调用累计 3873.143 ms，长 KV 128 次调用
  累计 2484.043 ms，T512 prefill 单次调用 1843.584 ms。它们是默认电源行为
  下的单次 ADVISORY 观测，不是正式门值；
- runner 成功后删除设备临时目录，并在删除失败时拒绝生成完成标记。本次目录
  已在设备侧复核为不存在。

## 验收契约与离线复核

- 门线见 `contracts/dynamic/acceptance.md`；
- 用 `tools/dynamic/run_reference.py` 从清单内设备镜像重新生成 CPU 三场景参考，并用
  `tools/common/summarize.py` 判定提交 `57e6c0f` 的归档 smoke：三场景 `y` 最大
  relative L2 为 `6.23885e-05`、max_abs 为 `2.16007e-04`，超限 0 行，K/V 逐
  字节一致；
- 该 smoke 的总结论为 **FAIL**：不是 formal 采集、没有序列号和环境记录、性能项
  没有 5 次采样。该次不是正式证据；
- 提交 `46c7905` 的默认构建在 kalama、transport 1 上完成三场景 smoke，结果包
  校验通过，`device`、`build`、`inputs`、`reference`、`environment`、精度和
  K/V 项通过，精度数值与上述归档相同；单次 wall 为短 KV 3893.813 ms、长 KV
  2489.080 ms、T512 prefill 1856.090 ms（ADVISORY）。总结论仍为 **FAIL**：
  不是 formal 采集，性能项没有 5 次采样。

## 正式验收

提交 `46c7905` 的默认构建在 kalama、transport 1 上完成 formal 采集（每场景 1 次
预热加 5 次采样），`tools/common/summarize.py` 总结论为 **PASS**。契约哈希
`e2c563f35bba59f631ccd4900d652a6e85b16bfb3e25e5b655d2ab6e339d5e66`。

| 场景 | p50 | min | max | 上限 |
| --- | ---: | ---: | ---: | ---: |
| short | 3917.527 ms | 3886.460 ms | 3928.811 ms | 4309.558 ms |
| long | 2479.453 ms | 2472.248 ms | 2485.885 ms | 2751.121 ms |
| prefill | 1847.570 ms | 1844.148 ms | 1848.735 ms | 2065.300 ms |

- 误差表 28690 行，超限 0 行；`y` 最大 relative L2 `6.23885e-05`、max_abs
  `2.16007e-04`，K/V 与 CPU 参考逐字节一致；
- 时钟未锁定（`walt` 调频），`cpu-0-0` 温度运行前 39.2°C、运行后 40.4°C，时间
  数据仍为 ADVISORY；设备系统时间不准（显示 2024-12-29）；
- 原始结果包和判定结果归档为仓库外的
  `/home/maxin/Code/QNN/QCS8550_evidence/46c7905-formal.tar.gz`，SHA-256
  `eed5561a1c205191cb40c0cb536c02bb335f98df126d0a76fe829a32281bcf75`，登记在
  `artifacts/manifest.sha256`；归档文件本身不在 Git 中，在
  `D:\QCS8550_evidence_backup\` 另有一份副本；
- 该结论不覆盖锁频、温度上限、持续运行、功耗、降频和模型质量。

## 并行 attention 的正式验收

提交 `ee5770b` 将 attention 按头分给四个 worker 并设为默认。其默认构建在同一设备上
完成 formal 采集，总结论为 **PASS**。构建、测试和判定都在该提交的干净克隆中进行。

| 场景 | p50 | min | max | 相对 `46c7905` | 收紧后上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 3646.808 ms | 3633.482 ms | 3652.831 ms | -6.9% | 4011.489 ms |
| long | 1461.296 ms | 1444.421 ms | 1474.046 ms | -41.1% | 1607.426 ms |
| prefill | 1596.163 ms | 1588.431 ms | 1599.248 ms | -13.6% | 1755.779 ms |

- 三场景的 62 个输出文件（含 K/V）与 `46c7905` 的单线程结果逐字节一致；
- 误差表 28690 行，超限 0 行；`y` 最大 relative L2 `6.23885e-05`、max_abs
  `2.16007e-04`，K/V 与 CPU 参考逐字节一致；
- 时钟未锁定（`walt` 调频），`cpu-0-0` 温度运行前 38.8°C、运行后 40.8°C，时间
  数据仍为 ADVISORY；
- 默认构建栈审计：调用链 1976 字节，上限 8192；worker 1088 字节，上限 4096；
- 该结果先在收紧前的门线（契约哈希以 `e2c563f3` 开头）下通过，之后以它为基线收紧
  门线。归档内的判定按新契约生成，契约哈希
  `9f94a319f84e0b48ff938c9fd9e0674d925fdc34accf158ef6bd83ada3da072c`；
- 归档为仓库外的 `/home/maxin/Code/QNN/QCS8550_evidence/ee5770b-formal.tar.gz`，
  SHA-256 `becb2aa8ac04d63b8776d4162f38f352e2135f77fe1c838092971f184784954a`，登记在
  `artifacts/manifest.sha256`，在 `D:\QCS8550_evidence_backup\` 另有一份副本；
- 该结论不覆盖锁频、温度上限、持续运行、功耗、降频和模型质量；多线程 attention
  对功耗和长时间温度的影响未测。

## 当前仓库布局下的正式复验

2026-12-09，提交 `6cc1386` 的默认动态路线在同一契约设备上重新构建并完成 formal
采集。该次构建使用当前 `src/common`、`src/dynamic` 和 `tools/common` 布局，未带任何
`-DDECODER_BLOCK_*` 选项；`tools/common/summarize.py` 与归档独立复验均为 **PASS**。
验收契约哈希仍为
`9f94a319f84e0b48ff938c9fd9e0674d925fdc34accf158ef6bd83ada3da072c`，没有因本次较快
观测修改门线。

| 场景 | p50 | min | max | 上限 |
| --- | ---: | ---: | ---: | ---: |
| short | 3540.945 ms | 3399.847 ms | 3654.692 ms | 4011.489 ms |
| long | 1029.766 ms | 1003.641 ms | 1039.314 ms | 1607.426 ms |
| prefill | 1123.261 ms | 1083.852 ms | 1131.188 ms | 1755.779 ms |

- 三场景精度均通过；最大 relative L2 为 `6.23885e-05`，最大 max_abs 为
  `2.16007e-04`，超限 0 行；K/V 与当前 CPU 参考逐字节一致；
- 设备、构建身份、输入、参考、环境记录、采集次数和 worker 数均通过；
- 归档为仓库外的
  `/home/maxin/Code/QNN/QCS8550_evidence/6cc1386-dynamic-formal.tar.gz`，SHA-256
  `9c7ff14967c695cc2efc6512a45670545da3208dd007c309b691ab4e8b6f2e95`，已登记在
  `artifacts/manifest.sha256`；
- 仓库拆分前的 `ee5770b` 归档仍保留为历史基线。当前校验器会因其记录的是旧源码路径
  而拒绝构建身份项，因此当前动态路线的可复验证据以本节归档为准；
- 本次仍未锁频，且未设置温度、持续运行、功耗、降频和模型质量门值。

## HMX 默认路线晋级

2026-12-09，默认动态路线的七个投影由四 worker HVX 改为 HMX，attention 仍为带预取的
HVX。无参数构建纳入 `linear_hmx.c` 和按哈希固定的 HexKL 1.0-beta.2；
`-DDECODER_BLOCK_LINEAR_HVX` 显式保留晋级前投影路线。应答后端号由 1 改为 2，
`tools/common/summarize.py` 同步要求后端号 2 并核对构建身份包含 `linear_hmx.c`。

晋级依据见 `docs/dynamic/evidence/hmx-projection-probe.md`：同档位 HMX 在复测中相对 HVX
的 short、long、prefill 分别快 22.6%～28.3%、15.0%～20.7%、43.9%～45.5%，候选
构建的输出与 K/V 逐字节一致，故障注入 729 项通过。上述结果未作为当前提交的正式
归档登记，因此本节只记录实现晋级，不声明当前 HMX 默认构建已通过 formal。

## 未验证

- 历史构建脚本的栈审计使用 Python 3.9 API，在当前系统 Python 3.8 下停止；
  旧 ELF 与反汇编在停止前已生成，反汇编比较不受影响；
- 本轮复用了哈希一致的最终设备镜像，没有重新执行从原始模型、七个拆分权重、
  RoPE 和 hidden state 到设备镜像的完整组装；
- 未复验完整模型质量、锁频性能、长时间热稳定性和功耗。

这些项目保持“未验证”，不得由历史结果或源码可达性推断为通过。
