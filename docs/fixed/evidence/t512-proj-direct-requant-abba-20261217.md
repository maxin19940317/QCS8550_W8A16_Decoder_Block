# T512 七投影 direct 重定标 ABBA 探针（2026-12-17）

## 结论

- 路线/场景：`qnn_aligned_fixed_a16_v1`，T512 prefill，真实七投影形状。
- 当前状态：**拒绝（本实现的投影探针性能回退）**。
- 候选以 `DECODER_BLOCK_FIXED_T512_PROJ_DIRECT` 显式启用；未改默认路径，也未进入整块调用验收。
- 全尺寸数值门通过：control 与 direct 每个 warm-up/测量轮都逐码比较 6,488,064 个输出码，无差异。
- direct 的匹配 ABBA p50 为 1,734.236 ms，control 为 1,336.968 ms，回退 29.714%。因此停止将当前 direct 实现推进到整块性能验收。

## 假设、边界与门槛

假设是：用已证明安全的 INT32 合并替代 INT64 汇总矩阵，并在 HMX 读回后直接重定标写码，可以省去中间矩阵和 U16 staging；新增的合并/产码成本应小于省下的读写成本。探针门槛是全尺寸逐码一致，且 direct 不应比同构 control 慢。数值门通过、性能门失败。

在默认单 FFN group 的 T512 tile 下，direct 避免分配的 scratch 为：

- INT64 汇总：`64 * 4864 * 8 = 2,490,368` bytes；
- U16 staging：`64 * 4864 * 2 = 622,592` bytes；
- 合计 `3,112,960` bytes（2.969 MiB）。

这项内存节省不能抵消当前观察到的耗时回退。直接路径没有再细分 HMX 合并/读回与逐码重定标的耗时，故回退原因尚未被隔离。

## 输入与身份

- Fixture：七个投影真实形状、512 rows：Q/O `896→896`，K/V `896→128`，Gate/Up `896→4864`，Down `4864→896`。fixture identity 和所有产品哈希已校验。
- Fixture 归档 manifest 项：`source/t512-full-project-code-fixture-20261216.tar.gz`，SHA-256 `f3f3444a7728a18803625b4c5fff784df55223be6c4097494229d66cd9bc5ca1`。
- 设备：QCS8550 / kalama，transport 1；serial SHA-256 `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`，fingerprint `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。
- CDSP build fingerprint、baseband、SoC ID 和 Hexagon v73 已记录；CDSP firmware 文件列表本次不可读。未采集 HMX/HVX PMU、活动频率或温度，因此硬件利用率与可持续 HMX 上限未知，不能据此估算峰值剩余空间。
- control 与 direct 使用相同源码、fixture、工具链和构建参数，唯一区别是 direct arm 加 `-DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT`。源码哈希、编译器/HexKL/runner/skel 哈希、设备输入哈希和每臂 `.so` SHA 均在证据包内。

## 测量与结果

顺序为 control → direct → direct → control；每个进程一次 warm-up、五次测量，合计每臂十个样本。计时用 `HAP_perf_get_qtimer_count`，转换按仓库既有口径 `ticks / 19200` 得到毫秒。每次计时包含同步 HMX 投影及输出重定标；逐码比较在计时区间之外。预计算与权重准备在区间之外；无 profile、无 client vote。采样前后未锁定/记录时钟、温度和 DCVS，因此性能数据为本设备上的 advisory 探针，不等同整块 wall。

| Arm | 样本数 | p50 ticks | p50 ms | min–max ms |
| --- | ---: | ---: | ---: | ---: |
| control | 10 | 25,669,786 | 1,336.968 | 1,301.053–1,340.468 |
| direct | 10 | 33,297,339 | 1,734.236 | 1,713.916–1,756.119 |

| 投影 | control p50 ms | direct p50 ms | direct 变化 |
| --- | ---: | ---: | ---: |
| Q | 74.255 | 118.452 | +59.52% |
| K | 8.948 | 17.693 | +97.74% |
| V | 9.075 | 17.639 | +94.38% |
| O | 73.577 | 117.252 | +59.36% |
| Gate | 525.188 | 649.090 | +23.59% |
| Up | 524.169 | 655.764 | +25.11% |
| Down | 122.369 | 153.005 | +25.04% |

总 p50 是逐样本的完整投影区间中位数，不是各投影 p50 相加。七个投影均回退，且 direct 的样本区间与 control 不重叠。此探针边界与旧 profile 的 `415.085 ms` 分段不同，不作绝对耗时横向比较；它只支持本次同边界 control/direct 判定。

## 复验与归档

- 主机/HMX/Hexagon simulator 回归：
  - `bash tests/fixed/unit/test_fixed_prefill.sh`：通过；
  - `bash tests/fixed/unit/test_fixed_prefill_hmx.sh`：通过，含 direct Hexagon 编译和 HMX simulator 检查；
  - `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest common.test_build_contract.BuildContractTest.test_fixed_t512_direct_projection_requires_cached_scalar_path`：通过。
- fixed 默认构建及显式 direct 候选构建均通过；候选构建通过 stack audit。设备全尺寸 probe 的四个 ABBA 进程均返回 status 0，且逐码覆盖完整。
- fixed 改动隔离：当前 dynamic 默认与既有 dynamic 默认的 25 个共享源文件哈希一致；通过 `tools/common/compare_disassembly.py` 对比 114 个函数，指令序列一致。
- 原始结果、源码快照、构建 flags、输入/设备/工具链身份及逐文件 SHA-256：
  [t512-proj-direct-requant-abba-20261217-evidence.tar.gz](../../../artifacts/source/t512-proj-direct-requant-abba-20261217-evidence.tar.gz)
- 证据包 SHA-256：`d53ed849b1d4249ddb4a1eafb07698d555eb5558e61ab4b5d0360107f0ecd637`；已登记于 `artifacts/manifest.sha256`。

## 后续

不重复当前 direct 标量产码实现，也不启用默认或跑整块 A/B。若继续该内存方向，先单独测量 direct 的 HMX 合并/读回和产码子段，再提出新的向量化产码假设；新候选必须重新过全尺寸逐码与同序 A/B 探针。整块 2,518.192 ms 基线、Q3 签核和正式 QNN 采集均不由本探针更新。
