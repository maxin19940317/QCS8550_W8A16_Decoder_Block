# CDSP 核心与总线时钟实测

日期：2026-12-09。两条路线共用。所有数字为 ADVISORY：单设备、单次运行，未归档到 `artifacts/manifest.sha256`。
此前文档只有 TURBO 一档的数据（Q6 1402 MHz、总线 3195 MHz，见 `docs/dynamic/evidence/hmx-projection-probe.md`），
SVS_PLUS、NOM、MAX 和“不投票”缺失，这里补齐。

## 运行身份

- 设备：QCS8550，`qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，adb transport 1，root；
- 源提交 `6b896ba`；探针 `tests/common/probes/dsp_clock/probe.c` 的 SHA-256
  `fbefed06d54fe7e7feca64e1380ad88d758c4d0a6f1cd15427aeeb9620a2ed52`；
- 构建目录 `build/clock-device1`（档位表）、`build/clock-block1`（block 时钟），均不入库；
- 总线时钟只有 sysMon 的 `Measured BIMC` 可读，HAP 没有查询接口；
- `HAP_power_get_hmx_core_clk_Freq` 在本设备上返回 0，HMX 时钟没有读到。

## 各档位时钟（计算负载：HVX 循环，每次 10 秒）

投票方式与 `service.c` 的 `DECODER_BLOCK_DSP_CORNER` 相同：核心与总线同档，关闭 DCVS。核心频率给出三个来源，彼此一致：
`HAP_power_get`（加载中三次读数相同）、pcycles 与 qtimer 之比、sysMon 的 `QDSP6 clk`。sysMon 只取计时区间内部
（两端各去掉 0.5 s）的 9000 个采样。

| 档位 | 核心 MHz | 总线 MHz（均值，最小～最大） | DCVS |
| --- | ---: | --- | --- |
| 不投票 | 1478.4 | 2096（2096～2096） | 开 |
| SVS_PLUS | 960.0 | 1801（1709～4237） | 关 |
| NOM | 1171.2 | 2096（2096～2096） | 关 |
| TURBO | 1401.6 | 3195（3195～3195） | 关 |
| MAX | 1478.4 | 4237（4237～4237） | 关 |

- 不投票时 DCVS 在满载下把核心推到 1478.4 MHz，与 MAX 的核心频率相同，但总线只有 2096 MHz；
- SVS_PLUS 的总线时钟不稳定（最小 1709、最大 4237，均值 1801），原因未查；
- `HAP_power_get_max_mips` 返回 1497，与实测最高核心频率 1478.4 MHz 不同，含义未核实。

## HMX 上电会覆盖投票

同一探针在投票之后调用 `hexkl_micro_hw_init` 并加 `hexkl_micro_hmx_lock`。五个档位的结果相同：

| 档位 + HMX 上电 | 核心 MHz | 总线 MHz（均值，最小～最大） | DCVS |
| --- | ---: | --- | --- |
| 不投票 | 1478.4 | 3696（3690～4237） | 开 |
| SVS_PLUS | 1478.4 | 3696（3690～4237） | 开 |
| NOM | 1478.4 | 3698（3690～4237） | 开 |
| TURBO | 1478.4 | 3696（3690～4237） | 开 |
| MAX | 1478.4 | 3690（3690～3690） | 开 |

在该探针的调用路径上，`hexkl_micro_hw_init` 和加锁之后，五种配置的核心均为 1478.4 MHz，DCVS 打开，
总线约 3690 MHz。动态构建的源码也先投票、再上电。`qcs_decoder_block_load` 用 RPC 会话 `s` 投档，随后创建
block。`decoder_hmx_create` 用独立的 HMX 对象 `h` 发送 `HAP_power_set_HMX` 并申请资源，每次调用 block
时通过资源句柄加锁。该构建的实际频率和 DCVS 状态仍需在它自己的运行期间采样确认。

## 固定路线默认构建（不投档位）在 block 里的实际时钟

`bash tests/common/probes/dsp_clock/run_block.sh build/clock-block1 1`：固定路线默认构建，`run_device.py` 的
formal 协议（short 与 long 各 6 次），sysMon 并行采样 150 秒，只取 MPPS 大于 50 的忙碌样本（32.9 s，空闲 2.4 s）。
热限制与用户时钟上限列均为 0。

| 量 | 均值 | 最小～最大 | 取值占比 |
| --- | ---: | --- | --- |
| `QDSP6 clk` MHz | 1451.7 | 460.8～1478.4 | 1478 占 82.1%，1402 占 8.3%，1306 占 7.2%，1171 占 2.3% |
| `Effec Q6 Freq` MHz | 1376.0 | 244.7～1479.7 | 未统计 |
| `Measured BIMC` MHz | 2446.5 | 547.4～4237.3 | 2096 占 56.3%，2740 占 33.5%，3195 占 5.7%，3690 占 3.1%，4237 占 1.2% |

## 对 HMX 探针的含义

`tests/fixed/probes/hmx_fixed_probe` 在 `hexkl_micro_hw_init` 之后运行，因此核心 1478.4 MHz、总线约 3690 MHz。

- 核心：block 的 `QDSP6 clk` 均值 1451.7 MHz，探针高 1.8%；用 `Effec Q6 Freq` 均值 1376.0 MHz 算，高 7.4%。
  这是时钟比的上界。
- 总线：block 均值 2446.5 MHz，探针约 3690 MHz，高 1.5 倍。探针里 HVX 四线程打分在 L=4096 读 524288 字节
  （2 个 KV 头 × 4096 行 × 64 字节）用 1040.7 µs，约 0.5 GB/s，远低于 DDR 读带宽，说明整数和受核心而不是总线限制
  （推导，未用带宽探针核对）。
- 所以探针与 block 的时钟差距解释不了 `hmx-fixed-probe.md` 里需要的 1.53～1.61 倍（long）和 2.52 倍（short）。
