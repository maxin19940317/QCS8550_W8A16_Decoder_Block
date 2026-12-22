# Fixed T512 softmax 直接查表候选

## 问题与假设

路线为 `qnn_aligned_fixed_a16_v1`，场景为空 KV T512 prefill，随后运行 position 512
decode。尝试将 exp LUT 的零尾部补齐到 65,536 项，使已存在的 HVX softmax 全表直接索引分支
可用，避免每个可见 score 的边界检查。候选由
`-DDECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP` 显式启用；默认实现保持不变。

上一轮 AV-panel profile 的 softmax p50 为 16.794 ms，完整 T512 wall 约 2.3 秒。即使理想化
地消除整个 softmax 区间，单段 Amdahl 上限也不到 0.8%；该 profile 与本轮无 profile ABBA
不是同一采样，且上限不代表可实现收益。当前没有可比的持续吞吐、HMX/HVX active-time、
有效频率或同步 DDR 带宽数据。

## 身份与正确性

- 设备：QCS8550 / kalama，transport 1，fingerprint
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`；serial SHA-256
  `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
- Control 与 candidate 使用相同固定 T512 组合，唯一 build flag 差异为 direct-lookup 开关。
  两臂 `build-identity.txt` 中全部源码哈希相同；build identity SHA-256 分别为
  control `ab57a568d354f0f72d86d25bb08613f17ad8947e4c67daf2d43535649f287345`、
  candidate `cc3dc8d933c049f7fc31b81d5ec928245984340e0e5691b08a6570161c191a8e`。
- Host / skel SHA-256：control
  `be70ccfb1158e3b4325c205aae29c195aa693048ed29f0af48aa4ecb18eb907b` /
  `87451a4b085f13e737895a0576db793c9d783a3d4b04df6ceb3a3b350f97809c`；candidate
  `8fa4b8fbcd0459e2b4cbc8ba963a323564e5ed4f69f1e00a4ffa320d5baab7e7` /
  `1dd201424255dc2a6f799304279d6c6e9ace57e3eba04c90cd9a8c335922b7ce`。
- 输入均与 manifest 匹配：weights `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af`，
  T512 constants `b62aad82ac2179294170ccc34857b23219208c9a308cfb036328ab95c79f3d24`，
  hidden short `500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c`，
  hidden next `59127fb893bf66db7e2de997426c8a692a3645a00c8904b5056e72fc985c5d41`。
- `bash tests/fixed/unit/test_qnn_codec.sh`：softmax 标量及候选路径各 96 个用例通过；
  candidate 检查全表长度及首个零码之后的零尾部。构建契约及 G3 runner / replay 测试共
  59 项通过。两臂 stack audit 均为主链 5656/8192、worker 1936/4096 bytes。
- Fixed 修改后的 dynamic default 反汇编与 `build/dynamic-default-after-av-lut-20261217`
  比较：114 个共有函数逐指令一致。

## 无 profile 整块 ABBA

顺序 A1(control) → B1(candidate) → B2(candidate) → A2(control)，每次正式运行含 rep0
预热和 rep1–5 五个样本。统计 `steps.tsv` 的 `L=0,T=512` 完整调用 wall，position 512
decode 不混入。单位 ms。

| Run | 臂 | P50 | 范围 |
| --- | --- | ---: | ---: |
| A1 | control | 2019.505 | 2006.914–2056.812 |
| B1 | candidate | 2018.728 | 2005.819–2054.070 |
| B2 | candidate | 2036.058 | 2015.616–2047.614 |
| A2 | control | 2018.842 | 1980.575–2028.218 |
| pooled，10 samples/臂 | control | 2019.173 | 1980.575–2056.812 |
| pooled，10 samples/臂 | candidate | 2030.178 | 2005.819–2054.070 |

Candidate pooled P50 慢 11.005 ms（0.545%），两臂范围明显重叠；设备未锁频，结果为
ADVISORY，未证明整块收益。四轮所有 status 均为 0、backend 2、workers 4，prefill / next
提交长度分别为 512 / 513。四轮、每轮六次 repetition 的 prefill hidden/K/V 与 next
hidden/K/V 共 36 组哈希完全一致；prefill hidden SHA-256 为
`662aed21368d3a99e46bc052cbfa63f389a9f1c8e9cfe9abc2885444f78ca74b`。

## 结论与边界

状态：**不确定**（未晋级）。逐码结果一致，但没有证实直接查表能缩短完整调用；目前保留显式
实验开关，不改默认路径。softmax profile 子段仅约 16.8 ms，且候选 pooled wall 没有改善，
因此停止此方向，先重新 profile 找更大的互斥热点。不能据此推导其他场景、硬件利用率或模型
质量。

复验归档 `source/t512-softmax-direct-lookup-abba-20261219-evidence.tar.gz`，
SHA-256 `7d32804e28bd1c05b0f20eae560305d42e780d18a6bbc4a57dbb4864aaa63697`；
内部成员清单为 `archive-manifest.sha256`，归档含四轮原始输出、两臂 build/host/skel、
源码快照和输入身份。
