# Fixed T512 投影复用与 KV panel 探索

## 范围和身份

场景是已登记输入的空 KV T512 prefill，完整调用另检查位置 512 decode。以下实验使用
QCS8550 / kalama、transport 1，序列号 SHA-256 为
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
所有设备输出均已归档并登记至 `artifacts/manifest.sha256`。源码来自未提交工作树，
具体源码快照和编译身份各随归档保存。设备与 host 日历不同；时钟未锁定，结果均为
ADVISORY。

两个生产实验开关均须显式启用，默认实现不变：

- `DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE`：逐通道预计算乘子和零点修正；每次
  投影在临时缓冲内一次产码，全部成功才写出。保留原先的双层舍入顺序。
- `DECODER_BLOCK_FIXED_T512_KV_PANELS`：要求同时启用 `DECODER_BLOCK_FIXED_T512_AV_PREFIX`。
  空 KV prefill 内只打包每个新 64 行 tile 的 K/V panel，供后续 tile 复用；一次调用的
  panel 会话严格按 tile 推进并在成功或失败时结束。已打包历史在会话内不可改写。

## 全尺寸权重复用探针

先对 gate、up、down，再扩展至七投影。每个权重块装入 VTCM 后连续服务 2、4 或
8 个 64 行 activation tile。探针使用真实尺寸、登记权重与参考中间输入；
结果仍读取并合并双平面整数和，不含重定标。每个投影分别做一次预热和五次采样，
每次候选结果均与生产投影逐字节比较；七投影每次共 6,488,064 个整数和。

| 复用 tile 数 | 申请 VTCM 字节 | 七投影权重复制字节 |
| ---: | ---: | ---: |
| 原调度，每次 1 tile | 未在此探针重新申请 | 119275520 |
| 2 | 2056192 | 59637760 |
| 4 | 3301376 | 29818880 |
| 8 | 5791744 | 14909440 |

字节数是程序对实际执行的权重复制累计，不是硬件总线计数。VTCM 是本探针实际申请
并成功取得的资源总量；生产会话与其他资源竞争时是否仍可取得尚未验证。
8 tile 复用的单投影含打包、权重复制、HMX API、读回和合并 p50 如下：

| Q | K | V | O | gate | up | down |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.835 ms | 1.956 ms | 1.966 ms | 3.829 ms | 13.280 ms | 13.287 ms | 16.161 ms |

各投影分开采集，不能把各行 p50 之和当成七投影完整调用 p50；探针假定所需的
512 行输入已准备好，不含形成这些输入、跨阶段存储、提交或 RPC。分段计时仍有插桩
开销，HMX API 区间不等于硬件 active time。探针证明当前权重块可在实机跨行复用，
**尚未将该调度接入整块生产流水线**。8 tile 时仅 gate、up、down 三个独立投影的
各自 p50 已分别为 13.280、13.287、16.161 ms，不能假设单靠隐藏权重搬运即可达到
七投影 16 ms 预算。

FFN 初测归档
`source/t512-weight-reuse-probe-20261216-evidence.tar.gz` SHA-256
`ec8ae033aa4f336d7079fc3932a5f3f1d1ac5d11ac5d9bf8fe8836a6f0cfa4f1`；
七投影归档 `source/t512-weight-reuse-seven-20261216-evidence.tar.gz` SHA-256
`d5a12aa5a37421e2576b743b992249f0028a098561c040f7bd5efa3db1146044`。
输入身份另绑定此前登记的全尺寸投影探针归档。

## 投影重定标

按已登记图和输入独立生成七投影输出码，生成的输入及参考归档
`source/t512-full-project-code-fixture-20261216.tar.gz` SHA-256
`f3f3444a7728a18803625b4c5fff784df55223be6c4097494229d66cd9bc5ca1`。
真机探针的预热和五次采样中，每次 6,488,064 个重定标输出码均与独立 CPU 图逐码
相同；另逐字节核对了相同数量的 HMX 整数和。重定标分段 p50 **4981.333 ms**，
范围 **4977.673–5013.023 ms**。

此前原算法分段 p50 为 16722.203 ms；两次探针不是交错 A/B，且新探针增加了
逐码检查，不能将两者差值视为严格的性能收益。它们均是局部分段，不是整块 wall。
归档 `source/t512-project-precompute-probe-20261216-evidence.tar.gz` SHA-256
`618f34344b321ec11c14bf4b647abe2135c749a48c96ade38e6681045c8e9cdd`。

## KV panel 中间码与整块

真实 HMX 的 G3 链覆盖 QK、scale/mask/reorder、P16 softmax 和 AV，使用四 worker，
由探针请求 turbo 投档，**不能与无客户端投档的整块结果直接比较**。每次检查可见
QK、score、P16 各 1,838,592 码和 AV 458,752 码。

| 参考输入与采样 | AV 前缀对照 p50 | panel 候选 p50 | 逐码结果 |
| --- | ---: | ---: | --- |
| 已登记合成全尺寸 fixture，A/B/B/A，各合并 10 次 | 1624.701 ms | 1624.572 ms | 24 次均零差 |
| 已登记实际 hidden 的独立 CPU 图，A/B，各 5 次 | 1631.524 ms | 1631.307 ms | 含预热 12 次均零差 |

合成 fixture 的合并范围分别是 1617.236–1635.374 和 1611.492–1635.023 ms；
0.129 ms 的合并 p50 差落在波动范围内，不能认定 panel 带来稳定收益。
真实输入参考身份 SHA-256 为
`43a31b55cb73477ea7cea987170049d25a1b1cb687af262940af5ea3cc2209cb`。
合成 A/B/B/A 归档 `source/t512-g3-panel-abba-20261216-evidence.tar.gz` SHA-256
`a91db76f622d0b996e00e428a2a5e552c682625523dd2238b525e823e914c71e`；
实际输入 A/B 归档 `source/t512-g3-real-input-ab-20261216-evidence.tar.gz` SHA-256
`62aededbb6a655799f6160c3002a3e1b9fa598b62901665297c2c839c311b92c`。

整块未请求客户端性能投档，各进行一次预热和五次采样；这两轮未交错：

| 候选 | T512 完整调用 p50 | 范围 |
| --- | ---: | ---: |
| AV 前缀 + 投影预计算 | 14031.736 ms | 14010.193–14059.796 ms |
| AV 前缀 + 投影预计算 + KV panel | 14131.921 ms | 14124.835–14145.670 ms |

两轮各六次 prefill 和 next 的 hidden/K/V 共六个输出均与独立 CPU 参考逐码相同，
每次长度均为 512、513；这些结果不覆盖其他输入。未交错整块采样不能证明 panel
导致上表差异，也不能用来证明投影或 panel 的独立收益。两轮归档分别为
`source/t512-precompute-prefix-fullcall-20261216-evidence.tar.gz` 和
`source/t512-panels-precompute-fullcall-20261216-evidence.tar.gz`，SHA-256 分别为
`950e92c47a4ef62dd4a7f2cfdd002985447c91058d449c3e56c1576dbbcf01fb`、
`424e80d3fa66fdbe9dd6e4efe195cf9bf571ec347560eac029289deacb49a6a2`。

主机测试覆盖重定标近半舍入、饱和、非法值及两处分配失败时输出不变；
panel 测试覆盖跳 tile 拒绝、错误重试和会话重置。既有 fake-pipeline 和 service
回归覆盖阶段失败及提交原子性；这些测试不能替代所有真机故障注入。

## 未完成

当前生产调度仍逐 tile 重搬投影权重；全尺寸复用探针尚未接入完整 T512。
KV panel 暂无可判定的稳定收益，不提升为默认。重定标和其他 CPU 尾部仍远超工程预算。
Q3 prefill 数值门仍待签核，官方 QNN 正式 p50 及同输入、同投档、同边界交错采集
尚未完成；45 ms 仅为工程预算。
