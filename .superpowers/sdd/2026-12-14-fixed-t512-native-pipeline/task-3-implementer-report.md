# Task 3 实现报告

基线：`7503ecf05e360bd54cef49373bde8d1667d3373e`。首次实现提交：`8500c9f08c685c0df37e828d1da5a41f543e6d5d`。

## 复审修复

- P1：`fixed_prefill_encode_rows` 现与冻结 CPU reference 使用完全相同的顺序：先计算 `float32(offset * scale)` 下界，再按完整 U16 区间以 FP64 映射，最后执行 `floor(value + 0.5)`。真实 `hidden_short.f32` 的 458,752 个码已从 47 个差异降为 0。
- P2：RoPE 合同新增显式最终布局。投影输入保持 `[row][head][64]`；Q 输出为 `[head][row][64]`，K 输出为 `[row][head][64]`。绑定 trial 的 `q_rope=[14,512,64]` 和 `k_out=[512,2,64]` 均逐码一致。
- P2 边界：真实 trial 覆盖位置 0、63、64、511；位置 512 使用同一 trial 的真实最后一行 Q/K 码和冻结 reference 的 position-512 cos/sin 生成，Q 896 码、K 128 码均逐码一致。
- P3：新增仓库内可执行 fixture 生成器；它先校验 manifest、trial identity、`graph_net.json` 和 `graph.bin`，只向新的 `build/` 子目录写产物与 SHA identity。补齐全部入口的空指针、零维、`SIZE_MAX`/乘法溢出和失败不写哨兵测试；SwiGLU 新增元素字节数溢出检查。

## TDD 证据

1. 生成器红测：3 个单测因 `tools/fixed/generate_fixed_prefill_fixture.py` 不存在而全部报 `FileNotFoundError`；最小实现后普通模式和 `python -O` 均为 3/3 PASS。
2. P1 红测：真实输入输出为 `real hidden differences=47 first=1450 input=0.68664324283599854 actual=3872 expected=3873`；修改唯一编码公式后输出 `real hidden differences=0`。
3. P2 红测：测试先因布局枚举和字段不存在而编译失败；最小合同扩展后 Q 458,752 码、K 65,536 码及 position-512 的 1,024 码均为 0 差异。
4. P3 红测：SwiGLU `count=SIZE_MAX` 发生段错误；增加写入元素大小上界检查后，所有失败路径均返回错误且哨兵不变。
5. Mutation：原有投影 near-half、KV 奇偶偏置、FP32 SiLU 三个 mutation 均被抓住；新增强制 row-major 和强制 head-major 两个布局 mutation，分别由真实 Q/K dump 抓住。

## Fixture 入口

实际执行命令如下，输出目录必须尚不存在且位于 `build/`：

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=tools/fixed:tools/common /usr/bin/python3 \
  tools/fixed/generate_fixed_prefill_fixture.py \
  /home/maxin/Code/QNN/QCS8550_Decoder_Quant/build/wt-qnn-q3-batch-kv/build/q3-t512-reset-range-trial \
  build/device-inputs/hidden_short.f32 \
  build/task3-review-fixture
```

绑定身份：

- `hidden_short.f32`：`500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c`
- trial identity：`f76d63f3b55a8f1a1b4ea39c55b5fa045c76d1a839b3c94d4dbd58dea795e966`
- `graph_net.json`：`252c6b7acc1b93e2ee8085feafe9be846161456911fb5b821b5ddfbceab6dd50`
- `graph.bin`：`a3e8c8f7ebc7fd46ec15e20cfbe5365259b160ee3525b539c358079997c3acff`

大 fixture 不提交；专项脚本每次在 `build/` 临时重建并退出时删除。完整产物 SHA 写入生成目录的 `identity.json`。

## 逐码覆盖

成功输出逐码覆盖共 1,127,437 码：原 Task 3 合成/冻结向量 143,373 码，真实 hidden 458,752 码，真实 Q RoPE 458,752 码，真实 K RoPE/transpose 65,536 码，真实派生 position-512 Q/K 1,024 码。另有失败不写哨兵覆盖，不计入成功输出码数。

## 验证

- `bash tests/fixed/unit/test_fixed_prefill_kernels.sh`：PASS；普通与 `python -O` 生成器单测 3/3，真实 fixture 重建成功，5 个 mutation 全被抓住。
- `bash tests/fixed/unit/test_qnn_codec.sh`：codec、linear、96 例 fixed Softmax 全部 PASS。
- `python3 tests/fixed/unit/test_prepare_fixed_t512.py`：11/11 PASS，包含冻结 trial manifest 绑定回归。
- `bash -n tests/fixed/unit/test_fixed_prefill_kernels.sh`、`git diff --check`：PASS。

## 残余风险

- 本提交仍是 G2 exact scalar oracle，不包含 HMX/HVX 批处理执行件，也不构成整块 45 ms 性能结论。
- 专项 fixture 生成依赖外部冻结 trial 目录；路径可通过 `FIXED_T512_TRIAL` 覆盖，但内容必须通过仓库 manifest 和 trial identity 校验。
- 按收敛要求未运行无关全仓长测；已运行专项、mutation、qnn codec 和直接相关 manifest 回归。
