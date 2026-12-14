# Fixed 原生 T512 批处理管线实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 fixed 路线实现仅接受单 token 或完整 T512 的原生批处理执行件，使 T512 和位置 512 decode 的 hidden/K/V 与独立 CPU 参考逐码一致，并完成 G2、G3 与整块真机测量。

**Architecture:** 新增包含 graph 2 T512 编码和 graph 0 C4096 decode 编码的组合 profile；DSP 以 64 行 tile 运行 fixed 专用 HMX 投影、QK/AV、已验证 G1 Softmax 和精确 SwiGLU。所有 T512 输出和 KV 先写 staging，完整成功后一次提交长度 512，随后复用现有单 token decode 推进到 513。

**Tech Stack:** C99、Hexagon v73 HVX/HMX、HexKL micro、QuRT worker、FastRPC/QAIC、Python 3 unittest、Hexagon simulator、fake-adb。

**Spec:** `docs/fixed/specs/2026-12-14-fixed-t512-native-pipeline-design.md`

## Global Constraints

- fixed 只接受 `rows == 1` 或 `rows == 512`，其他行数返回 `DECODER_BLOCK_ARGUMENT`。
- `rows == 512` 只允许 `expected == 0` 且当前长度为 0；成功长度变为 512。
- T512 K/V 固定使用 C4096 U16 与对应 U8 编码，后续位置 512 decode 使用同一 session。
- 开发数值门是同一试构图、同一输入下 hidden/K/V 对独立 CPU 参考逐码一致。
- HMX 不可用或任一阶段失败时不得提交输出、KV、K8/V8 或长度，不得静默回退。
- T512 只由 `-DDECODER_BLOCK_FIXED_T512` 显式启用，普通 fixed 构建行为不变。
- 外部图、权重、状态和设备输出必须先通过 SHA-256 身份校验。
- 所有生成文件写入 `build/`；文档为中文，数字必须与归档报告一致。
- G2 目标不高于 12 ms，G3 目标不高于 6 ms，完整 T512 目标不高于 45 ms；未达标仍完成正确链路并如实报告。

---

## 文件结构

- `tools/fixed/prepare_fixed_t512.py`：从已验证试构图和 C4096 profile 生成组合 profile。
- `src/fixed/dsp/fixed_prefill_kernels.c/.h`：批量输入编码、投影尾部、RoPE、SwiGLU、布局辅助。
- `src/fixed/dsp/fixed_prefill_hmx.c/.h`：fixed 专用 HMX 生命周期、七投影、QK 和 AV。
- `src/fixed/dsp/fixed_prefill.c/.h`：八个 tile 的调度、staging、故障传播和提交。
- `src/fixed/dsp/fixed_prefill_softmax.c/.h`：现有 G1 实现，补齐正式数据流约束，不改算术。
- `src/fixed/dsp/fixed_block.c/.h`：组合 profile、T512 资源和单行/T512 分派。
- `src/fixed/rpc/service_fixed.c`：RPC 形状与字节数校验。
- `src/fixed/host/fixed_call.h`、`src/fixed/host/fixed.c`：批量 Host guard 和 prefill 场景。
- `tools/common/run_device.py`、`tools/common/summarize.py`：fixed prefill 采集和判定。
- `tests/fixed/`：profile、内核、block、RPC、simulator、fake-adb 和 replay 回归。

### Task 1: 组合 T512/C4096 Profile 打包器

**Files:**
- Create: `tools/fixed/prepare_fixed_t512.py`
- Create: `tests/fixed/unit/test_prepare_fixed_t512.py`
- Modify: `tests/run_all.sh`

**Interfaces:**
- Consumes: 已验证的 T512 `graph_net.json`、`graph.bin`、`identity.txt`；`fixed_c4096.bin`；`artifacts/manifest.sha256`。
- Produces: `build/.../fixed_t512.bin`；函数 `build_profile(trial: Path, decode_profile: bytes, fixed_weights: bytes, identity_sha256: str) -> bytes`。
- Profile graph ids: `0` 为 C4096 stateful decode，`2` 为 T512 prefill；RoPE 覆盖位置 `0..512`。

- [ ] **Step 1: 写 profile 合并失败测试**

在 `tests/fixed/unit/test_prepare_fixed_t512.py` 建立最小试构图 fixture，并写出以下断言：

```python
class PrepareFixedT512Test(unittest.TestCase):
    def test_combines_prefill_and_c4096_decode(self):
        image = fixed_t512.build_profile(self.trial, self.c4096, self.weights, self.identity_sha)
        parsed = prepare_fixed_inputs.read_profile(image)
        self.assertEqual(parsed["capacity"], 4096)
        self.assertEqual((parsed["rope_first"], parsed["rope_rows"]), (0, 513))
        self.assertTrue(any(graph == 2 for graph, _ in parsed["encodings"]))
        self.assertTrue(any(graph == 0 for graph, _ in parsed["encodings"]))

    def test_rejects_kv_encoding_mismatch(self):
        self.rewrite_trial_encoding("k_out", scale=0.5)
        with self.assertRaisesRegex(ValueError, "T512 and C4096 k_out differ"):
            fixed_t512.build_profile(self.trial, self.c4096, self.weights, self.identity_sha)

    def test_rejects_unbound_trial_graph(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            fixed_t512.build_profile(self.trial, self.c4096, self.weights, "0" * 64)

    def test_rejects_constant_or_weight_mismatch(self):
        for change in (self.rewrite_trial_q_bias, self.rewrite_trial_q_weight):
            with self.subTest(change=change.__name__):
                change()
                with self.assertRaisesRegex(ValueError, "trial and decode model identity differ"):
                    fixed_t512.build_profile(self.trial, self.c4096, self.weights, self.identity_sha)
```

- [ ] **Step 2: 运行测试并确认因模块缺失失败**

Run: `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.unit.test_prepare_fixed_t512 -v`

Expected: FAIL，`ModuleNotFoundError: No module named 'prepare_fixed_t512'`。

- [ ] **Step 3: 实现 graph 2 编码提取和组合 profile**

在 `tools/fixed/prepare_fixed_t512.py` 实现：

```python
PREFILL_GRAPH = 2
ROWS = 512
ROPE_ROWS = 513

def build_profile(trial: Path, decode_profile: bytes, fixed_weights: bytes,
                  identity_sha256: str) -> bytes:
    graph_files(trial, trial / "identity.txt", identity_sha256)
    decode = prepare_fixed_inputs.read_profile(decode_profile)
    require(decode["capacity"] == 4096, "decode profile is not C4096")
    spec = json.loads((trial / "graph_net.json").read_text())["graph"]
    prefill = collect_prefill_encodings(spec)
    verify_shared_kv(prefill, decode["encodings"])
    verify_dimensions(spec)
    constants = collect_verified_constants(trial / "graph.bin", spec)
    verify_constants_match_decode(constants, decode["constants"])
    verify_weights_match_fixed_image(trial / "graph.bin", spec, fixed_weights)
    rope = make_rope_codes(prefill, ROPE_ROWS)
    return pack_combined_profile(decode, prefill, constants, rope)
```

`verify_shared_kv` 必须逐项比较 `k_out`、`v_out`、`k_kv8`、`v_kv8` 的 scale 和 offset，并验证 U16/U8 scale 比为 256。`pack_combined_profile` 复用 `prepare_fixed_inputs.HEADER/ENCODING/CONSTANT`，拒绝重复 `(graph, name)`。

- [ ] **Step 4: 增加截断、尾随和 graph id 测试**

```python
def test_rejects_duplicate_or_unknown_graph(self):
    image = fixed_t512.build_profile(self.trial, self.c4096, self.weights, self.identity_sha)
    self.assertEqual(fixed_t512.known_graph_ids(image), {0, 2})
    for damaged in (image[:-1], image + b"\0"):
        with self.assertRaises(ValueError):
            fixed_t512.validate_profile(damaged)
```

- [ ] **Step 5: 运行 profile 测试和既有输入测试**

Run: `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.unit.test_prepare_fixed_t512 fixed.unit.test_prepare_fixed_inputs -v`

Expected: PASS。

- [ ] **Step 6: 将新测试加入总回归**

在 `tests/run_all.sh` 的 Python unittest 集合中加入 `fixed.unit.test_prepare_fixed_t512`，保持现有模块顺序不变。

- [ ] **Step 7: 提交 Task 1**

```bash
git add tools/fixed/prepare_fixed_t512.py tests/fixed/unit/test_prepare_fixed_t512.py tests/run_all.sh
git commit -m "feat: build combined fixed T512 profile"
```

### Task 2: 公共 Block/RPC 调用形状与原子状态契约

**Files:**
- Modify: `src/fixed/dsp/fixed_block.h`
- Modify: `src/fixed/dsp/fixed_block.c`
- Modify: `src/fixed/rpc/service_fixed.c`
- Modify: `tests/fixed/unit/test_fixed_block.c`
- Modify: `tests/fixed/integration/test_fixed_service.c`

**Interfaces:**
- Replaces: `fixed_block_run(block, expected, hidden, output)`。
- Produces: `fixed_block_run(block, expected, rows, hidden, output)`；本任务保持普通 fixed 只接受 `rows == 1`。
- Task 6 在 `DECODER_BLOCK_FIXED_T512` 构建中增加 `rows == 512` 分支；因此本任务提交后每个现有构建仍可独立链接和测试。

- [ ] **Step 1: 写 block 行数拒绝和状态保持测试**

将单行调用改为显式 `rows=1`，并新增：

```c
memcpy(again, output, sizeof output);
const unsigned before = fixed_block_length(block);
CHECK(fixed_block_run(block, before, 2, hidden, output) == DECODER_BLOCK_ARGUMENT);
CHECK(fixed_block_length(block) == before);
CHECK(!memcmp(output, again, sizeof output));
```

T512 构建测试还应断言 `expected != 0`、非空历史和非法 profile 都被拒绝且 KV 不变。

- [ ] **Step 2: 运行 block 测试并确认签名不匹配失败**

Run: `bash tests/fixed/integration/test_fixed_service.sh`

Expected: FAIL，编译器报告 `fixed_block_run` 参数数量不匹配。

- [ ] **Step 3: 修改 block API 并保留单行实现**

在 `fixed_block.h` 声明：

```c
int fixed_block_run(struct fixed_block *block, unsigned expected, unsigned rows,
                    const float *hidden, uint16_t *output);
```

把现有函数体移为 `static int run_one(...)`，新入口先只接受单行：

```c
int fixed_block_run(struct fixed_block *b, unsigned expected, unsigned rows,
                    const float *hidden, uint16_t *output) {
    if (rows == 1) return run_one(b, expected, hidden, output);
    return DECODER_BLOCK_ARGUMENT;
}
```

- [ ] **Step 4: 写 RPC 字节数和输出不提交测试**

在 `test_fixed_service.c` 将 `RUN` 宏改为接收 hidden/y 字节数，并新增：

```c
RUN(1, 2, sizeof hidden, sizeof y);
CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 1);
CHECK(!memcmp(y, y_before, sizeof y));
RUN(1, 512, sizeof hidden, sizeof y);
CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 1);
```

T512 专用 service fixture 使用 `512 * HIDDEN` 输入和输出，错误响应后验证整块输出哨兵未变。

- [ ] **Step 5: 实现 service 的行数感知 shape 校验**

使用溢出安全的 `size_t` 计算期望字节数：

```c
static int fixed_shape(int rows, int hidden_n, int y_n) {
    if (rows != 1) return 0;
    const size_t r = (size_t)rows;
    const size_t hb = r * DECODER_BLOCK_HIDDEN * sizeof(float);
    const size_t yb = r * DECODER_BLOCK_HIDDEN * sizeof(uint16_t);
    return hb <= INT_MAX && yb <= INT_MAX && hidden_n == (int)hb && y_n == (int)yb;
}
```

调用 `fixed_block_run(s->block, expected, rows, ...)`。只有返回 OK 时设置 backend/workers；无论成功失败都从 block 读取已提交长度。
Task 7 在 T512 源已可链接后把合法集合扩展为 1 和 512。

- [ ] **Step 6: 运行 block 和 RPC 回归**

Run: `bash tests/fixed/integration/test_fixed_service.sh`

Expected: PASS，且既有单行 block/service 用例仍通过。

- [ ] **Step 7: 提交 Task 2**

```bash
git add src/fixed/dsp/fixed_block.h src/fixed/dsp/fixed_block.c src/fixed/rpc/service_fixed.c \
  tests/fixed/unit/test_fixed_block.c tests/fixed/integration/test_fixed_service.c
git commit -m "refactor: define fixed single-row and T512 calls"
```

### Task 3: T512 精确标量内核与 G2 Oracle

**Files:**
- Create: `src/fixed/dsp/fixed_prefill_kernels.h`
- Create: `src/fixed/dsp/fixed_prefill_kernels.c`
- Create: `tests/fixed/unit/test_fixed_prefill_kernels.c`
- Create: `tests/fixed/unit/test_fixed_prefill_kernels.sh`
- Modify: `tests/run_all.sh`

**Interfaces:**
- Produces: `fixed_prefill_encode_rows`、`fixed_prefill_project_codes`、`fixed_prefill_rope_rows`、`fixed_prefill_swiglu_codes`、`fixed_prefill_narrow_kv_rows`。
- Consumes: graph 2 `struct fixed_encoding`、投影整数和、权重 row sum/scale、64-row tile。
- 所有函数在参数失败时不写目标缓冲。

- [ ] **Step 1: 写输入编码和投影尾部失败测试**

`test_fixed_prefill_kernels.c` 先定义来自 CPU reference 的固定向量，覆盖正常、饱和和 near-half：

```c
static void test_project_codes(void) {
    const int64_t sum[] = {0, 255 * 127, -255 * 127, 123456789};
    const int32_t row_sum[] = {0, 127, -127, 33};
    const float scale[] = {0.0f, 0.001f, 0.001f, 0.00003125f};
    uint16_t out[4] = {9, 9, 9, 9};
    const uint16_t expected[] = {32768, 33022, 32514, 65535};
    CHECK(!fixed_prefill_project_codes(sum, row_sum, scale, 1, 4,
                                       (struct fixed_encoding){0.01, -32768},
                                       (struct fixed_encoding){0.02, -32768}, out));
    CHECK(!memcmp(out, expected, sizeof out));
}
```

测试数据必须由 `tools/fixed/run_qnn_prefill_candidate.py` 的 `htp_product` 生成并在文件顶部记录生成命令，不能手算后直接相信常量。

- [ ] **Step 2: 运行测试并确认头文件缺失失败**

Run: `bash tests/fixed/unit/test_fixed_prefill_kernels.sh`

Expected: FAIL，`fixed_prefill_kernels.h` 不存在。

- [ ] **Step 3: 实现批量输入编码和投影码恢复**

头文件声明：

```c
int fixed_prefill_encode_rows(const float *input, size_t rows, size_t width,
                              struct fixed_encoding out, uint16_t *codes);
int fixed_prefill_project_codes(const int64_t *sum, const int32_t *row_sum,
                                const float *weight_scale, size_t rows, size_t outputs,
                                struct fixed_encoding in, struct fixed_encoding out,
                                uint16_t *codes);
```

`fixed_prefill_project_codes` 对 `[rows][outputs]` 每项调用与 `fixed_product_code` 相同的两级舍入规则；先完整验证指针、行列和编码，再写输出。输入编码使用 CPU reference 的 FP64 combined half-away 规则。

- [ ] **Step 4: 写 RoPE 和 K/V 窄化测试**

加入 64 行、14 Q head、2 KV head 的 fixture，比较 `q_rope`、`k_out` 和 K8/V8。至少覆盖位置 0、63、64、511、512，并验证 K/V scale 比不为 256 时返回错误且不写输出。

```c
CHECK(fixed_prefill_narrow_kv_rows(k, v, 64, k_u16, k_u8, v_u16, v_u8,
                                   actual_k8, actual_v8) == 0);
CHECK(!memcmp(k_u8, expected_k8, sizeof expected_k8));
CHECK(!memcmp(v_u8, expected_v8, sizeof expected_v8));
```

- [ ] **Step 5: 实现批量 RoPE 和 K/V 窄化**

声明并实现：

```c
int fixed_prefill_rope_rows(const uint16_t *x, size_t rows, size_t heads,
                            const uint16_t *cos, const uint16_t *sin,
                            const float *sign, const struct fixed_rope_encodings *e,
                            uint16_t *output);
int fixed_prefill_narrow_kv_rows(const uint16_t *k, const uint16_t *v, size_t rows,
                                 struct fixed_encoding k16, struct fixed_encoding k8,
                                 struct fixed_encoding v16, struct fixed_encoding v8,
                                 uint8_t *k_codes, uint8_t *v_codes);
```

保持现有 `rope` 的 swap、sign、cos、sin、add 顺序；批量函数只扩展行维，不合并节点。

- [ ] **Step 6: 写 SiLU 表和 SwiGLU 逐码测试**

从试构图导出 4096 个实际 gate/up 对和边界组合，断言标量实现与 CPU reference `silu_product` dump 逐码一致：

```c
CHECK(fixed_prefill_silu_table(gate, sigmoid, silu, table, 65536) == 0);
CHECK(fixed_prefill_swiglu_codes(gate_code, up_code, 4096, table,
                                  silu, up, product, actual) == 0);
CHECK(!memcmp(actual, expected, sizeof expected));
```

- [ ] **Step 7: 实现标量 SiLU/SwiGLU oracle**

声明：

```c
int fixed_prefill_silu_table(struct fixed_encoding gate, struct fixed_encoding sigmoid,
                             struct fixed_encoding silu, uint16_t *table, size_t entries);
int fixed_prefill_swiglu_codes(const uint16_t *gate, const uint16_t *up, size_t count,
                               const uint16_t *table, struct fixed_encoding silu,
                               struct fixed_encoding up_encoding, struct fixed_encoding out,
                               uint16_t *product);
```

表生成和乘法使用 CPU reference 的 FP64 节点输出规则；不可用 `fixed_silu_table` 的 FP32 结果替代。

- [ ] **Step 8: 运行新内核、变异和既有 codec 测试**

Run: `bash tests/fixed/unit/test_fixed_prefill_kernels.sh && bash tests/fixed/unit/test_qnn_codec.sh`

Expected: 两者 PASS；`-DFIXED_PREFILL_MUTATION=1` 构建必须由 near-half 用例判错。

- [ ] **Step 9: 加入总回归并提交 Task 3**

```bash
git add src/fixed/dsp/fixed_prefill_kernels.c src/fixed/dsp/fixed_prefill_kernels.h \
  tests/fixed/unit/test_fixed_prefill_kernels.c tests/fixed/unit/test_fixed_prefill_kernels.sh tests/run_all.sh
git commit -m "feat: add exact fixed T512 scalar kernels"
```

### Task 4: Fixed 专用 HMX 七投影与 G2 批处理

**Files:**
- Create: `src/fixed/dsp/fixed_prefill_hmx.h`
- Create: `src/fixed/dsp/fixed_prefill_hmx.c`
- Create: `tests/fixed/unit/test_fixed_prefill_hmx.c`
- Create: `tests/fixed/unit/test_fixed_prefill_hmx.sh`
- Create: `tests/fixed/probes/t512_g2/probe.c`
- Create: `tests/fixed/probes/t512_g2/run_sim.sh`
- Create: `tests/fixed/probes/t512_g2/run_device.sh`

**Interfaces:**
- Produces opaque `struct fixed_prefill_hmx`。
- Lifecycle: `fixed_prefill_hmx_create`、`fixed_prefill_hmx_lock`、`fixed_prefill_hmx_unlock`、`fixed_prefill_hmx_destroy`。
- Projection: `fixed_prefill_hmx_project(h, op, input, rows, &sums)`，`rows` 为 64，`sums` 是 `[64][outputs]` INT64。

- [ ] **Step 1: 写 fake backend 生命周期和参数测试**

主机单元测试用 `FIXED_PREFILL_HMX_FAKE` 编译，并断言创建失败逆序清理、重复锁拒绝、非法 op/对齐/rows 不写输出：

```c
CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
CHECK(fixed_prefill_hmx_lock(h) == 0);
CHECK(fixed_prefill_hmx_project(h, 0, activation, 63, &sum) != 0 && sum == NULL);
fixed_prefill_hmx_unlock(h);
fixed_prefill_hmx_destroy(h);
CHECK(fake_live_allocations == 0);
```

- [ ] **Step 2: 运行测试并确认模块缺失失败**

Run: `bash tests/fixed/unit/test_fixed_prefill_hmx.sh`

Expected: FAIL，`fixed_prefill_hmx.h` 不存在。

- [ ] **Step 3: 实现权重预排布和 HMX 生命周期**

头文件声明：

```c
enum { FIXED_PREFILL_ROWS = 64, FIXED_PREFILL_OPS = 7 };
struct fixed_prefill_hmx;
int fixed_prefill_hmx_create(const int8_t *const weights[FIXED_PREFILL_OPS],
                             const int widths[FIXED_PREFILL_OPS],
                             const int outputs[FIXED_PREFILL_OPS],
                             size_t ops,
                             struct fixed_prefill_hmx **out);
int fixed_prefill_hmx_lock(struct fixed_prefill_hmx *h);
void fixed_prefill_hmx_unlock(struct fixed_prefill_hmx *h);
void fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *h);
```

实现只移植 `src/dynamic/dsp/linear_hmx.c` 中通用的两平面 U16 激活、INT8 权重 tile 和 INT32 readback 机制；文件不包含 dynamic 头文件。`ops` 必须等于 7。每个输出通道预存 `row_sum`，VTCM 大小计算使用溢出检查。

- [ ] **Step 4: 实现 64 行投影精确整数和**

```c
int fixed_prefill_hmx_project(struct fixed_prefill_hmx *h, int op,
                              const uint16_t *input, size_t rows,
                              const int64_t **sums);
```

激活按 `u = lo + 256 * hi` 拆平面，不做 dynamic A16 中心化；输出恢复 `sum(w * u)`。每个 op 的 K/N 必须与 q/k/v/o/gate/up/down 固定形状一致。

- [ ] **Step 5: 写 HMX 与标量矩阵乘逐位测试**

用 7 个真实形状的裁剪 fixture 和极值矩阵，比较 HMX 整数和与 INT64 标量：

```c
for (size_t t = 0; t < 64; ++t)
    for (size_t n = 0; n < outputs; ++n)
        CHECK(hmx_sum[t * outputs + n] == scalar_dot(weights + n * width,
                                                     input + t * width, width));
```

模拟器变异构建交换高低平面，测试必须失败。

- [ ] **Step 6: 接入 G2 投影尾部和 SwiGLU HVX**

在 probe 中按 q/k/v/o/gate/up/down 顺序运行 HMX，调用 Task 3 的 `fixed_prefill_project_codes`。为 SwiGLU 增加 HVX 实现：

```c
int fixed_prefill_swiglu_hvx(const uint16_t *gate, const uint16_t *up, size_t count,
                             const uint16_t *table, struct fixed_encoding silu,
                             struct fixed_encoding up_encoding, struct fixed_encoding out,
                             uint16_t *product);
```

HVX 与 Task 3 标量 oracle 对同一实际 fixture 逐码一致。

- [ ] **Step 7: 运行 simulator G2 数值测试**

Run: `bash tests/fixed/probes/t512_g2/run_sim.sh build/fixed-t512-g2-sim`

Expected: 七投影整数和、输出码、SwiGLU 码全部 PASS；变异臂被判错。

- [ ] **Step 8: 提交 Task 4**

```bash
git add src/fixed/dsp/fixed_prefill_hmx.c src/fixed/dsp/fixed_prefill_hmx.h \
  src/fixed/dsp/fixed_prefill_kernels.c src/fixed/dsp/fixed_prefill_kernels.h \
  tests/fixed/unit/test_fixed_prefill_hmx.c tests/fixed/unit/test_fixed_prefill_hmx.sh \
  tests/fixed/probes/t512_g2
git commit -m "feat: add fixed T512 HMX projections"
```

### Task 5: HMX QK、G1 Softmax、HMX AV 与 G3

**Files:**
- Modify: `src/fixed/dsp/fixed_prefill_hmx.h`
- Modify: `src/fixed/dsp/fixed_prefill_hmx.c`
- Modify: `src/fixed/dsp/fixed_prefill_softmax.h`
- Modify: `src/fixed/dsp/fixed_prefill_softmax.c`
- Create: `tests/fixed/unit/test_fixed_prefill_attention.c`
- Create: `tests/fixed/unit/test_fixed_prefill_attention.sh`
- Create: `tests/fixed/probes/t512_g3/probe.c`
- Create: `tests/fixed/probes/t512_g3/run_sim.sh`
- Create: `tests/fixed/probes/t512_g3/run_device.sh`

**Interfaces:**
- Consumes: `[512][128]` K8/V8、`[64][896]` Q U16、graph 2 编码。
- Produces: QK `[14][64][512]` U16、P16 同形状、AV `[64][896]` U16。
- HMX methods: `fixed_prefill_hmx_qk`、`fixed_prefill_hmx_av`。

- [ ] **Step 1: 写 QK 因果边界和整数修正测试**

`test_fixed_prefill_attention.c` 使用 2 KV head、14 Q head 的小型确定 fixture，分别检查 tile first 0、64、448。对可见位置比较 CPU reference score 码，不可见位置写哨兵并确认 QK 不要求读取它们：

```c
CHECK(fixed_prefill_hmx_qk(h, query, 64, first, k8, ksum, q_encoding,
                           k_encoding, qk_encoding, score) == 0);
for (size_t h = 0; h < 14; ++h)
    for (size_t q = 0; q < 64; ++q)
        CHECK(!memcmp(score[h][q], expected[h][q], (first + q + 1) * sizeof(uint16_t)));
```

- [ ] **Step 2: 运行测试并确认 QK API 缺失失败**

Run: `bash tests/fixed/unit/test_fixed_prefill_attention.sh`

Expected: FAIL，`fixed_prefill_hmx_qk` 未声明。

- [ ] **Step 3: 实现 K8 排布和 HMX QK**

声明：

```c
int fixed_prefill_hmx_qk(struct fixed_prefill_hmx *h, const uint16_t *query,
                         size_t rows, size_t first, const uint8_t *key,
                         const int32_t *key_sum, struct fixed_encoding query_encoding,
                         struct fixed_encoding key_encoding, struct fixed_encoding out,
                         uint16_t *score);
```

按 KV head 把 7 个 Q head 组成 HMX 行。U8 K 转成 I8 权重平面时保留 `-128` 修正；输出恢复 `sum(k8 * q16)`，再应用 K offset、Q offset 和 `fixed_product_code` 同序规则。只写每个 query 的 `first + row + 1` 个可见 score。

- [ ] **Step 4: 写 G1 正式布局测试**

扩展现有 softmax 测试，直接传入 `[14][64][512]` score 和全局 query first，断言：

```c
CHECK(fixed_prefill_softmax_tile(score, first, table, entries, 1, probability) == 0);
CHECK(!memcmp(probability, expected_p16, sizeof expected_p16));
CHECK(all_unseen_codes_are_zero(probability, first));
```

接口内部仍逐行调用已验证 `fixed_prefill_softmax`；不可改变指数表、倒数或修正规则。

- [ ] **Step 5: 实现 tile Softmax worker 分派**

在 worker job 中携带 `first` 和 tile 行数，任务索引为 `head * 64 + row`：

```c
const size_t visible = first + row + 1;
status = fixed_prefill_softmax(scores + job * 512, visible, table, entries,
                               allow_hvx, probability + job * 512);
memset(probability + job * 512 + visible, 0, (512 - visible) * sizeof(uint16_t));
```

- [ ] **Step 6: 写 AV 精确码测试**

用 CPU reference P16/V8 fixture 覆盖 `visible=1,64,65,512`，比较 `[14][64]` head 输出码；加入 P16 sum 小于、等于和接近 65536 的组合。

- [ ] **Step 7: 实现 HMX AV**

声明：

```c
int fixed_prefill_hmx_av(struct fixed_prefill_hmx *h, const uint16_t *probability,
                         size_t rows, size_t first, const uint8_t *value,
                         struct fixed_encoding probability_encoding,
                         struct fixed_encoding value_encoding, struct fixed_encoding out,
                         uint16_t *attention);
```

P16 作为 U16 激活，V8 作为 I8 权重并加 128 修正。每个 query 只累加可见行；恢复 `p_total` 和 V column sum，按 fixed AV 的 correction 与两级舍入得到 U16 `av`。

- [ ] **Step 8: simulator 逐码跑通 G3 链路**

Run: `bash tests/fixed/probes/t512_g3/run_sim.sh build/fixed-t512-g3-sim`

Expected: QK、P16、AV 与 CPU fixture 逐码一致；输出包含 `G3 cases=<n> failed=0`。

- [ ] **Step 9: 提交 Task 5**

```bash
git add src/fixed/dsp/fixed_prefill_hmx.c src/fixed/dsp/fixed_prefill_hmx.h \
  src/fixed/dsp/fixed_prefill_softmax.c src/fixed/dsp/fixed_prefill_softmax.h \
  src/fixed/dsp/fixed_project.c src/fixed/dsp/fixed_project.h \
  tests/fixed/unit/test_fixed_prefill_attention.c tests/fixed/unit/test_fixed_prefill_attention.sh \
  tests/fixed/probes/t512_g3
git commit -m "feat: add fixed T512 HMX attention"
```

### Task 6: 八 Tile 完整 Prefill 与原子提交

**Files:**
- Create: `src/fixed/dsp/fixed_prefill.h`
- Create: `src/fixed/dsp/fixed_prefill.c`
- Modify: `src/fixed/dsp/fixed_block.c`
- Modify: `src/fixed/dsp/fixed_block.h`
- Create: `tests/fixed/unit/test_fixed_prefill.c`
- Create: `tests/fixed/unit/test_fixed_prefill.sh`
- Modify: `tests/fixed/unit/test_fixed_block.c`

**Interfaces:**
- Produces: `fixed_prefill_create`、`fixed_prefill_destroy`、`fixed_prefill_run`。
- `fixed_prefill_run` 接收 512 行 FP32 hidden，成功写 512 行 U16 hidden/K/V staging；自身不修改 block 长度。
- `fixed_block_run` 在 `fixed_prefill_run` 成功后执行唯一正式提交。

- [ ] **Step 1: 写创建/销毁逆序清理测试**

用 `FIXED_PREFILL_FAKE_HMX` 和分配故障计数器遍历每个创建步骤：

```c
for (int fail = 1; fail <= FIXED_PREFILL_CREATE_STEPS; ++fail) {
    fixed_prefill_fail_allocation_at(fail);
    struct fixed_prefill *p = (void *)1;
    CHECK(fixed_prefill_create(&fixture, &p) == DECODER_BLOCK_RESOURCE);
    CHECK(p == NULL && fixed_prefill_live_allocations() == 0);
}
```

- [ ] **Step 2: 运行测试并确认模块缺失失败**

Run: `bash tests/fixed/unit/test_fixed_prefill.sh`

Expected: FAIL，`fixed_prefill.h` 不存在。

- [ ] **Step 3: 定义 prefill 配置和 staging**

头文件声明：

```c
struct fixed_prefill_config {
    const struct fixed_projection *weights;
    const struct fixed_encoding *tensor;
    const float *gamma1, *gamma2, *bias1, *bias2, *rope_sign;
    const uint16_t *q_bias, *k_bias, *v_bias, *cos, *sin;
    struct fixed_encoding q_bias_encoding, k_bias_encoding, v_bias_encoding;
    float epsilon, attention_scale;
};

int fixed_prefill_create(const struct fixed_prefill_config *config,
                         struct fixed_prefill **out);
void fixed_prefill_destroy(struct fixed_prefill *prefill);
int fixed_prefill_run(struct fixed_prefill *prefill, const float *hidden,
                      uint16_t *hidden_stage, uint16_t *key_stage, uint16_t *value_stage);
```

staging 使用溢出安全 helper 计算并分配，所有大缓冲 128 字节对齐。

同时把 `fixed_block.c` 的 graph 存储从 decode 的 `{STATEFUL=0, FIRST=1}` 扩展为
`{STATEFUL=0, FIRST=1, PREFILL=2}`。普通 C512/C4096 profile 仍按现有规则读取；组合 profile
要求 graph 0 和 graph 2 完整、graph 1 缺失。`read_graph`、SiLU 表和常量加载按实际存在的
graph 建立，不能用 graph 0 编码代替 graph 2。

- [ ] **Step 4: 写 tile 顺序和首错停止测试**

fake backend 记录每个阶段，期望序列为每 tile 的 `encode,rms1,qkv,rope,qk,softmax,av,o,residual1,rms2,gate_up,swiglu,down,residual2`。在每个阶段注入一次失败，断言后续阶段未运行，三个 staging 保持调用前哨兵。

- [ ] **Step 5: 实现八 tile 数据流**

`fixed_prefill_run` 在内部私有工作缓冲执行：

```c
for (size_t first = 0; first < DECODER_BLOCK_BATCH; first += FIXED_PREFILL_ROWS) {
    status = run_tile(prefill, hidden + first * DECODER_BLOCK_HIDDEN, first);
    if (status) break;
}
```

`run_tile` 严格按 graph 2 节点顺序调用 Task 3-5 接口。完整成功后才复制内部 hidden/K/V 到调用者 staging；失败不复制。

- [ ] **Step 6: 写 block 原子提交测试**

创建 T512 profile block，先保存长度、正式 KV 和输出哨兵。在 tile 0、3、7 的不同阶段注入失败：

```c
CHECK(fixed_block_run(block, 0, 512, hidden512, output512) == DECODER_BLOCK_RESOURCE);
CHECK(fixed_block_length(block) == 0);
CHECK(!memcmp(output512, output_before, sizeof output_before));
fixed_block_read_kv(block, k_after, v_after);
CHECK(!memcmp(k_after, k_before, sizeof k_before));
```

- [ ] **Step 7: 接入成功提交和位置 512 decode**

`fixed_block_run` 在 prefill 成功后按顺序执行：复制 512 行 K、复制 512 行 V、更新正式 K8/V8 和 k_sums、复制 RPC 输出、最后设置 `length = 512`。随后测试：

```c
CHECK(fixed_block_run(block, 0, 512, hidden512, output512) == DECODER_BLOCK_OK);
CHECK(fixed_block_length(block) == 512);
CHECK(fixed_block_run(block, 512, 1, hidden_next, output_next) == DECODER_BLOCK_OK);
CHECK(fixed_block_length(block) == 513);
```

- [ ] **Step 8: 运行 prefill、block 和 service 测试**

Run: `bash tests/fixed/unit/test_fixed_prefill.sh && bash tests/fixed/integration/test_fixed_service.sh`

Expected: PASS；故障注入用例逐项证明不提交。

- [ ] **Step 9: 提交 Task 6**

```bash
git add src/fixed/dsp/fixed_prefill.c src/fixed/dsp/fixed_prefill.h \
  src/fixed/dsp/fixed_block.c src/fixed/dsp/fixed_block.h \
  tests/fixed/unit/test_fixed_prefill.c tests/fixed/unit/test_fixed_prefill.sh \
  tests/fixed/unit/test_fixed_block.c
git commit -m "feat: run fixed T512 with atomic commit"
```

### Task 7: 显式构建开关、Host Guard 与 Prefill Runner

**Files:**
- Modify: `scripts/build.sh`
- Modify: `tests/common/test_build_contract.py`
- Modify: `src/fixed/host/fixed_call.h`
- Modify: `src/fixed/host/fixed.c`
- Modify: `tools/common/run_device.py`
- Modify: `tests/fixed/fake_adb/test_run_fixed.py`
- Modify: `tests/fixed/integration/test_fixed_service.sh`

**Interfaces:**
- Build: `bash scripts/build.sh build/<name> -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512`。
- Host scene: `decoder_block_host prefill smoke|formal`。
- Runner fixed prefill inputs: `fixed_t512.bin`、`hidden_short.f32`、`hidden_next.f32`、`fixed_weights.bin`。

- [ ] **Step 1: 写构建合同失败测试**

在 `test_build_contract.py` 增加：

```python
def test_fixed_t512_is_explicit_and_fixed_only(self):
    text = BUILD.read_text()
    self.assertIn("-DDECODER_BLOCK_FIXED_T512", text)
    self.assertIn("fixed_prefill_hmx.c", text)
    self.assertIn("libhexkl_micro.a", text)
    self.assertRegex(text, r"route == qnn_aligned_fixed_a16_v1.*FIXED_T512")
```

另加 shell 调用测试，dynamic + fixed T512 和普通 fixed + dynamic T512 开关都必须退出 2。

- [ ] **Step 2: 运行合同测试并确认开关缺失失败**

Run: `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest common.test_build_contract -v`

Expected: FAIL，构建脚本不含 fixed T512 开关。

- [ ] **Step 3: 实现构建白名单和 HexKL 身份绑定**

`scripts/build.sh` 增加独立变量 `fixed_t512=1`，仅允许 fixed route。启用时加入：

```bash
sources+=("$dsp/fixed_prefill.c" "$dsp/fixed_prefill_kernels.c" \
         "$dsp/fixed_prefill_softmax.c" "$dsp/fixed_prefill_hmx.c")
headers+=("$dsp/fixed_prefill.h" "$dsp/fixed_prefill_kernels.h" \
         "$dsp/fixed_prefill_softmax.h" "$dsp/fixed_prefill_hmx.h")
libs+=("$(win "$hexkl_lib")")
```

只对 `fixed_prefill_hmx.c` 加 `-mhmx` 和 HexKL include。沿用已登记 HexKL header/library SHA-256 检查，并把文件写入 build identity。

同时把 Task 2 的 service shape 扩展为：普通 fixed 只接受 1；定义
`DECODER_BLOCK_FIXED_T512` 时接受 1 或 512。512 的 hidden/y 字节数必须分别为
`512 * HIDDEN * sizeof(float)` 和 `512 * HIDDEN * sizeof(uint16_t)`。

- [ ] **Step 4: 写 Host 批量提交 guard 测试**

在 Host 侧新增独立 helper：

```c
int decoder_block_fixed_batch_call(remote_handle64 handle, unsigned expected, unsigned rows,
                                   const float *input, uint16_t *stage, uint16_t *output,
                                   struct decoder_block_response *reply, int *transport);
```

测试 fake stub 分别返回 transport 错、magic/version 错、business 错、错误 backend/workers/length，断言 `output` 保持哨兵；只有完整 envelope 合法时复制 `rows * HIDDEN` 个 U16。

- [ ] **Step 5: 实现通用 fixed Host guard**

把单行 helper 改为调用 batch helper；用溢出安全计算 `rows * HIDDEN * 2`。成功条件要求 `reply.length == expected + rows`，并仅在所有条件成立后 `memcpy(output, stage, bytes)`。

- [ ] **Step 6: 增加 `prefill` Host 场景**

`fixed.c` 接受 `short|long|prefill`。prefill 流程固定为：

```c
truncate(handle, 0);
decoder_block_fixed_batch_call(handle, 0, 512, hidden_short, stage512, output512, &reply, &transport);
decoder_block_fixed_batch_call(handle, 512, 1, hidden_next, stage_next, output_next, &reply, &transport);
read_kv(handle, 513, key, value);
```

每个 repetition 重新 truncate 到 0；输出文件为 `repN.prefill.hidden_out.u16`、`repN.prefill.k.u16`、`repN.prefill.v.u16` 和 `repN.next.*.u16`。steps.tsv 中 T512 行的 `T` 为 512。

- [ ] **Step 7: 写 fake-adb prefill 测试**

断言 runner 推送 `fixed_t512.bin`、两个 hidden 文件，执行 `decoder_block_host prefill`，拉取 T512 和 next 输出，并拒绝缺失 identity 或 SHA 不匹配的输入。

- [ ] **Step 8: 实现 runner prefill 分支**

为 `run_device.py` 增加可选 `--scenes`：dynamic 默认 `short long prefill`，普通 fixed 默认
`short long`，显式 `--scenes prefill` 时 fixed 选择组合 profile且不推送 long prefix；timeout
仍使用 fixed 的 3600 秒。采集目录和命令必须包含 scene，避免覆盖 short/long。

- [ ] **Step 9: 运行构建、service 和 fake-adb 回归**

Run: `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest common.test_build_contract fixed.fake_adb.test_run_fixed -v && bash tests/fixed/integration/test_fixed_service.sh`

Expected: PASS。

- [ ] **Step 10: 提交 Task 7**

```bash
git add scripts/build.sh tests/common/test_build_contract.py src/fixed/host/fixed_call.h \
  src/fixed/host/fixed.c tools/common/run_device.py tests/fixed/fake_adb/test_run_fixed.py \
  tests/fixed/integration/test_fixed_service.sh
git commit -m "feat: expose fixed T512 through FastRPC"
```

### Task 8: CPU 中间 Dump 与 Simulator 端到端逐码门

**Files:**
- Modify: `tools/fixed/run_qnn_prefill_candidate.py`
- Create: `tools/fixed/compare_fixed_t512.py`
- Create: `tests/fixed/unit/test_compare_fixed_t512.py`
- Create: `tests/fixed/integration/test_fixed_t512_sim.sh`
- Modify: `tests/run_all.sh`

**Interfaces:**
- CPU reference adds `--dump-dir`，输出设计规定的逐节点 U16 文件。
- Comparator: `compare_fixed_t512.py REFERENCE DEVICE_OUTPUT`，退出 0 仅当 T512 和 next hidden/K/V 全部逐码相同。
- Simulator test builds `DECODER_BLOCK_FIXED_T512` and runs one T512 plus one decode。

- [ ] **Step 1: 写 comparator 首错报告测试**

```python
def test_reports_first_code_mismatch(self):
    self.write("reference/prefill.qk.u16", [1, 2, 3])
    self.write("actual/prefill.qk.u16", [1, 9, 3])
    result = compare.compare(self.reference, self.actual)
    self.assertEqual(result.first.tensor, "prefill.qk")
    self.assertEqual((result.first.index, result.first.expected, result.first.actual), (1, 2, 9))
```

还要测试缺失文件、元素数不同和完全一致。

- [ ] **Step 2: 运行测试并确认 comparator 缺失失败**

Run: `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.unit.test_compare_fixed_t512 -v`

Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现 CPU reference 中间 dump**

为 `Graph.put` 增加可选 dump sink，只对以下名字输出 little-endian U16：

```python
DUMP_TENSORS = ("rms1", "q", "k", "v", "q_rope", "k_out", "qk",
                "attention_probs", "av", "o", "residual1", "rms2",
                "gate", "up", "silu_product", "down", "hidden_out")
```

identity.json 为每个 dump 记录 SHA-256、shape、encoding scale/offset。既有无 `--dump-dir` 行为和输出摘要不得变化。

- [ ] **Step 4: 实现逐文件 comparator**

`compare_fixed_t512.py` 读取 reference identity，验证 actual 文件长度，再以 `<u2` 比较。输出 TSV：

```text
tensor\tmismatched\tcount\tmax_code_diff\tfirst_index\texpected\tactual
```

最终 hidden/K/V 和 next 三张量是强制项；中间 dump 在诊断构建中是强制项。

- [ ] **Step 5: 为 DSP 增加诊断 dump 构建**

使用 `-DDECODER_BLOCK_FIXED_T512_DUMP=<tensor-id>` 每次只导出一个节点，避免扩大 RPC response。Host 将所选节点写为 `repN.prefill.<tensor>.u16`。普通构建不包含 dump 分支。

- [ ] **Step 6: 实现 simulator 端到端脚本**

脚本顺序：生成 `fixed_t512.bin`，生成 CPU reference+dumps，构建 fixed T512，逐个 dump id 运行 simulator，调用 comparator。所有输出写在新建的 `build/fixed-t512-sim-*` 下。

- [ ] **Step 7: 运行完整 simulator 门**

Run: `bash tests/fixed/integration/test_fixed_t512_sim.sh build/fixed-t512-sim`

Expected: 17 个中间节点、T512 hidden/K/V 和 next hidden/K/V 全部 `mismatched=0`；长度文件依次为 512、513。

- [ ] **Step 8: 运行 reference 和 comparator 单元回归**

Run: `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.unit.test_run_qnn_reference fixed.unit.test_prefill_candidate fixed.unit.test_compare_fixed_t512 -v`

Expected: PASS，既有 reference identity 和无 dump 输出不变。

- [ ] **Step 9: 加入总回归并提交 Task 8**

```bash
git add tools/fixed/run_qnn_prefill_candidate.py tools/fixed/compare_fixed_t512.py \
  tests/fixed/unit/test_compare_fixed_t512.py tests/fixed/integration/test_fixed_t512_sim.sh tests/run_all.sh
git commit -m "test: gate fixed T512 against CPU reference"
```

### Task 9: 全回归、真机 G2/G3/整块采集与中文报告

**Files:**
- Modify: `tools/common/summarize.py`
- Create: `tests/fixed/unit/test_summarize_fixed_t512.py`
- Create: `tests/fixed/probes/t512_full/replay.py`
- Create: `docs/fixed/evidence/t512-g2.md`
- Create: `docs/fixed/evidence/t512-g3.md`
- Create: `docs/fixed/evidence/t512-native-full.md`
- Modify: `docs/fixed/specs/2026-12-14-fixed-t512-performance-candidate.md`
- Modify: `docs/performance-baseline.md`
- Modify: `artifacts/manifest.sha256` only after archive replay passes.

**Interfaces:**
- Summary reads fixed prefill `steps.tsv` and optional profile.tsv，reports G1/G2/G3/full/next p50 and exact-code verdict。
- Replay validates device identity、source/build/input/profile hashes、five measured samples and all exported codes。

- [ ] **Step 1: 写 fixed T512 summary 判定测试**

fixture 含 1 次 warmup、5 次 measured，测试：

```python
summary = summarize_fixed_t512(bundle)
self.assertEqual(summary["samples"], 5)
self.assertEqual(summary["full_p50_ms"], 44.5)
self.assertTrue(summary["exact_codes"])
self.assertTrue(summary["g2_budget_pass"])
self.assertFalse(summary["g3_budget_pass"])
```

还要验证缺样本、重复 run、身份不一致、任一 code mismatch 都判失败。

- [ ] **Step 2: 运行 summary 测试并确认函数缺失失败**

Run: `PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.unit.test_summarize_fixed_t512 -v`

Expected: FAIL，`summarize_fixed_t512` 不存在。

- [ ] **Step 3: 实现 summary 和 replay**

summary 使用 `statistics.median` 计算 5 次样本 p50，wall 来自每次完整 FastRPC start/end；profile 分段只作归因。replay 调用 Task 8 comparator，并验证每个输入摘要来自 manifest 或组合 profile identity。

- [ ] **Step 4: 运行完整本地回归**

Run: `bash tests/run_all.sh`

Expected: 所有现有测试和新增 fixed T512 测试 PASS；无 warning、无生成文件落在 `build/` 外。

- [ ] **Step 5: 构建正式 G2/G3/profile/full 执行件**

Run:

```bash
bash scripts/build.sh build/fixed-t512-full -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512
bash scripts/build.sh build/fixed-t512-profile --profile -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512
```

Expected: build identity 绑定所有 fixed T512 源、HexKL 摘要和开关；stack audit PASS。

- [ ] **Step 6: 真机运行 G2、G3 和完整链路**

Run:

```bash
bash tests/fixed/probes/t512_g2/run_device.sh build/fixed-t512-g2-device 1
bash tests/fixed/probes/t512_g3/run_device.sh build/fixed-t512-g3-device 1
python3 tools/common/run_device.py --transport 1 --build build/fixed-t512-full \
  --inputs build/device-inputs --fixed-inputs build/fixed-t512-inputs \
  --output build/fixed-t512-device --mode formal --scenes prefill
```

Expected: 每项 1 次预热加 5 次 measured；T512 长度 512、next 长度 513；设备输出对 CPU reference 逐码一致。

- [ ] **Step 7: 复算归档并生成报告数字**

Run:

```bash
python3 tests/fixed/probes/t512_full/replay.py build/fixed-t512-device
python3 tools/common/summarize.py build/fixed-t512-device
```

Expected: replay PASS；输出 G1、G2、G3、完整 T512、next 的样本和 p50，以及 12/6/45 ms 三个预算 verdict。

- [ ] **Step 8: 写中文证据报告并逐项复算**

三份报告必须列出设备身份、投档、输入/profile/build SHA、原始五次样本、p50、逐码数量和预算 verdict。`t512-native-full.md` 明确声明结果只覆盖单 Decoder Block，不外推整模型 token throughput。

- [ ] **Step 9: 仅在 replay 通过后登记归档**

把归档 SHA-256 加入 `artifacts/manifest.sha256`，同步所有引用合同和报告。再次运行：

Run: `bash tests/run_all.sh && python3 tests/fixed/probes/t512_full/replay.py <archived-bundle>`

Expected: PASS。

- [ ] **Step 10: 提交 Task 9**

```bash
git add tools/common/summarize.py tests/fixed/unit/test_summarize_fixed_t512.py \
  tests/fixed/probes/t512_full/replay.py docs/fixed/evidence/t512-g2.md \
  docs/fixed/evidence/t512-g3.md docs/fixed/evidence/t512-native-full.md \
  docs/fixed/specs/2026-12-14-fixed-t512-performance-candidate.md \
  docs/performance-baseline.md artifacts/manifest.sha256
git commit -m "evidence: qualify fixed native T512 pipeline"
```

## 最终验证

- [ ] `git diff --check` 无格式错误。
- [ ] `bash tests/run_all.sh` 全部通过。
- [ ] `bash tests/fixed/integration/test_fixed_t512_sim.sh build/fixed-t512-final-sim` 逐码通过。
- [ ] 普通 fixed 构建和 `DECODER_BLOCK_FIXED_T512` 构建均通过 stack audit。
- [ ] 普通 fixed 构建不含 `fixed_prefill_*` 或 HexKL/HMX 符号；short/long 输出与计划执行前基线逐字节不变。
- [ ] 真机归档 replay 通过，五次样本完整。
- [ ] 文档中的 G1/G2/G3/full/next 数字均能从归档原始 TSV 复算。
- [ ] `git status --short` 中没有本计划产生但未说明的生成文件。

