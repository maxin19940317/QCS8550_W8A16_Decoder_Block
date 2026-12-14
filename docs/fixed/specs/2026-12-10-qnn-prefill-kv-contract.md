# Q3：T512 prefill 与后续 decode 共用 KV 契约（已裁定）

日期：2026-12-10。对象：`qnn_aligned_fixed_a16_v1` 的 Q3（T512 prefill 加一步后续 decode）。
采集与图修改在兄弟工程 `QCS8550_Decoder_Quant` 完成，本仓库只登记契约、参考与判定。

## 1. 裁定

| 项 | 裁定 |
| --- | --- |
| 缓存容量 | 4096 槽 |
| 共用 K/V 编码 | 沿用 C4096，即 `long_stateful` 的 `k_out`/`v_out` 与 `converted_kv.c4096` |
| 后续 decode | 复用已登记的 `long_stateful` 图 context（容量 4096），不重新导出 |
| T512 图 | 新增一张；导出时把 `k_out`、`v_out`、`k_kv8`、`v_kv8` 固定为 C4096 值 |
| fixed DSP 侧 T512 实现 | 不纳入 Q3 |
| `allowed_gap` | 仍留到 Q5 |

## 2. 依据

### 2.1 两档 K/V 编码不同

`contracts/fixed/qnn_aligned_numeric.json`；同一档内 L0 与 stateful 的 `k_out`/`v_out` 相同。

| 项 | C512 | C4096 |
| --- | --- | --- |
| `k_out` U16 | offset −29707，scale 4.195351793896407e-4 | offset −30388，scale 4.804637865163386e-4 |
| `v_out` U16 | offset −31332，scale 1.3593563926406205e-4 | offset −34393，scale 1.7038088117260486e-4 |
| `k_kv8` U8 | offset −116，scale 0.10740100592374802 | offset −119，scale 0.12299872934818268 |
| `v_kv8` U8 | offset −122，scale 0.034799523651599884 | offset −134，scale 0.043617505580186844 |

两档的 `k_kv8`/`v_kv8` scale 都等于各自 `k_out`/`v_out` scale 的 256 倍。`cos`、`sin` 在四档
编码相同（offset −32768，scale 3.051804378628731e-05）。

### 2.2 共用一套编码的强制校验

`src/fixed/dsp/fixed_block.c`：

- 历史按 stateful 图的 `k_out`/`v_out` 码值存储；L0 与 stateful 的 `k_out`/`v_out` 必须相等（:206）。
- `k_out`==`past_k`==`k_cat`、`v_out`==`past_v`==`v_cat`、`scaled_qk`==`scaled_qk_nfc`、
  `masked_qk`==`masked_qk_ncf`（:209）。因此 T512 图的 K/V 输出必须与后续 decode 的缓存输入同编码。
- `k_kv8`/`v_kv8` 的 scale 必须是 `k_expand`/`v_expand` 的 256 倍，误差小于 1e-4（:222）。
- 容量只接受 512 或 4096（:191）；`run` 要求 `expected == length`、`expected < capacity`、
  位置落在 RoPE 窗口内（:426）。旧 C=512 图提交 512 行后 `expected >= capacity`，无法承接下一步。

选 4096 的直接后果：设备侧容量白名单无需放宽；将来实现 DSP 侧 prefill 时只需新增一份 RoPE
窗口为 0–512 的 profile 镜像（`tools/fixed/prepare_fixed_inputs.py` 的 `PROFILES` 增加一档）。

### 2.3 输入与位置范围

- prefill 的 512 行取 `hidden_short.f32`（1,835,008 字节 = 512 × 896 × 4），位置 0–511；
- 后续一步取 `hidden_next.f32`（3,584 字节 = 1 × 896 × 4），位置 512。

与动态路线的约定一致：`tools/dynamic/run_reference.py` 把两者拼成 513 行后以 batch=512 执行。

## 3. Q3 仍需冻结或新增

1. T512 图的激活编码表与节点表（`graphs.prefill`，含因果掩码）；`k_out`、`v_out`、`k_kv8`、
   `v_kv8` 必须等于 C4096。当前 `scenarios.prefill` 为 `ENCODING_UNRESOLVED`，
   `missing_evidence` 列有 `t512.encodings`、`t512.tensors`。
2. 位置 512 的 `cos`、`sin` 码值作为新证据登记。已登记归档只覆盖 short 0–511 与 long 3968–4095；
   prefill 用的 0–511 码值应与已归档 short 码值逐项核对（编码相同）。
3. 宿主参考支持多行与因果掩码（`tools/fixed/run_qnn_reference.py`、
   `tools/fixed/qnn_fixed_ref.cpp`），并给出独立参考身份。当前 `--scene prefill` 不写任何文件。
4. `converted_kv` 复用 `c4096`；`scenarios.prefill` 由 `ENCODING_UNRESOLVED` 改为已解析。
5. prefill 数值门单独裁定。注意 `contracts/fixed/qnn_aligned_acceptance.json` 的 SHA-256
   （466953d8e62b7627dbc4b8940d5afc2cfbf86d7a420835027ffc0261936294bb）已被
   `contracts/fixed/qnn_collection.json` 的 `short_candidate.reference_candidate.numeric_gate_sha256`
   与 `long_collection.reference_candidate.numeric_gate_sha256` 登记，并由
   `tools/fixed/check_qnn_short_candidate.py`、`tools/fixed/check_qnn_short_numeric.py` 校验；
   改动该文件必须同步更新这两处登记值。
6. 采集：一次提交 512 行 K/V，有效长度从 0 原子推进到 512，紧接一步 decode 推进到 513；
   1 次预热加 5 次采样；计时覆盖输入准备、图执行、输出同步、批量 KV 写槽和长度提交。

## 4. 不纳入 Q3

- fixed 路线 DSP 侧的多行 `run`、批量提交与原子长度推进（`fixed_block_run` 目前单行）。
- `allowed_gap` 与性能档晋级（Q5）。

## 5. 风险与适用范围

- C4096 编码在 3968–4095 上标定，用于位置 0–512 属外推；位置 512 的 decode 远离该图的标定窗口。
  prefill 的门限须单独裁定，不得沿用 short、long 的「已验证」结论。
- prefill 的 K/V 与已归档 short 的 K/V 编码不同，交叉核对只能在实数域
  （`real = scale × (code + offset)`）。`tools/common/summarize.py` 的 `judge_fixed_numeric`
  按行使用同一编码，不能直接跨编码比较。
- 门限的标定与验证共用同一组输入，没有留出集；结论限于已登记的 short、long 序列与本场景的
  位置 0–512。

## 6. 协议登记与哈希

- `contracts/fixed/qnn_collection.json` 的 `scenes.prefill` 已加 `capacity: 4096` 与
  `kv_encoding_profile: "c4096"`，`status` 仍为 `Q3_PENDING`；顶层 `status` 仍为 `FROZEN`，
  签核范围未变。
- 该文件 SHA-256 由 `95126e6aa565bfc8f16137b8b2eb16c97dabd39e56ed50929767c9452c01f418`
  变为 `f0996405220243ac0ba43bc8641a1dba93bcc1c7d444f4a9b4ca247491066fac`。
- 两条已登记的 balanced 基线归档自带 `protocol.json` 快照，且各自的 `capture/identity.txt`
  记录 `q0_protocol_sha256` 为旧值；`tools/fixed/check_qnn_short_numeric.py --formal`
  校验的是归档内的快照，因此复验不受本次登记影响。已复算：short p50 2181.915213 ms、
  long p50 2679.736771 ms，数值门 PASS、`pass_repeat` 为 true，与 `contracts/fixed/qnn_target.json`
  的登记值一致。
- prefill 正式采集将绑定新摘要；届时归档内的 `protocol.json` 应包含本节的 `capacity` 与
  `kv_encoding_profile`。
