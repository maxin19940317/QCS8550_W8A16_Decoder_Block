# 精确 HVX VTCM Gather LUT（`SWIGLU_VTCM_LUT` & `QK_VTCM_LUT`）

- **归属域**：HVX / VTCM
- **状态**：
  - `SWIGLU_VTCM_LUT`：**`RETAIN`**（R12 冻结工程基线：MAX `68.974505 -> 62.107474 ms` [`-6.867 ms`]，TURBO `69.775677 ms`）
  - `QK_VTCM_LUT`：**`RETAIN`（R14 opt-in 实验候选）**（MAX `62.248620 -> 61.481432 ms` [`-0.767 ms / -1.23%`, `295/400`]，TURBO `70.222683 -> 69.039088 ms` [`-1.184 ms / -1.69%`, `345/400`]，`QK_WORK 7.1792 -> 6.3351 ms` [`-0.844 ms`]，持续负载 MAX P50 `61.732 ms` / P99 `63.557 ms`）
- **编译宏**：
  - `-DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT`（`128 KiB` `uint16_t[65536]` 表 + `4 × 128 B` 每 worker VTCM scratch）
  - `-DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT`（`64 KiB` `uint16_t[32768]` `qk_codes` 表 + `4 × 128 B` 每 worker VTCM scratch）
- **来源**：`docs/fixed/review/（仓库归档）`、`docs/fixed/review/（仓库归档）`、`docs/fixed/review/（仓库归档）`

## 适用场景

针对超出 32 KiB L1D 容量且存在高并发随机查表压力的 16-bit 量化查找表（SwiGLU、QK），利用 Hexagon v73 VTCM 向量 `vgather` 替代标量 DDR/Cache 查表。

## 核心实现与不变式

- **ISA 模式（Hexagon v73 128B HVX）**：
  1. 解包 64 个 `uint16_t`（或加载两个 32-lane `int32_t` 索引向量），左移 `1` 位换算为 `uint16_t` 字节偏移，将 `(hi_off, lo_off)` 组合为 `HVX_VectorPair`。
  2. 执行 `Q6_vgather_ARMWw(vdst, (int)(uintptr_t)vtcm_table, table_bytes - 1, p_off)`，写入该 worker 独占的 128B VTCM scratch 槽位（`vtcm_scratch + worker_idx * 64`）。
  3. 通过 `vl = Q6_Vh_vdeal_Vh(*vdst)` 解交织半字，在下游定点算术前恢复精确 lane 顺序。
  4. 保留 `vtcm_scratch == NULL` 标量回退路径，并保留精确回退物化逻辑（`if (vtcm_scratch) *(HVX_Vector *)lanes = vl;`）。
- **显式 `worker_idx` 槽位所有权**：必须显式传入 `worker_idx`（`0..3`），禁止由行偏移反推槽位索引（防止不均匀行切分引发槽位碰撞）；拒绝 `worker_idx >= 4`。

## 数值与内存契约

- **经验容量与 VTCM 页边界规则**（不得盲目套用于小表，也不得一刀切禁止所有 `< L1D` 查找表）：
  - `SWIGLU_VTCM_LUT`（`128 KiB = 4×` 32 KiB L1D）与 `QK_VTCM_LUT`（`64 KiB = 2×` L1D，由 3 个并发 HVX worker 伪随机查表）均超出 L1D 容量，且完全落入 QCS8550 既有 `4.000 MiB` QuRT VTCM 页内（`2,876,416 B <= 4,194,304 B`，保持 `vtcm_avail_bytes = 4,194,304 B` 空闲）。
  - 相反，`SOFTMAX_VTCM_LUT`（活跃工作集 `8.77 KiB`）导致性能回退（`+0.452 ms`，见 `failure-cases/softmax-vtcm-lut.md`）。引入新表前必须实测活跃工作集、访问局部性与 `HAP_compute_res_query_VTCM` 页分配边界。

## 实测收益与限制

- `SWIGLU_VTCM_LUT` 为 R12 冻结基线核心收益来源（`-6.867 ms`）；`QK_VTCM_LUT` 在 MAX 与 TURBO 均稳定提速（`-0.767 ms` / `-1.184 ms`），当前保留为 R14 opt-in 实验候选。
- 依赖 VTCM 4 MiB 页余量与专用 worker scratch 槽位，不可在未核验 `HAP_compute_res_query_VTCM` 的情况下无限制叠加新表。

## 验证要求

- **真实 Hexagon v73 仿真器（`hexagon-sim --mv73`）**（配 256 KiB 映射 VTCM 页）：
  1. 在未篡改的奇仿射双射（odd-affine bijections）上通过全索引 `hit_bitmap` 覆盖（SwiGLU `65,536/65,536`，QK `32,768/32,768`；严禁用边界值覆盖双射元素）。
  2. 基于单射无饱和表执行乘法前原始码值直接比对 + 独立边界/lane 轮转测试向量 + 128B `0xA5` VTCM 保护带。
  3. 捕获全部 8 项变异：4 项原始变异（`NO_VDEAL`、`BAD_SHIFT`、`HALF_REGION`、`SWAP_COMBINE`）+ 4 项生产内核变异（`PROD_NO_VDEAL`、`PROD_BAD_SHIFT`、`PROD_HALF_REGION`、`PROD_SKIP_FB_MAT`）。
- **QCS8550 真机**：MAX 与 TURBO `2×ABBA` 相对 CPU Oracle 严格 `288/288` EXACT，并配合 `HAP_compute_res_query_VTCM` 审计。
