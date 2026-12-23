# SM8550 NPU 工程教训与思维升级复盘（`1645.9 ms → 34.9 ms`）

> **定位**：这里不记“第几轮做了什么”的流水账（原始历史评审原件均归档于仓库 `docs/fixed/review/`）。这里只保留经过真机血泪换来的**第一性原理、反直觉教训与思维跃迁**——供后续每次开启新架构/新算子优化前**温故而知新**。

---

## 一、算力与数据流律：硬件从来不按直觉给面子

1. **吞吐瓶颈往往不在“算”，而在“搬与排布”**
   - 在 `QK_WORK`（`6.11 ms`）里，HMX 矩阵乘本身只花 `0.077 ms`（1.3%），Readback 只花 `0.507 ms`（8.3%）；真正吃掉 **`3.922 ms`（64.1%）** 的，是 25 行循环里把 128B HVX 向量先存栈 `lo_buf/hi_buf` 再做 4 次 32B `memcpy` 写 VTCM。
   - **启发**：在 Hexagon v73 上，**任何热循环内的“HVX store 到栈 → 标量 `memcpy` 读回 → 非 128B 写”都是核弹级性能杀手**。按 4 行批处理拼成整条 128B HVX 向量写入（`Q6_W_vshuff_VVR`），零算法改动即可一刀砍掉 `3.43 ms`。

2. **被强 Producer 掩盖的 Consumer，优化再狠也是零/负收益**
   - Projection 与 QK 采用 `CHUNK256` / `ready_heads` 生产者-消费者流水后，HMX Producer 已完全掩盖了大部分消费者开销。在此前提下强行做 `PROJ_NATIVE_QF32`（`+0.915 ms`）与 `QK_NATIVE_CLAMP`（`+0.292 ms`），结果全为**负收益 `REJECT`**；而同样思路用在无掩盖的 standalone HVX 算子（RMSNorm/SwiGLU/RoPE/Softmax/Add/AV/Input）上，一口气砍掉 **`-19.32 ms`**。
   - **启发**：**先用 Profile 分清“关键路径”与“被掩盖路径”**，永远不要在非关键路径上牺牲数值精度或增加复杂度。

3. **并行调度粒度必须与硬件 Cache Line（128B）对齐**
   - Softmax 原本按 `for (i = index; i < jobs; i += 4)` 单行交错分配给 4 个 worker，每行写 32B，4 个核恰好同时抢同一条 128B Cache Line（4-way False Sharing）。改为 4-row 组独占整条 128B Cache Line + 128B HVX 写入后，立刻再砍 **`-1.377 ms`**。
   - **启发**：多核并行不只看“负载均衡”，更要看**写集合是否在 128B 粒度上互斥**。

4. **硬件内存不是连续线性数组，而是页边界与层级博弈**
   - **VTCM 4 MiB 页悬崖**：`PROJ_QKVO_VTCM` 虽然跑快了 `0.60 ms`，却因为踩穿 `4 MiB` 页边界把 `vtcm_avail_bytes` 从 `4 MiB` 直接打成 `0 B`（`REJECT`）。规划 VTCM 必须以 `HAP_compute_res_query_VTCM` 实测余量为准，绝不靠 payload 字节相加拍脑袋。
   - **L1D vs VTCM**：`SWIGLU_VTCM_LUT`（128 KiB 大表，远超 L1D）进 VTCM 狂省 `6.87 ms`；而 `SOFTMAX_VTCM_LUT`（8.77 KiB 活跃小表，本可驻留 L1D）搬进 VTCM 反而倒退 `+0.452 ms`（`REJECT`）。
   - **同步 vs 异步 DMA**：权重搬运从 `COPY4` 升级同步 `DMA_SYNC` 省 `9.41 ms`，但暴露搬运仅剩 `1.68 ms` 后强上异步双缓冲（`DMA_ASYNC`）反而因同步与调度开销整体倒退（`REJECT`）。

5. **反汇编才是寄存器驻留的唯一真相**
   - 源码里看着“已经向量化”的循环，编译后可能藏着 7 次 HVX 栈重装（`load_activation_rows` 优化前栈帧 `1408 B`，消除 spill 后降到 `32 B`，净省 `0.48 ms`），或者像 `RMSNorm` 那样因双路交错拉高寄存器压力、反而残留 3 次 spill（实测 `-0.026 ms` 归为 `REJECT`）。
   - **启发**：**不看 `audit_hotloop_asm.py` 反汇编就谈微架构优化，等于闭眼开车**。

---

## 二、数值契约与精度演进律：精度不是玄学，是边界证明

1. **严格等价（Strict `fp64`）与硬件原生近似（Native `qf32`）必须显式分轨**
   - 当优化从“保持逐码 bit-exact”迈入“硬件原生 `qf32` 近似”阶段，**绝不能静默切换默认路径或让调试开关（`DUMP`）与真实运行栈分叉**。
   - 必须在构建身份（`numeric_contract`）中显式区分 `strict_fp64_reference` 与 `native_qf32_approx`，并让 T1 单步 Decode 独立于 T512 原生输入编码（否则 T512 近似会悄悄污染 T1 的 K/V 与连续 Decode）。

2. **浮点近似的三大隐形杀手（全部已在真实算子上踩坑复现）**
   - **杀手 1 · `trunc` 转 `floor` 的精确负整数多减 1**：`Q6_Vw_equals_Vsf(cl)` 向零截断，用 `est < 0` 减 1 会把 `-1.0f` 算成 `-2`；正确条件是 `(float)trunc(cl) > cl`。
   - **杀手 2 · 大动态范围（BOS Outlier）下的 `float32` 尾数相消**：当 `out.scale` 被 BOS 大幅值主导时，`(vx - vlow) * inv_span + 0.5f` 会吞掉普通 token 的有效位；改为 `vx * (1/out.scale) + (-out.offset + 0.5f)` 先缩放后加偏置，同时少 1 条 `vsub`。
   - **杀手 3 · 窄位整型修正项溢出**：AV 原生分支的 `(int32_t)p_total * (128 + ve.offset)` 在非归一化极值（`512 × 65535 × 128`）下触发有符号 `int32` 溢出。进入任何窄位快路径前，必须在 `int64_t` 中显式证明并检查安全界（`p_total <= INT32_MAX / 255`），越界行无缝回退宽位精确路径。

---

## 三、并发、资源所有权与失败原子性律

1. **资源生命周期必须事务化（`BUILDING / READY / CLEANUP_PENDING`）**
   - 构造失败回滚（HMX lock 后 setup 失败再 unlock 失败）与析构失败（HMX power-off 失败、DMA 未静默）同样致命：**凡是未确认安全释放的资源，严禁清位或销毁 Owner**，必须转入 `CLEANUP_PENDING` 供 `release()` 重试。
2. **失败原子性 = 在最后一个可失败点之后，才触碰可见状态**
   - 任何可能在多 worker 调度或校验阶段失败的操作（如 `INPUT_CHECK`、`COMMIT` 的 `dispatch` 准入），在全部检查与准入通过前，**一字节也不得写入输出缓冲或 `b->keys/b->values`**，更不得推进 `b->length`。
3. **结构体类型兼容与线程退出语义**
   - 跨函数通过 `void *` 传递上下文时，发送端与接收端必须共享同一份头文件/文件级结构体定义（杜绝同布局不同结构体引发的 strict aliasing UB）；Worker 栈与信号量只能在 `qurt_thread_join` 确认退出后释放。

---

## 四、实证方法论与反自欺律

1. **单一冻结快照是一切单因子归因的前提**：构建前 `verify_frozen_snapshot.py freeze`，构建后 `0 mismatch`；跨快照对比永远无法证明收益来源。
2. **绝不相加独立分位数，绝不相加独立单因子收益**：各阶段 `p50` 之和 ≠ 整次 `p50`；叠加组合必须单独 `2×ABBA` 实测。
3. **诊断构建 ≠ 性能结论，CLI 错用 ≠ 门禁通过，假流水线 ≠ 真机验证**：`--profile` 只用于定位热点；`exit=2` 绝不能包装成 Verdict；`FAKE_PIPELINE` 若绕过输入校验则不能冒充异常拒绝测试。
4. **热稳态必须同源单调时钟**：持续负载与温度采样共享 `CLOCK_MONOTONIC` + `TIMER_ABSTIME` `1.000 Hz`，核验重叠率、有效频率、0 错失截止期与 0 读错误；USB 电池净流绝不冒充整机功耗。

---

## 五、温故而知新 · 站在 `34.9 ms` 回看全程的思维跃迁

| 阶段 | 当时的思维框架 | 升级后的认知 |
| :--- | :--- | :--- |
| **早中期（R2–R14：`1646 → 61.5 ms`）** | 把“逐码 bit-exact `fp64` 等价”当成不可触碰的绝对前提，在 Guard 与 Fallback 枝节上反复微调 | 逐码等价是**验证基线**而非**唯一部署契约**；先建好 Strict `fp64` 标尺，再在误差预算受控下整体切换原生 `qf32` 算子栈，一次性释放 `-19.3 ms` + 35% 栈深缩减 |
| **中后期（R14–R16：`61.5 → 34.9 ms`）** | 习惯先从算子算法入手猜瓶颈（如怀疑 QK Worker 查表或 RMS 归约） | **永远先跑探针拆解 + 反汇编审计**：实测一眼揪出 `QK_WORK` 64% 竟卡在 25 行栈 `memcpy(32)`，Softmax 卡在 4-way False Sharing，`INPUT_CHECK` 竟单线程重复扫两遍 |
| **收口期（R16–R17）** | 以为“主指标 SNR 85 dB + 常见输入通过”就够了 | **边界反例决定工程下限**：精确负整数、BOS 相消、非归一化 AV 极值、T1 编码泄漏、Commit 调度前脏写——只有把这些边界全锁死进单测与 UBSan/v73 模拟器，性能突破才真正站得住脚 |
