# SM8550 NPU 开工前 30 秒红灯速查卡（Anti-Patterns）

> 每次启动新优化或做 Code Review 前速扫本页；每条红灯均源自 R2–R17 真实踩坑或 `REJECT` 实证。

| # | 红灯反模式 | 真实后果 / 证伪依据 | 正确做法 |
| :---: | :--- | :--- | :--- |
| **1** | 热循环内 HVX 存栈 `buf[128]` 再多次 32B `memcpy` | 触发非 128B 写与 HVX-to-Scalar 停顿（QK 单处曾占 `3.92 ms`） | 4-row 批处理 + `Q6_W_vshuff_VVR` 直接 128B 向量写 |
| **2** | 4-worker 按 `i += 4` 单行交错写同一 128B Cache Line | 4-way False Sharing（Softmax 曾多耗 `1.38 ms`） | 按 4-row 组分配，每 worker 独占整条 128B Cache Line |
| **3** | 优化被 HMX Producer 掩盖的 Consumer 算子 | `PROJ_NATIVE_QF32`（`+0.92 ms`）、`QK_NATIVE_CLAMP`（`+0.29 ms`）均负收益 `REJECT` | 先用 Profile 区分关键路径与被掩盖路径 |
| **4** | 把小表盲目搬进 VTCM，或按字节算术规划 VTCM | `SOFTMAX_VTCM_LUT`（`+0.45 ms`）、`PROJ_QKVO_VTCM` 踩穿 `4 MiB` 页悬崖剩 `0 B` | L1D 可装下的小表留 L1D；VTCM 以 `HAP_compute_res_query_VTCM` 实测为准 |
| **5** | 暴露搬运 `< 2 ms` 时硬上异步双缓冲 DMA | `DMA_ASYNC` 调度与尾等待抵消收益（`REJECT`） | 沿 `COPY4 → DMA_SYNC → 异步` 阶梯实测，不盲目上异步 |
| **6** | HVX `trunc` 转 `floor` 用 `est < 0` 减 1 | 精确负整数（如 `-1.0f`）多减 1 错成 `-2`（`R16-P1-01`） | 用 `(float)trunc(cl) > cl` 判定，v73 模拟器覆盖负整数与 `-0.0f` |
| **7** | 大范围量化写成 `(x - low) * inv_span` | BOS outlier 下普通 token 在 `fp32` 尾数相消（`116 ULP`） | 改写为 `x * (1/scale) + (-offset + 0.5f)` |
| **8** | 窄位 `int32` 累加/修正不做上界检查 | 非归一化极值触发有符号 `int32` 溢出（Host UBSan 复现，`R16-P1-06`） | 在 `int64` 中证明并预检上界，越界无缝回退宽位路径 |
| **9** | 静默切换默认精度契约 / 让 `DUMP` 改变热路径 / T512 编码泄漏进 T1 | 调试采样与实际候选脱节、T1 产生独立码差（`R16-P1-02/03`） | 显式分轨 `STRICT` vs `NATIVE`、`numeric_contract` 入构建身份、T1 独立编码、`DUMP` 正交 |
| **10** | 在可失败校验/`dispatch` 前修改输出或 KV 缓冲 | 失败时破坏失败原子性（`R16-P1-04` / `test_input_encode_parts`） | 先完成全部只读校验与准入，再进入不可失败发布阶段 |
| **11** | 清理/解锁失败仍销毁资源 Owner，或未 join 就释放栈 | 悬挂 DMA / Use-after-free（`R11–R13` P1） | 四层 `BUILDING/READY/CLEANUP_PENDING`，确认静默/join 后才释放 |
| **12** | 跨快照对比、相加分位数、只看源码不看反汇编 | 误判收益或漏掉循环内 HVX spill（如 `RMS` 交错留 3 次 spill `REJECT`） | 冻结单一快照 `0 mismatch` + `2×ABBA` + `audit_hotloop_asm.py` |
