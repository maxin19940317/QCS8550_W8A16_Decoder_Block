# Hexagon HVX / HMX 指令阅读指南

本仓库的 DSP 代码是 C，但内核部分直接调用 Hexagon 的向量指令（HVX intrinsic）与 HMX 库（HexKL micro）。
本文只覆盖**本仓库实际出现**的调用，按"命名法 → 指令清单 → 反复出现的套路 → HMX → 常见坑 → 自查方法 → 速查表"组织。

事实来源（都可核对）：

- SDK 头文件 `hvx_hexagon_protos.h`、`hexagon_types.h`、`hexagon_protos.h`：每个 `Q6_*` 宏上方自带
  `Assembly Syntax` / `C Intrinsic Prototype` / `Instruction Type` 注释；
- HexKL `hexkl_micro.h` 的函数级注释与对齐常量；
- SDK 内 l2fetch 描述符说明（`examples/multithreading/src/multithreading_imp.c`）与 `HEXAGON_V64_CREATE_H` 定义；
- 本仓库源码、源码注释与已归档报告。

构建参数（`scripts/build.sh`）：`-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off`，
另加 `-fno-vectorize -fno-slp-vectorize`（禁止编译器自动向量化，内核全部手写 HVX）；
`src/dynamic/dsp/linear_hmx.c` 单独加 `-mhmx`。

## 0. 五个前提

1. 一个 HVX 向量寄存器 = 128 字节 = 1024 bit。同一个寄存器可以按 128×int8、64×int16、32×int32、32×float 解释，
   "lane"（车道）就是其中一个元素。
2. 三种复合类型：
   - `HVX_Vector`：1 个向量寄存器（128 字节）；
   - `HVX_VectorPair`：2 个寄存器（256 字节），用 `Q6_V_lo_W` / `Q6_V_hi_W` 拆开;
   - `HVX_VectorPred`：谓词，128 bit，每个字节对应 1 bit 掩码。

   标量就是普通 `int32_t` / `uint32_t`。
3. `Q6_*` 不是函数而是宏，直接展开成 `__builtin_HEXAGON_V6_*`，也就是**一条 HVX 指令**。
   所以"看不懂的 C 语句"其实是在读指令名。
4. `*(HVX_Vector *)p` 这类写法是"把 p 当作 128 字节对齐的整向量读写"，不做任何拷贝；
   因此所有这类指针都要求 128 字节对齐（`__attribute__((aligned(128)))`、`memalign(128, ...)`）。
5. 部分文件同时写了标量分支（`src/fixed/dsp/fixed_attention.c` 的 `#ifdef __HVX__` / `#else`），
   标量侧就是同一算法的可读版本，是最好的对照。

## 1. 命名法

格式：`Q6_<返回类型><操作>_<参数类型...>`

### 1.1 类型字母

| 字母 | 出现位置 | 含义 |
|---|---|---|
| `V` | 返回 / 参数 | 单向量（128 字节） |
| `W` | 返回 / 参数 | 向量对（256 字节） |
| `Q` | 返回 / 参数 | 谓词（128 bit 掩码） |
| `R` | 参数 | 32 位标量寄存器（`Word32`） |
| `A` | 参数 | 地址（指针），如 `Q6_l2fetch_AP` |

### 1.2 元素宽度前缀（写在操作名之前，如 `Vw_`、`Vub_`）

| 前缀 | 元素 |
|---|---|
| `b` / `ub` | 8 位有符号 / 无符号 |
| `h` / `uh` | 16 位有符号 / 无符号 |
| `w` / `uw` | 32 位有符号 / 无符号 |
| `d` | 64 位 |
| `sf` | IEEE 单精度浮点 |
| `qf32` | 准浮点（quasi-float），位模式与 IEEE 不同 |

### 1.3 常见操作名

| 操作 | 含义 |
|---|---|
| `vadd` / `vsub` / `vmax` / `vmin` | 逐 lane 加 / 减 / 最大 / 最小 |
| `vand` / `vor` / `vxor` | 逐位与 / 或 / 异或 |
| `vasl` / `vasr` / `vlsr` | 左移 / 算术右移（补符号位） / 逻辑右移（补 0） |
| `vror` / `valign` | 循环旋转 / 拼接后按字节偏移取 128 字节 |
| `vshuff` / `vdeal` | 跨寄存器（cross-lane）的多级 2×2 转置 |
| `vpack` / `vunpack` | 窄化（可带饱和）/ 展宽 |
| `vmpy` / `vdmpy` / `vrmpy` | 乘；`vdmpy` = 2 路归约，`vrmpy` = 4 路归约 |
| `vsplat` | 把标量广播到所有 lane |
| `vcmp` | 比较，产出谓词 |
| `vmux` / `condacc` | 按谓词选择 / 按谓词条件累加 |
| `vextract` | 从向量取一个 lane 到标量 |

修饰：`:sat` / `_sat` 表示饱和；`acc` 表示累加进目标（此时第一个参数是累加器）；
末尾的 `R` / `I` 表示移位量等参数来自标量 / 立即数。

### 1.4 拆五个真实例子

- `Q6_Vw_vrmpyacc_VwVubVb(acc, u8v, s8v)` → 返回 `V`（32 位 lane），操作 `vrmpyacc`（4 路字节乘积累加），
  参数依次是 `Vw`（累加器）、`Vub`（无符号字节向量）、`Vb`（有符号字节向量）。汇编写法：`Vx32.w+=vrmpy(Vu32.ub,Vv32.b)`。
- `Q6_Wuw_vmpyacc_WuwVuhRuh(pair, u16v, r)` → 返回向量对 `Wuw`，把 `Vuh`（16 位无符号向量）
  与标量 `Ruh`（标量里的两个半字）相乘并累加。
- `Q6_Vh_vpack_VwVw_sat(hi, lo)` → 把两个 32 位向量饱和窄化成一个 16 位向量。
- `Q6_Q_vcmp_gt_VwVw(a, b)` → 返回谓词 `Q`：a > b 的 lane 置位。
- `Q6_V_vsplat_R(bits)` → 把 32 位标量复制到 32 个 lane（用来造掩码常量，例如 `0x00FF00FF`、`0x7FFFFFFF`）。

## 2. 本仓库出现的指令

### 2.1 常量、广播、拆装

| Intrinsic | 汇编 | 语义 | 位置 |
|---|---|---|---|
| `Q6_V_vzero()` | `Vd32=#0` | 全零向量 | 多处 |
| `Q6_V_vsplat_R(r)` | `Vd32=vsplat(Rt32)` | 32 位标量广播到 32 个 lane | `linear_hvx.c:60`、`quantize_amax.c:9`、`quantize_values.c:34-39`、`attention_hvx.h:79` |
| `Q6_R_vextract_VR(v, i)` | `Rd32=vextract(Vu32,Rs32)` | 取第 i 个 32 位 lane 到标量 | `linear_hvx.c:18`、`fixed_attention.c:16` |
| `Q6_V_lo_W(p)` / `Q6_V_hi_W(p)` | `Vd32=lo(Vss32)` / `hi(Vss32)` | 取向量对的低 / 高寄存器 | 多处 |
| `Q6_W_vcombine_VV(a, b)` | `Vdd32=vcombine(Vu32,Vv32)` | 两个向量拼成向量对 | `fixed_attention.c:58`（只传两个零向量，不依赖高低顺序） |

### 2.2 整数算术、位运算、比较

| Intrinsic | 汇编 | 语义 |
|---|---|---|
| `Q6_Vw_vadd_VwVw` / `Q6_Vw_vsub_VwVw` | `Vd32.w=vadd/vsub(...)` | 32 位 lane 逐个加 / 减 |
| `Q6_Vw_vmax_VwVw` / `Q6_Vw_vmin_VwVw` | `Vd32.w=vmax/vmin(...)` | 32 位有符号最大 / 最小 |
| `Q6_V_vand_VV` / `Q6_V_vor_VV` / `Q6_V_vxor_VV` | `vand` / `vor` / `vxor` | 128 字节逐位运算（不分 lane） |
| `Q6_Q_vcmp_gt_VwVw` / `Q6_Q_vcmp_gt_VuwVuw` | `Qd4=vcmp.gt(...)` | 32 位有符号 / 无符号比较，产出谓词 |

### 2.3 移位

| Intrinsic | 汇编 | 语义 |
|---|---|---|
| `Q6_Vh_vasr_VhR(v, n)` | `Vd32.h=vasr(Vu32.h,Rt32)` | 每个 16 位 lane 算术右移 n（保留符号） |
| `Q6_Vw_vasl_VwR(v, n)` | `Vd32.w=vasl(Vu32.w,Rt32)` | 32 位 lane 左移 n |
| `Q6_Vw_vasr_VwR(v, n)` | `Vd32.w=vasr(Vu32.w,Rt32)` | 32 位 lane 算术右移 n |
| `Q6_Vuw_vlsr_VuwR(v, n)` | `Vd32.uw=vlsr(Vu32.uw,Rt32)` | 32 位 lane 逻辑右移 n（补 0） |
| `Q6_Vw_vasl_VwVw(v, s)` | `Vd32.w=vasl(Vu32.w,Vv32.w)` | 逐 lane 左移，移位量取自另一向量的对应 lane |
| `Q6_Vw_vlsr_VwVw(v, s)` | `Vd32.w=vlsr(Vu32.w,Vv32.w)` | 逐 lane 逻辑右移，移位量逐 lane |

### 2.4 旋转与拼接

| Intrinsic | 汇编 | 语义 |
|---|---|---|
| `Q6_V_vror_VR(v, n)` | `Vd32=vror(Vu32,Rt32)` | 按 n 字节循环右移（n 取低 7 位，即 0..127） |
| `Q6_V_valign_VVR(a, b, n)` | `Vd32=valign(Vu32,Vv32,Rt8)` | 两个向量拼成 256 字节后，从第 n 字节起取 128 字节；`a == b` 时等价于按 n 字节循环旋转 |

### 2.5 窄化（pack）与展宽（unpack）

| Intrinsic | 汇编 | 语义 |
|---|---|---|
| `Q6_Vub_vpack_VhVh_sat(hi, lo)` | `Vd32.ub=vpack(Vu32.h,Vv32.h):sat` | 两个 16 位向量 → 一个 8 位无符号向量，饱和；**第二参数进低 64 字节，第一参数进高 64 字节** |
| `Q6_Vb_vpack_VhVh_sat(hi, lo)` | `Vd32.b=vpack(...)` | 同上，结果是 8 位有符号 |
| `Q6_Vh_vpack_VwVw_sat(hi, lo)` | `Vd32.h=vpack(Vu32.w,Vv32.w):sat` | 两个 32 位向量 → 16 位；低 32 个半字取第二参数（`quantize_values.c:80` 的注释） |
| `Q6_Wuh_vunpack_Vub(v)` | `Vdd32.uh=vunpack(Vu32.ub)` | 一个 8 位向量展宽成 16 位向量对：低寄存器是前 64 字节，高寄存器是后 64 字节 |

### 2.6 乘与归约（整数点积的核心）

| Intrinsic | 汇编 | 语义 |
|---|---|---|
| `Q6_Vw_vrmpyacc_VwVubVb(acc, u8v, s8v)` | `Vx32.w+=vrmpy(Vu32.ub,Vv32.b)` | 每个 32 位 lane 累加该 lane 内 4 个字节乘积（无符号 × 有符号） |
| `Q6_Vw_vrmpyacc_VwVbVb(acc, a, b)` | `Vx32.w+=vrmpy(Vu32.b,Vv32.b)` | 同上，两个操作数都是有符号字节 |
| `Q6_Vw_vdmpy_VhVh_sat(a, b)` | `Vd32.w=vdmpy(Vu32.h,Vv32.h):sat` | 每个 32 位 lane = 相邻两个 16 位乘积之和（2 路归约），饱和 |
| `Q6_Wuw_vmpyacc_WuwVuhRuh(pair, u16v, r)` | `Vxx32.uw+=vmpy(Vu32.uh,Rt32.uh)` | 16 位无符号向量 × 标量里的两个半字（偶数 lane 用 `Rt.uh[0]`、奇数 lane 用 `Rt.uh[1]`），累加进向量对；**偶数 lane 落在低寄存器，奇数 lane 落在高寄存器** |

关于精确性：`vrmpy` 在"向量 × 向量、4 路归约"这个形式下就是 4 个字节乘积之和。
`src/common/linear_hvx.c` 文件头用 INT32 界保证不溢出（|w| ≤ 127、K ≤ 8192 时
|Σ w·lo| ≤ 8192·127·255 = 265,297,920 < 2³¹），设备证据也显示它与标量 INT64 逐元素一致，
所以这里按精确整数乘加使用，不要理解成"带舍入的乘法"。

`Q6_Wuw_vmpyacc_WuwVuhRuh` 里标量的两个半字分别喂偶/奇 lane，因此 `fixed_attention.c` 用
`p[j] * 0x00010001u` 把同一个概率码复制到两个半字，`0x00010001u` 则表示"两边都乘 1"。

### 2.7 跨 lane 转置：`Q6_W_vshuff_VVR(a, b, rt)`

汇编：`Vdd32=vshuff(Vu32,Vv32,Rt8)`。这是本仓库最难读的一条：它在两个寄存器之间做**多级 2×2 转置**，
元素大小由 `rt` 的绝对值给出（1 / 2 / 4 / 8 / 16 / 32 字节）；非 2 的幂（如 23 = 1+2+4+16）表示按元素大小递增的多级复合转置。

本仓库只用到 `rt` = ±4 / 8 / 32 / 64，两种行为：

- **rt > 0**：把两个输入里大小为 rt 的偶数元素交织后放进低寄存器，奇数元素放进高寄存器；
- **rt < 0**：把两个输入的元素交织（interleave）进输出寄存器对。

仓库里的四处（都可以按第 3 节自检）：

1. `linear_hvx.c:28-32` 的 `reduce4`：`vshuff(b, a, 4)`、`vshuff(d, c, 4)`、`vshuff(cd, ab, 8)`，
   得到"每 4 个 lane 依次是四个输出的部分和"；
2. `fixed_attention.c:70,73` 的 `gather`：`vshuff(hi, lo, -4)`，把"偶数 lane 在一个寄存器、奇数 lane 在另一个寄存器"
   的向量对恢复成自然顺序；
3. `linear_hmx.c:119-121` 的 `store_rows`：`vshuff(..., 32)` + `vshuff(..., 64)` 两级，
   把 4 个 token 的 128 字节向量转成 HMX tile 需要的行布局；
4. `linear_hmx.c:156` 的 `merge_row`：`vshuff(top, sum, -4)`，把高 32 位与低 32 位交织成 8 字节元素（INT64）。

### 2.8 谓词、选择、条件累加

| Intrinsic | 汇编 | 语义 |
|---|---|---|
| `Q6_V_vmux_QVV(pred, a, b)` | `Vd32=vmux(Qt4,Vu32,Vv32)` | 按谓词逐字节选择：pred 为真取 a，否则取 b |
| `Q6_Vw_condacc_QVwVw(pred, acc, v)` | `if (Qv4) Vx32.w+=Vu32.w` | 谓词为真的 lane 才把 v 累加进 acc |

### 2.9 浮点（qf32 / sf）

| Intrinsic | 汇编 | 语义 |
|---|---|---|
| `Q6_Vqf32_vmpy_VsfVsf(a, b)` | `Vd32.qf32=vmpy(Vu32.sf,Vv32.sf)` | IEEE 单精度 × 单精度 → qf32 |
| `Q6_Vqf32_vadd_Vqf32Vqf32(a, b)` | `Vd32.qf32=vadd(Vu32.qf32,Vv32.qf32)` | qf32 加 |
| `Q6_Vsf_equals_Vqf32(v)` | `Vd32.sf=Vu32.qf32` | qf32 → IEEE 单精度位模式 |
| `Q6_Vsf_vmax_VsfVsf` / `Q6_Vsf_vmin_VsfVsf` | `vmax` / `vmin`（`.sf`） | IEEE 单精度最大 / 最小（`quantize_values.c:74` 用它限幅） |

要点：**qf32 不是 IEEE**。`quantize_values.c` 的注释记录了实测：qf32 乘与标量 IEEE 乘在 40.7% 的随机乘积上位不同；
qf32 加法也不等价（0.5+0.5 经 qf32→sf 得 1.00000012）。因此：

- attention 的 QK/AV 明确接受"与标量 FP32 不逐位相同"（`attention_hvx.h` 文件头）；
- 量化的取整阶段**完全放到整数域**做（见 3.5），不依赖任何 qf32 运算。

### 2.10 预取：`l2fetch`

两种写法：

- `Q6_l2fetch_AP(ptr, HEXAGON_V64_CREATE_H(dir, stride, width, height))`（`attention_hvx.h:23`）；
- 内联汇编 `l2fetch(%0,%1)`，第二个操作数是 32 位描述符（`linear_hvx.c:53`）。

描述符字段（SDK `examples/multithreading/src/multithreading_imp.c` 的注释；`HEXAGON_V64_CREATE_H` 定义在 `hexagon_types.h`，h0 是最低 16 位）：

| 32 位描述符 | 64 位描述符 | 含义 |
|---|---|---|
| `Rt[7:0]` | `h0`（bits 15:0） | height：要取多少个"宽 width"的块 |
| `Rt[15:8]` | `h1`（bits 31:16） | width：每块宽度（字节） |
| `Rt[31:16]` | `h2`（bits 47:32） | stride：取完一块后指针前进的字节数 |
| — | `h3`（bits 63:48） | 方向 / 保留（仓库传 0） |

仓库两处用法：

- `linear_hvx.c` 的 `prefetch()`：`(128u<<16)|(128u<<8)|(bytes/128)` → stride 128、width 128、height = bytes/128。
  32 位描述符的 height 只有 8 位，所以 `decoder_linear_prefetch` 把请求切成 ≤ 255×128 字节的块。
- `attention_hvx.h` 的 `decoder_block_prefetch4`：`HEXAGON_V64_CREATE_H(0, 512, 256, 4)` → stride 512、width 256、height 4。
  KV 行是 128 个 float = 512 字节，一个头只读其中 64 个 float = 256 字节，所以"每行只取一半、一次取 4 行"。

l2fetch 是**非阻塞**的：发出后程序继续执行，预取在后台进行。

## 3. 六个反复出现的套路

### 3.1 水平归约（把 32 个 lane 加成 1 个）

`linear_hvx.c:12 hsum()` / `fixed_attention.c:10 sum_words()`：

```c
v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));   // 32 lane → 16
v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));   // → 8
v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));   // → 4
v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));    // → 2
v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));    // → 1
return Q6_R_vextract_VR(v, 0);
```

旋转字节数 = lane 数减半对应的字节数（32 位 lane：64 字节 = 16 lane，…，4 字节 = 1 lane），所以必须 5 步。
**少一步就会漏掉一半**，仓库用 `-DRED_MUT=1` / `-DAMAX_MUT=1` 这类负向变异专门验证"少一步会被测试抓到"。
浮点版 `decoder_block_hsum_qf32` 用 `valign` 代替 `vror`，步数相同。

### 3.2 一次归约 4 个输出（`reduce4`）

`linear_hvx.c:27`：4 个累加向量 a/b/c/d 各 32 个 lane，要得到 4 个总和。

1. `vshuff(b, a, 4)` 与 `vshuff(d, c, 4)`，各自取 lo+hi 相加 → `ab` 的偶数 lane 是 a 的相邻两 lane 之和、
   奇数 lane 是 b 的；`cd` 同理；
2. `vshuff(cd, ab, 8)` 再取 lo+hi 相加 → 每 4 个 lane 依次是 a、b、c、d 的 4-lane 部分和；
3. 三次 `vror`（64 / 32 / 16 字节）把这 4 组部分和各自累加完。

结果向量的 lane 0..3 就是四个输出的总和；`merge4` 再把它与 hi 面的同一结果合成 INT64。
中间值都是"32 个 lane 的子集和"，沿用文件头的 INT32 界。最后一步（16 字节）由 `RED_MUT` 负向变异覆盖。

### 3.3 INT16 激活拆成 lo / hi 两面做精确点积

`linear_hvx.c` 的 `decoder_linear_dot`（`linear_hmx.c` 的 `load_activation` 是同一思路）：

- 低字节面（无符号）：`vand(a, 0x00FF00FF)` 保留每个半字的低字节 → `Q6_Vub_vpack_VhVh_sat` 窄化成 128 个 u8；
- 高字节面（有符号）：`Q6_Vh_vasr_VhR(a, 8)` 算术右移 8 位（保留符号）→ `Q6_Vb_vpack_VhVh_sat` 窄化成 128 个 s8；
- 于是 `a = lo + 256·hi`，点积拆成两个独立 INT32 累加器：
  `l += vrmpyacc(l, lo, w)`（u8×s8）与 `h += vrmpyacc(h, w, hi)`（s8×s8），全程走完 K；
- 最后每输出一次 INT64 合并：`S = ΣL + 256·ΣH`。

HMX 版（`linear_hmx.c:142`）多一步 `vxor(hi, 0x80808080)`：HMX 只吃 u8×i8，所以把 s8 面翻成 u8 面（等价于 +128），
合并式相应变成 `S = L + 256·(H − 128·Σw)`；`Σw` 是每个输出行的权重和，建块时一次算好存在 `w_sum`。

### 3.4 用谓词补进位做 INT64 合并

`linear_hmx.c:151 merge_row`：要算 64 位的 `l + (h << 8)`。

- 低 32 位：`sum = l + (h << 8)`；
- 高 32 位：`top = (l >>a 31) + (h >>a 24)`（符号位 + 高位）；
- 进位：`if ((h << 8) >u sum) top += 1`，用 `Q6_Q_vcmp_gt_VuwVuw` + `Q6_Vw_condacc_QVwVw`
  （必须用**无符号**比较才能检出 32 位回绕）；
- 最后 `vshuff(top, sum, -4)` 把高 / 低 32 位交织成 8 字节元素，整向量写进 INT64 数组。

### 3.5 整数域"半值远离零"取整（`rnd_vec`）

`quantize_values.c:33`：输入已限幅的 IEEE 乘积向量 p，输出 32 个 int32。

- `bits = p & 0x7FFFFFFF` 取绝对值位模式；`ef = bits >> 23` 取指数；`sh = min(150 − ef, 31)`；
- `mant = (bits & 0x007FFFFF) | 0x00800000` 补上隐含位；
- `half = 1 << (sh − 1)`；`r = (mant + half) >> sh`；
- `neg = vcmp_gt(0, p)`（把 p 的位模式当作负整数 ⇔ 符号位置位），`vmux(neg, −r, r)` 恢复符号。

注释写明了为什么不用 `|v| + 0.5` 再截断：`0x3effffff` 在 IEEE FP32 里 +0.5 会舍入成 1.0，而 `roundf` 应为 0；
qf32 加法也不是 IEEE。所以取整全程不碰 qf32。

### 3.6 浮点 attention 的 4 路累加

`attention_hvx.h:85 decoder_block_av_hvx`：4 行一组、4 组累加器（a/b/c/d 各 lo/hi 两个向量），
最后按树形相加 `(a+b)+(c+d)`，目的是拆开依赖链。累加器初值用 `Q6_Vqf32_vmpy_VsfVsf(zero, zero)` 而不是 `Q6_V_vzero()`：
qf32 的位模式与 IEEE 不同，零也要用 qf32 运算得到。

## 4. HMX：HexKL micro API

HVX 之外的另一条路：`src/dynamic/dsp/linear_hmx.c` 用 v73 的 HMX 单元算投影点积。
HMX 不是 intrinsic，而是**库函数 + VTCM 内存布局**。

### 4.1 资源与上电（不是指令，但读代码必须懂）

| 调用 | 作用 |
|---|---|
| `HAP_power_set(ctx, {HAP_power_set_HMX, hmx.power_up})` | 给 HMX 上电投票 |
| `HAP_compute_res_attr_init` / `_set_vtcm_param` / `_set_hmx_param` | 设置要申请的 VTCM 与 HMX 资源参数 |
| `HAP_compute_res_acquire(&attr, timeout)` | 取得资源句柄（仓库超时 100000 µs） |
| `HAP_compute_res_attr_get_vtcm_ptr(&attr)` | 拿到 VTCM 基址 |
| `HAP_compute_res_hmx_lock` / `_unlock` | 一次 block 调用期间独占 HMX |

### 4.2 用到的六个 HexKL 函数

| 函数 | 作用 |
|---|---|
| `hexkl_micro_hmx_config_size()` | 读回配置区需要多少连续字节 |
| `hexkl_micro_hmx_rm_to_wh_i8(base, offset, wt, row_tile, col_tile, wt_cols)` | 把 flat 行主序 int8 权重的一个 32×32 tile 转成 HMX 布局写入目标 |
| `hexkl_micro_hmx_setup_acc_read_int32(vtcm, config_off)` | 初始化"读 INT32 累加器"所需的配置区 |
| `hexkl_micro_hmx_acc_clear_int32()` | 清零累加器 |
| `hexkl_micro_hmx_mm_u8i8(vtcm, act_off, weight_off)` | 一次 64×32 u8 激活 × 32×32 i8 权重，结果**累加**进 64×32 INT32 累加器 |
| `hexkl_micro_hmx_acc_read_int32(vtcm, config_off, out_off)` | 把累加器读回到 VTCM（行主序 [64][32] INT32） |

对齐要求（`hexkl_micro.h`）：激活 2048 字节、权重 128 字节、配置区 256 字节。
仓库的 VTCM 布局（`linear_hmx.c:14-16`）用 `ACT_TILE = 64×32 = 2048`、`WEIGHT_TILE = 32×32 = 1024`、
`RESULT_BYTES = 64×32×4 = 8192` 拼出各段偏移，正好满足这些对齐。

### 4.3 一次 `decoder_hmx_dot` 的流程

1. `load_activation`：用 HVX 整向量把激活拆成 lo/hi 两个 u8 平面，按 tile 排进 VTCM（`store_rows` 做转置）；
2. 逐 32 个输出 tile：把权重 tile 从 DDR 整向量搬进 VTCM（并预取下一个）；
3. 每个平面：`acc_clear` → 对每个 K tile 调 `mm_u8i8`（累加走完整个 K）→ `acc_read_int32` 读回一次；
4. `merge_row`：HVX 把两个平面的 INT32 结果合并成 INT64（见 3.4）。

分工很清楚：**HVX 负责搬入、排布、合并，HMX 只做矩阵乘累加**。

## 5. 读代码时的常见坑

1. **参数顺序**：`vpack` 这类"两源合一"的指令，第一个参数通常对应结果的高位、第二个对应低位
   （`quantize_values.c:80` 的注释就是"低 32 个半字取 w[0]，高 32 个取 w[1]"）。读的时候先确认"谁进低位"。
2. **算术右移 vs 逻辑右移**：`vasr` 补符号位、`vlsr` 补 0。拆 hi 面用 `vasr` 正是为了保留符号。
3. **对齐**：任何 `*(HVX_Vector *)` 访问都要求 128 字节对齐；`linear_hmx.c` 文件头还规定 VTCM 只用整向量访问。
   `decoder_hmx_dot` 入口直接检查 `((uintptr_t)aq & 127)`，不满足就返回 NULL。
4. **溢出**：向量累加是 32 位 lane，仓库靠"文件头写清 INT32 界"保证不溢出。
   改 K 或权重幅度之前先重算这个界。
5. **qf32 ≠ IEEE**：任何"为什么这里不用浮点加法"的问题，答案基本都在 `quantize_values.c` 的注释里。
6. **向量对里的偶 / 奇 lane**：`vmpyacc_WuwVuhRuh` 把偶数 lane 放低寄存器、奇数 lane 放高寄存器，
   要恢复自然顺序得用 `vshuff(hi, lo, -4)`。
7. **`l2fetch` 字段位宽**：32 位描述符的 height 只有 8 位（≤255），超了要分块（`decoder_linear_prefetch` 就是干这个的）。

## 6. 怎么自己查一条指令

最可靠的字典是 SDK 头文件，每个宏上方都有汇编语法与原型注释：

```bash
H=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/target/hexagon/include
grep -B6 "^#define Q6_Vw_vrmpyacc_VwVubVb(" $H/hvx_hexagon_protos.h
#   Assembly Syntax:       Vx32.w+=vrmpy(Vu32.ub,Vv32.b)
#   C Intrinsic Prototype: HVX_Vector Q6_Vw_vrmpyacc_VwVubVb(HVX_Vector Vx, HVX_Vector Vu, HVX_Vector Vv)
#   Instruction Type:      CVI_VX
#   Execution Slots:       SLOT23
```

其他手段：

- 看反汇编：`scripts/build.sh` 会用 `hexagon-llvm-objdump -d` 生成 `build/<目录>/disassembly.txt`，可以把 intrinsic 与实际指令对照；
- 在模拟器上跑：`bash tests/dynamic/unit/test_attention_hvx.sh` 用 `hexagon-sim` 跑 HVX attention（64 个用例）；
- 读标量对照分支：`fixed_attention.c` 里 `#ifdef __HVX__` / `#else` 两侧是同一个算法。

## 7. 速查表（仓库内全部 intrinsic）

| Intrinsic | 一句话 | 出现位置 |
|---|---|---|
| `Q6_V_vzero` | 全零向量 | 多处 |
| `Q6_V_vsplat_R` | 标量广播成 32 lane | `linear_hvx.c`、`linear_hmx.c`、`quantize_amax.c`、`quantize_values.c`、`attention_hvx.h` |
| `Q6_R_vextract_VR` | 取一个 32 位 lane 到标量 | `linear_hvx.c:18`、`fixed_attention.c:16` |
| `Q6_V_lo_W` / `Q6_V_hi_W` | 拆向量对 | 多处 |
| `Q6_W_vcombine_VV` | 拼向量对 | `fixed_attention.c:58` |
| `Q6_Vw_vadd_VwVw` / `Q6_Vw_vsub_VwVw` | 32 位 lane 加 / 减 | 多处 |
| `Q6_Vw_vmax_VwVw` / `Q6_Vw_vmin_VwVw` | 32 位有符号 max / min | `quantize_amax.c`、`quantize_values.c` |
| `Q6_V_vand_VV` / `Q6_V_vor_VV` / `Q6_V_vxor_VV` | 逐位与 / 或 / 异或 | `linear_hvx.c:65`、`linear_hmx.c:142`、`quantize_values.c:45` |
| `Q6_Vh_vasr_VhR` | 16 位算术右移 | `linear_hvx.c:66`、`linear_hmx.c:142` |
| `Q6_Vw_vasl_VwR` / `Q6_Vw_vasr_VwR` | 32 位左移 / 算术右移 | `linear_hmx.c:152-154` |
| `Q6_Vuw_vlsr_VuwR` | 32 位逻辑右移 | `quantize_values.c:43` |
| `Q6_Vw_vasl_VwVw` / `Q6_Vw_vlsr_VwVw` | 逐 lane 变量移位 | `quantize_values.c:46,50` |
| `Q6_V_vror_VR` | 按字节循环右移 | `linear_hvx.c`、`fixed_attention.c`、`quantize_amax.c` |
| `Q6_V_valign_VVR` | 拼接后偏移取 128 字节（两源相同即旋转） | `attention_hvx.h:29-33` |
| `Q6_Vub_vpack_VhVh_sat` / `Q6_Vb_vpack_VhVh_sat` | 16 位 → 8 位饱和窄化（无符号 / 有符号） | `linear_hvx.c:65-66`、`linear_hmx.c:141-142` |
| `Q6_Vh_vpack_VwVw_sat` | 32 位 → 16 位饱和窄化 | `quantize_values.c:80,89` |
| `Q6_Wuh_vunpack_Vub` | 8 位 → 16 位展宽成向量对 | `fixed_attention.c:36,60` |
| `Q6_Vw_vrmpyacc_VwVubVb` / `Q6_Vw_vrmpyacc_VwVbVb` | 4 路字节点积累加（u8×s8 / s8×s8） | `linear_hvx.c:87-94,109-110` |
| `Q6_Vw_vdmpy_VhVh_sat` | 2 路半字点积（饱和） | `fixed_attention.c:37-38` |
| `Q6_Wuw_vmpyacc_WuwVuhRuh` | u16 × 标量半字对，偶 / 奇 lane 累加进向量对 | `fixed_attention.c:62-66` |
| `Q6_W_vshuff_VVR` | 跨寄存器多级 2×2 转置（rt 定元素大小，负值 = 交织） | `linear_hvx.c:28-32`、`fixed_attention.c:70,73`、`linear_hmx.c:119-121,156` |
| `Q6_Q_vcmp_gt_VwVw` / `Q6_Q_vcmp_gt_VuwVuw` | 32 位比较（有符号 / 无符号）→ 谓词 | `quantize_values.c:51`、`linear_hmx.c:155` |
| `Q6_V_vmux_QVV` | 按谓词选择 | `quantize_values.c:56` |
| `Q6_Vw_condacc_QVwVw` | 按谓词条件累加 | `linear_hmx.c:155` |
| `Q6_Vqf32_vmpy_VsfVsf` / `Q6_Vqf32_vadd_Vqf32Vqf32` | qf32 乘 / 加 | `attention_hvx.h`、`quantize_values.c:73` |
| `Q6_Vsf_equals_Vqf32` | qf32 → IEEE 单精度 | `attention_hvx.h:34,101-102`、`quantize_values.c:73` |
| `Q6_Vsf_vmax_VsfVsf` / `Q6_Vsf_vmin_VsfVsf` | IEEE 单精度 max / min | `quantize_values.c:74` |
| `Q6_l2fetch_AP` / 内联 `l2fetch` | L2 预取（非阻塞） | `attention_hvx.h:23`、`linear_hvx.c:53` |
