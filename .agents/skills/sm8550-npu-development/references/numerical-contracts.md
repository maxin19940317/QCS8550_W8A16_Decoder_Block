# 数值契约与精确性

## 通用检查

记录每个边界的 dtype、scale、offset、per-channel axis、shape、layout、rounding、saturation、bias domain。项目 offset 是负 zero point：real=scale*(code+offset)。U16 [0,65535]；I16 [-32768,32767]。不要混用。

## W8A16

令 a 为 U16 原码、w 为 I8 原码，Za/Zw 为零点：

```
acc = sum((a-Za)*(w-Zw))
a = lo + 256*hi
acc = dot(lo,w)+256*dot(hi,w)-Za*sum(w)-Zw*sum(a)+K*Za*Zw
```

静态对称权重 Zw=0，可预计算权重和。U8 动态权重转 I8 可无损采用 w=u-128、Zw=Zu-128；不能简单认为 u-Zu 必落入 I8。该数学转换不等于已证实的 QNN 私有 signed packing 方式。

位宽分析：|acc| <= K*max_abs_centered_a*max_abs_centered_w；加上 correction/bias 和定点乘积也要证明不溢出。两路 U8×I8 可分别 I32 累加（需按 K 证明），组合通常需要更宽位宽或已验证的截断规则。负数移位不能依赖未记录的实现定义行为。

## 当前 fixed-route Projection（仅当源码/数据确认适用）

现有 Oracle 使用 offset 而非 Za；P=sum(a*w)，C=sum(w)*offset_a：

```
B = floor(P/256) + floor((C+127)/256)
v = 256*B*multiplier
y = clamp_u16(floor(floor(v*256+0.5)/256+0.5)-offset_y)
```

在精确实数下双重 floor 等价于 floor(v+128.5/256)，但 binary64 中间舍入需要单独验证。不能替换为通用 Q31 Round-to-nearest。Plane merge 可利用 floor((lo+256*hi)/256)=hi+floor(lo/256)。使用当前已验证乘数格式与边界 fallback，除非建立新契约。若采用 Q40 乘数、Q32 右移等形式，必须核对实际源码、位宽和误差界。

## Elementwise / RMSNorm / RoPE

- Add 的 floor(x/2^s+0.5) 可候选整数化，先证明 shift/加法/负数语义，并验证原 binary64 临界点。
- RMSNorm 可用 centered code 平方和与每行一次 reciprocal sqrt，gamma/scale 预计算。保留 epsilon、bias、原 floor 规则；浮点重关联需差分测试。中间平方和宽度需证明。
- RoPE 64 U16 lane 适合 128-byte vector。必须保留 swap/signed/cos/sin/add 中已定义的量化边界；不能将其未经验证折叠为单次浮点旋转。
- Softmax 遵守 causal/mask、归一化规则、全 mask 语义；只有实际算法证明/验证概率和上界时才使用 AV 累加范围特化。
- AV pe.offset==0 时，与其相乘的列和 correction 可消除；其他权重零点补偿仍须保留。ZP0 特化必须在入口验证。
- SwiGLU LUT/分段近似应有明确误差预算，优先验证严格路径。检查饱和边界、所有 LUT 输入或足够的覆盖证明。

## 精度门禁

Strict：逐码值一致，实际测试覆盖边界、随机、负数舍入、临界点、极值、tail、mask、layout、alias、并发及错误路径。Approximate：独立策略，明确最大误差、码值不一致率、模型任务精度门槛，经授权方可替代严格路径。与自研 Oracle 一致不能称为 QNN bit-exact。

V0.2.0 扩展：`knowledge/numerical-proofs/guard-proof-obligations.md`。精确 fallback 必须覆盖所有改写的归约、root、转换和中间节点；有限操作数不能保证有限中间结果。概率和必须由实际存储 U16（饱和后）计算。
