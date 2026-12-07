# 逐 token INT16 激活与缩放语义

## 激活量化

每个 token 行独立量化：

1. `amax = max_k(abs(x[k]))`；
2. `d = amax / 32767.0f`；
3. `id = d != 0 ? 1.0f / d : 0.0f`；
4. `aq[k] = roundf(clamp(x[k] * id, -32767, 32767))`；
5. `a_scale = d`。

逐步 FP32 运算按 RNE，转整数使用 `roundf` 的半值远离零规则。全零行、scale
下溢或倒数上溢时统一生成零 scale 和全零激活。输入含 NaN 或 Inf 时返回数值
错误，且不得提交输出。

## 整数点积与输出缩放

对 token `t` 和输出通道 `n`：

```text
S  = sum_k(qs[n,k] * aq[t,k])
t1 = (float)S
p1 = weight_scale[n] * activation_scale[t]
y  = t1 * p1
```

`S` 是精确整数，参考实现使用 INT64。实现可以分段计算，但合并后的整数必须
等于数学和。三步 FP32 运算分别舍入，禁止融合乘加。设备实现接受完整 INT16
输入值域；量化器本身不产生 `-32768`。

任一规范缩放结果非有限时，调用返回数值错误，调用者输出和 KV 状态保持不变。
