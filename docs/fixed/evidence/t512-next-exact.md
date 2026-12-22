# 固定 T512 后 position 512 逐码复验

2026-12-15。本轮接手时，`b38a197` 已补上 next dump 原子性用例，
`9bfd71c` 已修复 SiLU 表和 SwiGLU 码域计算。本轮复算原始证据，
扩展后半段原子性和参考身份回归，并用新构建重跑真机 smoke。

修复前，宿主诊断中 rms2、gate、up 已逐码相同，最早分叉在 SwiGLU。
旧 FP32 路径产生 4 个 SwiGLU 码差，随后 down 有 31 个码差，residual2
的 hidden 有 9 个码差。FP64 码域乘法与参考舍入对齐后，六个节点的宿主 dump 全部相同。
回退到旧 FP32 的 SwiGLU mutation 精确复现 4 个错码，首错索引为 358。

| 节点 | 宿主差异码数 / 总码数 |
| --- | ---: |
| rms2 | 0 / 896 |
| gate | 0 / 4864 |
| up | 0 / 4864 |
| SiLU × up | 0 / 4864 |
| down | 0 / 896 |
| residual2 hidden | 0 / 896 |

真机使用条件编译的 fixed T512 构建，从空缓存执行 512 行 prefill 和 position 512
的一步 decode。prefill hidden、K、V 分别为 **0/458752、0/65536、0/65536**，
next hidden、K、V 分别为 **0/896、0/128、0/128**。两次调用状态为 0，提交长度
分别为 **512、513**。对照为同一试构图和已登记输入的独立 CPU 参考。该采集为 smoke。

## 原子性与参考身份

- 原子性用例覆盖 rms1、QK 和后半段六个节点。诊断停止后，调用者输出、已提交 KV
  和长度通过检查，整个 KV 工作缓存的摘要也一致。用例同时覆盖诊断前拒绝读回和错误长度拒绝。
- RMS 与 SwiGLU 测试核对组合 profile 的登记 SHA-256，并核验参考的图、输入、生成器、
  tensor shape、编码和字节哈希。历史参考必须匹配当前清单的完整早期前缀；测试覆盖
  合法追加、新清单篡改及缺少必要输入登记的前缀。使用固定 Windows Python/NumPy
  再生成的 CPU 参考复现了全部 40 个 tensor 身份。

## 归档

`source/fixed-t512-next-exact-20261215.tar.gz` 包含真机原始输出、steps、执行件、
参考和六个宿主节点 dump。取出归档内的 `replay.py`，从仓库根以归档路径为参数运行，
可独立复验六份最终输出和后半段宿主节点。组合 profile 和反证使用的旧 RMS1 样本分别在
清单中登记为 `source/fixed-t512-profile-20261215.bin` 与
`source/fixed-t512-rms1-before-20261215.u16`。
