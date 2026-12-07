# 独立工程迁移报告

日期：2026-12-07。

## 来源

- 历史仓库：`/home/maxin/Code/QNN/QCS8550_Decoder_Quant`；
- 固定提交：`52aae82b78f806693c5601d2700bf591087a5c32`；
- 读取方式：仅 `git show <commit>:<path>`；
- 白名单：55 个源文件，逐文件 SHA-256 与新路径见
  `artifacts/source-files.sha256`。

固定提交中不存在设计草案最初引用的单 Block 性能报告，因此没有从脏工作区
补取；第六份来源证据改用固定提交内实际存在的分段归因报告。

## 已验证

- 新仓库为独立 Git 历史，默认路线只有逐输出通道 INT8 权重与逐 token INT16
  激活；
- 默认宏：HVX attention 加预取、gate/up 四 worker、down 四 worker、
  prefill 块 8、prefill FFN 四 worker，decode 不启用该 FFN 拆分；
- Host 故障注入 8 项通过，失败不提交调用者输出；
- fake-adb 覆盖成功、设备停止、拉取失败、缺输出和缺完成标记；
- 结果包校验器能拒绝缺标记、空输出、哈希不一致和符号链接；
- Hexagon 模拟器 attention 64 项通过；
- 默认和 profile 均由 SDK 6.6.0.0、工具 19.0.07、NDK r25c 成功构建；
- 默认构建栈审计：调用链 1224 字节，上限 8192；worker 752 字节，上限
  4096；
- profile 构建栈审计：调用链 1384 字节；worker 752 字节；
- 固定提交旧执行件与新默认执行件的 7 个关键函数反汇编一致，标准化只移除
  地址并映射更名符号。比较覆盖 Block 调用、worker、Linear 点积、amax、
  激活量化、输出缩放和 RPC run。

## 未验证

- 历史构建脚本的栈审计使用 Python 3.9 API，在当前系统 Python 3.8 下停止；
  旧 ELF 与反汇编在停止前已生成，反汇编比较不受影响；
- 外部模型、权重、hidden state 和 RoPE 文件尚未在新仓库路径重新准备；
- 因上述外部工件未确认，本轮未运行 CPU 三场景参考，也未执行新仓库真机
  smoke；
- 未复验完整模型质量、锁频性能、长时间热稳定性和功耗。

这些项目保持“未验证”，不得由历史结果或源码可达性推断为通过。
