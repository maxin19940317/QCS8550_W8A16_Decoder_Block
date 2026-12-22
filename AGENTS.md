# SM8550 NPU 工程约束

## 项目范围

本仓库实现 QCS8550 / SM8550（Hexagon v73）的单个量化 decoder block，覆盖
short/long KV decode 和 T512 prefill，不声称完整模型 token 吞吐。
Dynamic 路线使用逐输出通道 signed INT8 权重和逐 token signed INT16 激活；
fixed 路线的编码和计算遵循其独立契约。Dynamic 默认使用 HMX 投影和带预取的
HVX attention：可见历史至少 64 行时按头分给四个 worker，prefill 按 8 token
分块，FFN 量化使用四个 worker。

## 强制规则

1. NPU 任务先读取 `.agents/skills/sm8550-npu-development/SKILL.md` 的路由和共同约束；按任务选择一个主 Skill，只有真实跨域依赖才加载其他 Skill。
  显式调用专业 Skill 时也遵循本文件。Review/分析默认只读，修改任务才编辑。

2. 先核实当前源码、实际编译 variant、硬件能力、数值契约与测量边界。区分 OBSERVED / DERIVED / HYPOTHESIS / UNKNOWN；未确认的 SDK/ISA/QNN 私有行为不是事实。

3. 保留独立 Scalar Oracle、量化节点、舍入、饱和、alias 与失败语义。不擅自修改测试阈值；近似方案须独立 variant、有误差预算并获批准。

4. 热路径避免逐元素软件浮点、除法、取模、动态分配、日志与计时；先证明范围再外提检查。HVX 优化应向量化主体，HMX 应考虑 Packing、驻留、Readback、Epilogue 和同步。

5. VTCM 使用实际资源约束；异步最后访问完成前不得复用或释放 Buffer。不得假定 worker 数等于 HVX context 数、API 返回即硬件完成。

6. 每次变更运行适用构建与正确性测试，性能变更做同条件真机 Benchmark（可用时）。未测不宣称加速；无真实 QNN dump 不宣称 QNN bit-exact。不得伪造命令、结果、设备能力。

7. Profile 区分计时单位、wall、worker sum、busy cycles；不重复相加嵌套字段，不把独立 p50 之和当整次 p50，不把 API 时间/trace coverage 当硬件利用率。

8. 优先小范围、可回退变更；不得无目的重构、静默 fallback 或通过新增宏代替验收。禁止未经授权的破坏性操作、提交/推送、修改设备频率或权限。

9. 参考实现或实验变体必须显式启用，不得静默替换默认路径。
   Kernel 数值精度与模型质量分别报告。

10. 性能按场景报告完整调用 wall time；设备结论必须有归档输出及完整身份绑定。
    外部模型、权重、状态和设备输出仅在 SHA-256 匹配
    `artifacts/manifest.sha256` 时接受。

11. 失败调用不得提交输出或推进 KV 长度。新的 runner 行为必须有单元测试或
    fake-adb 回归测试。

12. 源码与生成物分离，生成文件放在 `build/`；大小计算必须防溢出，资源按
    获取的逆序释放。除非有明确测试及证据记录，不改变数值表达式求值顺序。

13. 不添加 QNN 图转换工作流、GGML、llama.cpp 或整模型生成工具。文档使用中文，
    数字必须与代码和报告一致；review 时逐项复算。

交付：证据、变更、数值契约、实际命令与结果、性能、限制；使用 PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A（注明原因）。共同规范位于 `.agents/skills/sm8550-npu-development/references/`。
