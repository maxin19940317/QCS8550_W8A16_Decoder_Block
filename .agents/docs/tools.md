# CLI 工具与输入约定

Python 3.9+，标准库，无网络、无设备配置修改。所有示例从库根目录运行，输出默认 stdout；指定输出文件的工具拒绝覆盖已有文件。示例数据均为合成样例。

## Profile TSV

```bash
python3 .agents/skills/sm8550-npu-development/scripts/profile_tsv.py examples/profile.tsv --frequency-hz 19200000 --rep-min 1 --kv-length 0 --total-column ELAPSED
```

TSV header：`rep`、`L`（可选过滤字段）及非负整型 ticks 列。频率必须由调用者提供；各列独立统计，p95 为 nearest-rank。无明确总耗时字段时默认不输出 FULL_CALL。`--exclusive A,B,C` 只有调用者确认每一行区间完整、互斥且同 scope 时可用，不能用父子计时混合。

## 量化码值比较

```bash
python3 .agents/skills/npu-quantization-and-qnn/scripts/compare_codes.py ref.bin candidate.bin --dtype u16 --endian little
```

输入为等长、非空、连续 raw 整数 Tensor；必须先验证 shape/layout/stride/encoding 对应。不处理文件 header、padding 或 layout 转换。输出 JSON：first/worst mismatch、mismatch ratio、max/mean absolute code error。退出码 0=identical，1=mismatch，2=输入错误。结果只证明这些输入字节按指定 dtype 相等/不等，不证明所有输入 QNN bit-exact。大文件注意内存占用（全文件读取）。

## QNN OP_TRACE

```bash
python3 .agents/skills/npu-quantization-and-qnn/scripts/trace_summary.py optrace.json --events-csv events.csv > summary.json
```

输入为包含 traceEvents 数组的 JSON。使用 X 完整事件，含 args.opid 的事件视为 operator，其他 X 单独列出；无 opid 时 all view 统计全部 X。auto 仅在 pid=0 与非零 pid 的 operator 全事件（除 pid）多重集严格一致时自动选 node view；混合非镜像时要求显式选择 `--view nodes|overview|all`。输出 raw unit 的 sum/union/overlap、节点/线程/flag 统计及外层事件；CSV 包含选中事件 args_json。不能自动确认依赖图、资源实际硬件身份、物理 busy、时钟单位或内存计数含义。多次捕获需要先按实际运行边界分段；tid 聚合采用该 trace 的逻辑 lane 视角。保留原始 trace；大文件注意内存占用。

## VTCM 生命周期规划

```bash
python3 .agents/skills/npu-kernel-engineer/scripts/plan_vtcm.py examples/vtcm.json --output /tmp/npu-plan.json
python3 .agents/skills/npu-kernel-engineer/scripts/plan_vtcm.py /tmp/npu-plan.json --check
```

JSON：capacity（可选，实际可用 bytes）、buffers（name 唯一、size 正整数 bytes、alignment 正整数默认128、start/end 非负整数且 start<=end，可选固定 offset）。offset 是相对 VTCM base；调用者保证 base 满足硬件对齐。时间区间闭区间，地址半开区间。不支持显式 alias；合法 alias 需作为合并 buffer 表示。输入必须覆盖所有异步最后访问；脚本不推断 DMA 完成。输出 peak_live_lower_bound、footprint、gap_bytes、strategy、buffers。size-first 与 start-first 两种启发式选择最小 footprint；下界相等时可证明该抽象模型最优，否则不保证。capacity 超限仅表示本次规划失败，不证明不存在可行布局。`--check` 校验所有偏移。

## 热循环反汇编效率审计

```bash
python3 .agents/skills/npu-kernel-engineer/scripts/audit_hotloop_asm.py build/<variant>/disassembly.txt --func <hotspot>
```

静态解析 `hexagon-llvm-objdump -d` 反汇编文本，按函数与内层硬件循环（`loop0` / `loop1` 至 `:endloop0` / `:endloop1`）统计 VLIW packet 数、指令/packet 密度、`v0..v31` 向量寄存器使用数、`vmem/vmemu(r29/r30+...)` HVX 向量栈 spill、`mem*(r29/r30+...)` 标量栈 spill 及意外 `call`/`callr`。支持 `--func`（可重复正则过滤）、`--top N` 与 `--json`。该工具提供静态微架构效率证据（`STATIC`），不替代真机 `2×ABBA` 实测。

## V0.2.0：ABBA 原始步骤复算

`python3 tools/abba_analyzer.py examples/abba/manifest.json`；可用 `--root EXTRACTED_BUNDLE_ROOT`。输入为独立分析 manifest（不是 `templates/experiment-manifest.json`）：字段 `reps_per_arm`, `warmup_reps`, `phase`, `magic`, `backend`, `workers`, `arms`（按实际顺序，每项 label/variant/path，完整 ABBA 周期）。路径是 root 下相对路径，不接受目录穿越。支持严格 R9 `steps.tsv` schema：`phase rep L T start_ns end_ns transport status magic backend workers length ok`，每 rep 恰一条 (0,512) 和 (512,1)，严格检查时间、重复、envelope、length、错误和缺对；失败即 exit 2。每臂报告原始有效 ns、SHA256、min/p50/nearest-rank p95/max；合并 A/B 的 T512、T1 和同 rep 累计（只含两个计时 RPC）及描述性 pairwise。不会自动判断 RETAIN、实际 arm 执行顺序、run identity、频率、正确性或正式发布。连续 decode/其他 schema 不支持；需独立工具。不要将合成 example 当设备结果。

## V0.2.0：构建字节身份核验

`python3 tools/build_identity_verify.py manifest.sha256 --root .`：标准 SHA256 manifest；相对路径基于 root。也支持历史 R9 `build-identity.txt`：

```bash
python3 tools/build_identity_verify.py EXTRACTED/build/.../build-identity.txt \
  --root EXTRACTED --format build-identity \
  --strip-prefix /old/repository/absolute/root/
```

显式 strip prefix 后映射到 root；build-identity 中裸文件名按 manifest 父目录；不匹配的绝对路径标 unmapped，不读取宿主外部文件。拒绝重复/非法行、逃逸/重叠 prefix。输出每项 match/mismatch/missing/unmapped、计数及元数据。exit 0 全部匹配；1 有 mismatch；2 缺失/未映射/格式或 IO 错误。字节身份不是签名、完整构建或运行加载证明。需独立绑定每臂 ELF、输入等。验证包自身使用根 `manifest.sha256`（不包含 manifest 自身）。

目标 Stack Audit 继续使用真实项目 `tools/common/stack_audit.py`，严格外部函数预算与 high-water；该库没有替代的目标审计工具，避免不完整通用解析器被误认为验收工具。
