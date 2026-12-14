# PROFILER_CAPABILITY_REPORT.md — PUB04 §6.1

实机探针结论（2026-12-14，工具：`scripts/collect_profiling.py capability`，
原始输出：`profiling/profiler_environment.json`）。所有结论来自当前真实环境运行，
未假设 Linux ROCm 行为可迁移到 Windows。

## 环境指纹

| 项 | 值 |
|---|---|
| GPU | AMD Radeon RX 7900 XTX（gfx1100，24 GB） |
| torch | 2.12.0+rocm7.14.1 |
| HIP | 7.14.60850 |
| 平台 | Windows Native（非 WSL2） |

## 能力矩阵（探针实测）

| 能力 | 状态 | 证据 |
|---|---|---|
| torch.profiler 导入与运行 | ✅ 可用 | 探针 profile 全程无异常 |
| CPU Activity（op 级 CPU 事件） | ✅ 可用 | key_averages 含 aten op CPU 时间 |
| **GPU Kernel Timeline（Kineto HIP activity）** | ❌ **不可用** | chrome trace 事件类别仅 `?`/`cpu_to_cuda`，无 `kernel`/`gpu_memcpy` 类别；`torch/lib` 中不存在 roctracer/rocprofiler 动态库 |
| Chrome Trace 导出 | ✅ 可用 | 探针导出成功（顶层为 list 的 kineto 变体格式，已适配） |
| **HIP Runtime API Trace（launch API 调用记录）** | ❌ **不存在** | P00 审计：trace 中没有任何 hipLaunchKernel/cuLaunchKernel 类 runtime API 事件 |
| op 级聚合 device 时间（key_averages） | ⚠️ 有值但语义受限 | `device_time_total` 有数值；由于无 per-kernel 时间线事件，仅作辅助口径 |
| flow-start 关联记录（cat cpu_to_cuda） | ⚠️ 存在但**不是** launch API | kineto 为 ~97% 的 aten 算子记录及标注发出带唯一 flow id 的 ph='s' 关联记录；其名称含 as_strided/view/empty_strided 等纯 host 元数据算子——不可能都是 kernel launch |
| torch.cuda.Event 计时 | ✅ 可用 | 50 次 matmul 计时 1.365 ms 返回正常 |
| 高精度 CPU 墙钟 | ✅ 可用 | perf_counter_ns |
| AMD 官方 CLI 工具（rocprof/omniperf/omnitrace/rocm-smi） | ❌ 均不在 PATH | which 全部为空 |
| torch.cuda API 命名注意 | — | ROCm 后端沿用 `torch.cuda` 命名（`torch.version.cuda=None`、`torch.version.hip='7.14.60850'`），文中所有 `torch.cuda.*` 均为 HIP 执行 |

## 对 PUB04 的影响（如实声明）

1. **本环境可以取得**：完整 CPU Host Timeline（op 级）、每帧 aten 算子调用事件计数、
   cpu_to_cuda flow-start 关联记录计数（**正确命名：非 launch API 调用数**，见 P00 审计）、
   Graph Replay 事件与计数（带时长 X 记录 + runtime 计数器）、各阶段 CPU 墙钟、
   Graph Capture 阶段的 CPU 追踪（真实 ts/dur 事件时间轴见 fig28/29）。
2. **本环境不能取得**：GPU Kernel 执行时间线（kernel 级 GPU activity track）。
   Figure 06/07 为逐帧事件统计图（非 Timeline）；真实 CPU 事件时间轴见 Figure 28/29
  （真实 ts/dur，标注插桩开销）；二者都不是 CPU/GPU 关联时间轴；
   GPU Kernel Count 保持「基于操作结构的估算」口径（约 7,700 小 kernel/帧），
   不得表述为直接测量。
3. 微基准（kernel_cost.json / graph_cost.json，历史 R3）与消融对照（F1↔F4）继续作为
   GPU 执行侧证据；CPU trace 提供新增的 host 侧直接测量。
4. 未替换正式环境、未升级驱动、未迁移 WSL2（任务书纪律）。
5. 环境备注：`HIPRTC_COMPILE_OPTIONS_APPEND` 指向用户另一项目的 miopen_shims include
   目录（会话继承），正式历史实验在同一环境完成，本报告如实记录。

## 与历史证据的一致性

- 历史 `CUDAGraph.debug_dump` 失败（qts06_graph_nodes.json：dot 文件 FileNotFoundError）
  与本探针「Kineto HIP activity 不可用」同属该 ROCm Windows 栈的 trace 导出限制，
  两者互相印证：图节点数在该栈上不可直接导出。

## P00 修订记录（2026-12-14，最终审阅）

对已采集 trace 的直接重解析结论：

1. 每个 trace 只有两类记录：`(cat 缺省, ph 'X')` 完整事件（aten 算子 + 标注）与
   `(cat 'cpu_to_cuda', ph 's')` flow-start 记录（带唯一 flow id）。
2. **不存在 HIP runtime API trace**（无任何 launch API 事件）。因此不得把 cpu_to_cuda
   事件称为“实际 HIP Kernel Launch API 调用”。v1 分析中 “每帧 ≈29,140 条 host→GPU 启动
   记录” 的命名有误；正确口径为：官方每帧 **≈30,115 次 aten 算子调用事件**（host 侧真实
   执行的派发工作）与 ≈29,129 条 flow-start 关联事件（次级口径）。
3. Replay 标注：每帧恰 1 条带时长的 'X' 记录（3.3–3.8 ms/次）+ 1 条同 ts flow 记录；
   窗口内实际 replay 次数 = 10（X 记录数），整个生成 = 217（runtime 计数器，= 帧数）。
   v1 的 “每帧 2 次” 是把两类记录混计，已在提取层修正。
4. 逐帧统计只使用完整可确定窗口（9 个；最后一段窗口结束时间为推算，仅作敏感性检查行保留）。
