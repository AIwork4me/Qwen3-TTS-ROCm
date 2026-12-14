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
| 启动 API 事件（launch records） | ✅ 可用 | trace 中出现 `cpu_to_cuda` 类别（CPU→GPU 提交记录） |
| op 级聚合 device 时间（key_averages） | ⚠️ 有值但语义受限 | `device_time_total` 有数值；由于无 per-kernel 时间线事件，仅作辅助口径 |
| torch.cuda.Event 计时 | ✅ 可用 | 50 次 matmul 计时 1.365 ms 返回正常 |
| 高精度 CPU 墙钟 | ✅ 可用 | perf_counter_ns |
| AMD 官方 CLI 工具（rocprof/omniperf/omnitrace/rocm-smi） | ❌ 均不在 PATH | which 全部为空 |
| torch.cuda API 命名注意 | — | ROCm 后端沿用 `torch.cuda` 命名（`torch.version.cuda=None`、`torch.version.hip='7.14.60850'`），文中所有 `torch.cuda.*` 均为 HIP 执行 |

## 对 PUB04 的影响（如实声明）

1. **本环境可以取得**：完整 CPU Host Timeline（op 级 + 启动 API 级）、每帧 Host Launch
   计数（CPU trace 中的启动 API 事件计数）、Graph Replay 事件与计数、各阶段 CPU 墙钟、
   Graph Capture 阶段的 CPU 追踪。
2. **本环境不能取得**：GPU Kernel 执行时间线（kernel 级 GPU activity track）。
   因此 Figure 06/07 为 **CPU Timeline**（明确标注），不是 CPU/GPU 关联时间轴；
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
