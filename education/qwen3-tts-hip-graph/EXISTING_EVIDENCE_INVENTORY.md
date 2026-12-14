# EXISTING_EVIDENCE_INVENTORY.md — QTT-GRAPH-1.1-PUB（PUB00 审计）

审计时间：2026-12-14。基线：远端 main `a735a3b694c43640d3587aa1ac55ee4674da2cce`
（PR #6 已合并，merge commit `a735a3b`；任务书中的 `cf1dfb2…` 为历史 Draft 阶段 SHA，
本地不存在，内容以远端 main 为准）。本地内容等价工作树：`research/qtt-graph-1.1-publication-evidence`
（基点 `8b53e17`，树 `a60bff86…`；远端 main 树为 `f94b68fc…`——远端在 `aa6403a` 之上重建，
发布时必须走 REST API 在远端树上叠加，不能用本地树直接对推）。

## 1. 环境指纹（真机核验，2026-12-14）

- GPU：AMD Radeon RX 7900 XTX（gfx1100，24 GB），VRAM 空闲 23.8/24.0 GB（审计时）
- torch 2.12.0+rocm7.14.1 · HIP 7.14.60850 · Python 3.12（venv）
- 封存报告口径：Windows 11 · 驱动 32.0.32029.2010 · transformers 4.57.3 · qwen-tts 0.1.1 · BF16
- 模型快照：VoiceDesign `1fb7c3d2…` / Base `45feed57…`（本地 `models/` 齐全，未改动）
- matplotlib 3.11.2 + numpy 2.5.5（本轮 pip 安装，仅用于绘图，不进入任何测量路径）
- 其他会话占用：两个 uvicorn 进程（端口 8799，rvl-work 会话服务，不占显存，与封存分支无关）

## 2. 已具备且可直接发布的素材（A 类：复用）

| 素材 | 路径（相对仓库根） | 用途 |
|---|---|---|
| 最终报告 | `research/QTT-GRAPH-1.1-S/FINAL_REPORT.md` | PUB02/07/08/11 数据权威来源 |
| 正式性能明细 | `research/QTT-GRAPH-1.1-S/benchmark/formal_11S_summary.json` | Figure 01–03 原始数据 |
| 独立统计重建 | `research/QTT-GRAPH-1.1-S/benchmark/final01_reconstruction.json` | 60 对/60/60 复核 |
| 消融数据 | `research/QTT-GRAPH-1.1-S/evidence/qts01_ablation_{voice-design,base}.json` | Figure 15–18（`all_exact:true` 全部逐位一致） |
| 容量边界 | `research/QTT-GRAPH-1.1-S/evidence/qts04_capacity_boundary.json`、`qts04_f2_long.json` | Figure 26–27 |
| 图节点不可导出证明 | `research/QTT-GRAPH-1.1-S/evidence/qts06_graph_nodes.json` | PUB04 口径（debug_dump 失败记录） |
| 算子微基准 | `research/QTT-GRAPH-1.0/evidence/r3/kernel_cost.json` | Figure 10 |
| 图成本微基准 | `research/QTT-GRAPH-1.0/evidence/r3/graph_cost.json` | Figure 23–24（capture/replay/池内存） |
| 语义执行追踪 | `research/QTT-GRAPH-1.0/evidence/r1/trace/trace_sdpa_math.json` + `verify_sdpa_math.json` | PUB03 执行结构（T1/T9） |
| 正式原始记录 | `research/QTT-GRAPH-1.0/benchmark/h2h_{voice-design,base}_sdpa_math_{p0,p1,q0..q4}.json` | 60+ 条记录：wall/audio/frames/codes_sha256/pcm_sha256/wav_sha256 |
| 历史 WAV 资产 | `artifacts/QTT-GRAPH-1.0/h2h/**`（359 个 WAV，未入 Git，本地在原 checkout） | PUB01 演示音频（哈希验证后复用）、PUB08 波形图 |
| s06 A/B 对 | `artifacts/QTT-GRAPH-1.1/s06_tts/B0{1,2,3}_{official,f4}.wav` | 辅助演示 |
| 固定轨迹 | `artifacts/QTT-GRAPH-1.0/trajectories/trace_sdpa_math_seed101.pt` | PUB03 结构参考 |
| F01 冻结输入 | `research/QTT-GRAPH-1.0/configs/f01_assets.json` | PUB01 输入文本/声音描述/词典/seed |
| 预注册协议 | `research/QTT-GRAPH-1.1-S/configs/prereg_formal_11S.json` | PUB02 口径 |
| 运行脚本 | `research/QTT-GRAPH-1.0/scripts/{bench_h2h,trace_official,verify_graph,verify_sampling}.py`、`research/QTT-GRAPH-1.1-S/scripts/*` | 复现与派生脚本基础 |
| REST 发布链 | `research/QTT-GRAPH-1.1-S/scripts/push_via_api_11S.py` | PUB12 发布（git transport 被阻断） |

## 3. 已具备但需要可视化（B 类）

- Figure 01–03（性能）、04–05（执行结构）、10（微基准）、11–14（机制示意）、15–18（消融）、
  19–22（逐位一致）、23–27（冷捕获/内存/长文本）：全部数据在 A 类 JSON/记录中，缺 SVG/PNG。
- 需要从历史 WAV / 记录导出：波形叠加（Figure 20）、差分曲线（Figure 21）、
  60/60 正确性矩阵（Figure 22）。

## 4. 必须补充真机实验（C 类）

| 缺口 | 补充方式 | 服务于 |
|---|---|---|
| 真实 CPU/GPU Profiling（B1/F1/F2/F4 稳定 decode 窗口） | torch.profiler 真机探针（能力审计先行） | PUB04、Figure 06–09 |
| Graph Capture/Replay 阶段追踪 | 同上，独立窗口 | PUB04 §C |
| Codec Tokens + Native PCM 原始数组（.npy） | vd_short seed101 官方+F4 各跑一次自然 EOS 导出 | PUB08、Figure 19–21 |
| 真实终端运行日志（新一轮） | PUB08 导出运行时同步留存控制台日志 | PUB01、PUB03 |
| Profiler 能力审计报告 | 探针实测 `torch.profiler`/Kineto/HIP activity | PUB04 §6.1 |
| 截图素材 | 尝试 PowerShell 真实截屏；失败则只交日志+脚本（任务书允许） | PUB01 §3.1 |

## 5. 当前工具链无法提供的素材（D 类，如实标注）

- **GPU Kernel Timeline**：取决于 Kineto 在 Windows ROCm 栈上的 GPU activity 支持（探针决定）。
  若不可用，Figure 06–07 降级为 CPU Timeline 并明确标注。
- **Graph Node Count 直接测量**：`CUDAGraph.debug_dump` 在本 ROCm 栈失败（qts06 档案），
  只能以「估算（基于操作结构）」表述。
- **GPU Kernel Count 直接测量**：≈7,700/frame 为 op-instance 结构估算；若 GPU activity trace
  可得则用直接值，否则保持估算口径。

## 6. 禁改清单（PUB 纪律）

- 不覆盖 `research/QTT-GRAPH-1.1-S/`、`research/QTT-GRAPH-1.0/`、`research/QTT-GRAPH-1.1/` 任何文件。
- 所有新增实验/素材只写入 `education/qwen3-tts-hip-graph/`（worktree `QTT-PUB`）。
- 不重跑正式五进程矩阵；不改动 2.9536×/60/60 已封存结论。
- 历史 WAV 引用走原 checkout 绝对路径 + SHA256 验证，发布到 Git 的仅是哈希验证通过的代表性子集。
