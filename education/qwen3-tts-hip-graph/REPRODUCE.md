# REPRODUCE.md — 素材复现方法

所有脚本在仓库根目录（worktree `QTT-PUB`）的 Git Bash 中运行，模型目录通过环境变量指向
已冻结的模型快照（worktree 不复制权重）：

```bash
export QWEN3_TTS_ROCM_MODELS_DIR="/c/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/models"
PY="/c/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/.venv/Scripts/python.exe"
```

## 数据提取（无需 GPU）

```bash
$PY -I education/qwen3-tts-hip-graph/scripts/export_evidence.py      # data/ 全部 CSV/JSON
$PY -I education/qwen3-tts-hip-graph/scripts/export_structure.py     # 模型结构/帧执行 JSON
```

来源均为封存只读证据（`research/QTT-GRAPH-1.1-S/`、`research/QTT-GRAPH-1.0/`），
脚本不写任何 research/ 路径。

## Profiler 能力探针

```bash
$PY -I education/qwen3-tts-hip-graph/scripts/collect_profiling.py capability
#  → profiling/profiler_environment.json（GPU activity 支持 = False 的直接证据）
```

## PUB04 真机 Profiling（GPU，约 12 分钟单进程会话）

```bash
$PY -I education/qwen3-tts-hip-graph/scripts/collect_profiling.py trace
#  warmup ×3 → phases(B1/F1/F2/F4 自然 EOS) → trace 窗口（帧 30–40）×4 → cap1024 捕获追踪
#  产物：profiling/raw/*_trace.json.gz + profile_frame_breakdown.json
#  逐位完整性：4 个 trace 运行 codes/PCM 哈希 == 正式 q0 seed101 记录（自动校验）
```

## Trace 提取（CPU）

```bash
$PY -I education/qwen3-tts-hip-graph/scripts/analyze_traces.py
#  → profiling/extracted/{profile_event_summary,per_frame_launches}.csv + trace_taxonomies.json
```

## 代表性数组与演示对（GPU）

```bash
$PY -I education/qwen3-tts-hip-graph/scripts/export_arrays.py
#  arrays/*.npy + audio/{official,hip_graph}_demo.wav + audio/representative_pair_manifest.json
#  自动对比正式 q0 哈希 + 字节级比较（codes/PCM）
```

## 图表（CPU）

```bash
$PY -I education/qwen3-tts-hip-graph/scripts/generate_figures.py
#  figures/article/*.png|svg + FIGURE_MANIFEST.json（图 06–09 需 trace 提取先完成）
```

## 两个可运行示例（GPU）

```bash
$PY -I education/qwen3-tts-hip-graph/code/minimal_hip_graph_demo.py    # HIP Graph 教学示例
$PY -I education/qwen3-tts-hip-graph/code/qwen3_tts_graph_demo.py      # 生产 runtime 加速调用
```

## 独立复核逐位一致（无 GPU，仅读 arrays/）

```bash
$PY -I education/qwen3-tts-hip-graph/scripts/compare_bit_exact.py
```

## Windows 进程纪律

所有 GPU 脚本以 `os._exit` / `qtt.hard_exit` 结尾（本平台 HIP graph 工作后解释器退出可能
悬挂数分钟）。若进程残留：先 `Get-CimInstance Win32_Process` 核对 CommandLine 再处理。
