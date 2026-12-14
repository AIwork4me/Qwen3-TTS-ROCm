# Qwen3-TTS × HIP Graph — 出版级科研素材包（QTT-GRAPH-1.1-PUB）

面向技术文章《如何利用 HIP Graph 实现 Qwen3-TTS 约 3 倍严格无损加速》的完整素材：
真实科研数据、真实 CPU Profiling、真实代码、真实音频、严格逐位一致性证据、27 张出版级
图表及动画数据。文章作者**不需要阅读科研过程文档**即可取用全部素材——从
[ARTICLE_EVIDENCE_GUIDE_CN.md](ARTICLE_EVIDENCE_GUIDE_CN.md) 开始。

平台：AMD Radeon RX 7900 XTX（gfx1100）· Windows Native ROCm · torch 2.12.0+rocm7.14.1。
基线：远端 main `a735a3b`（PR #6 已合并的封存科研成果）；本素材包为独立 `education/`
目录，不改动任何已封存证据，无新增性能优化声明。

## 一分钟结论

| 场景 | 官方 PyTorch | F4 HIP Graph | 配对加速 | 实时倍率（官方→Graph） | 逐位一致 |
|---|---:|---:|---:|---|---|
| VoiceDesign Short | 24.850 s | 8.260 s | **2.958×** | 0.664→1.975 | 15/15 |
| VoiceDesign Technical | 29.671 s | 9.894 s | **2.949×** | 0.658→1.980 | 15/15 |
| Base ICL Short | 25.638 s | 8.701 s | **2.922×** | 0.676→1.972 | 15/15 |
| Base ICL Technical | 61.839 s | 21.422 s | **2.895×** | 0.673→1.957（warm 口径） | 15/15（含 5 冷） |

主场景几何平均 **2.9536×（约 3×）**；60/60 对 codec tokens + 原生 PCM 逐位一致。
**口径区分（勿混用）**：A 正式 vd_short = 24.850 s → 8.260 s（配对中位 2.958×）；
B 本轮单次演示 = 16.852 s → 8.653 s（1.9475×，未受控会话，仅证明逐位复现，不做归因）；
C 正式主场景几何平均 = 2.9536×。
机制：StaticCache+设备端掩码 ≈1.2×；其余 ≈2.55× 来自 HIP Graph 消除每帧数千次小算子的
host 逐个提交开销。本轮真实 CPU trace 直接测得（新口径，P00 修订）：官方每帧 ≈30,115 次
aten 算子调用事件 → F4 每帧 ≈227 次 + **实际 1 次 Graph Replay**（带时长 X 记录 + runtime
计数器 217/代 双重印证）。注意：trace 中的 cpu_to_cuda 事件是 kineto flow-start 关联记录
（含 as_strided/view 等纯 host 元数据算子），**不等于 HIP kernel launch API 次数**；
本栈未取得 HIP runtime API trace，也不存在 GPU kernel 时间线。

## 目录导览

| 路径 | 内容 |
|---|---|
| `ARTICLE_EVIDENCE_GUIDE_CN.md` | **按文章章节组织的证据地图（作者从这里开始）** |
| `CLAIM_EVIDENCE_MATRIX.csv` | C01–C16 每条结论 → 数值/证据类型/原始文件/图表/限制 |
| `FIGURE_MANIFEST.json` | 27 张图：证据类别、来源、字幕、限制、文件 |
| `figures/article/*.png|svg` | 全部图表（约 1900px 宽，中文字体已嵌入渲染）；核心图另有 `figures/landscape`（16:9）与 `figures/portrait`（9:16） |
| `data/` | 全部原始数据表（CSV/JSON，含来源与口径字段） |
| `profiling/` | `PROFILER_CAPABILITY_REPORT.md`、真实 trace（`raw/*.json.gz`，可导入 Perfetto）、提取结果（`extracted/`）、逐帧分解、运行日志 |
| `audio/` | 官方/Graph 演示 WAV（逐字节一致）+ 输入描述 + 生成记录 + 生产 API 演示 |
| `arrays/` | 真实 codec tokens / 原生 PCM 数组（原生 dtype/int64/float32） |
| `code/` | 源码片段（带行号）、两个实机验证过的可运行示例、官方/Graph 调用示例、源码地图 |
| `animation/` | 视频动画数据（实测字段全部带 provenance 信封） |
| `scripts/` | 全部提取/绘图/验证脚本（`REPRODUCE.md` 有完整命令） |
| `ENVIRONMENT.md` / `REPRODUCE.md` / `ACCEPTANCE_MATRIX.md` | 平台指纹 / 复现方法 / 验收矩阵 |

## 证据类别（四类不得混用）

- **MEASURED_TRACE**：真实 profiler 数据/真实运行产物（fig06–09、19–21、trace 文件、音频、数组）
- **DERIVED_FROM_MEASUREMENTS**：由真实数据生成的统计图（fig01–03、10、15–18、22–24、26）
- **MECHANISM_SCHEMATIC**：按真实源码绘制的示意图（fig04、05、11–14，明确标注非 Profiler 截图）
- **THEORETICAL_PROJECTION**：实测数字+明确公式的推算（fig25 盈亏平衡）

## 已知限制（正文必须带）

1. "约 3×"须附完整表；CI95 上界最高 3.04×，**不得**表述"统计证明 ≥3×"。
2. 基线 = 当前 Windows ROCm 环境可运行的官方 SDPA MATH（官方默认 fused SDPA 本平台无法运行）。
3. 60/60 是**已测样本**上的逐位一致，不是对所有输入的数学证明。
4. GPU kernel 时间线在本 Windows ROCm 栈不可用（Kineto HIP activity 不支持，探针记录在
   `PROFILER_CAPABILITY_REPORT.md`）；不存在 HIP runtime API trace；trace 中的 cpu_to_cuda
   为 flow-start 关联记录而非 launch API 调用；GPU kernel 计数（≈7,700/帧，历史估算口径）
   无法直接核验，也不能凭 CPU trace 证明"kernel 数量完全不变"；图节点数不可导出
  （debug_dump 失败已记录）。fig06/07 为逐帧事件统计图，fig28/29 为真实 ts/dur CPU
   事件时间轴（插桩含 ~6× 开销，仅用于结构展示，不得用于时长/加速结论）。
5. F4 已验证范围：自然 EOS 至 KV≈900、固定长度探针 KV=1952；KV≈3300+ 非逐位一致（已排除）；
   `exact_max_cap=2048` 是运行时限制；超限回退官方重跑仍逐位一致。长文本精确加速用 F2（2.047×）。
6. 历史混合进程口径 3.13×–3.40× 仅作次要数据；Radeon 8060S（gfx1151）结果由独立 Mission 提供。

## 复现

见 [REPRODUCE.md](REPRODUCE.md)。全部脚本只读 `research/**`，只写本目录。
