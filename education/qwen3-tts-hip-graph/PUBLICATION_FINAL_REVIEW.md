# PUBLICATION_FINAL_REVIEW.md — QTT-GRAPH-1.1-PUB-FINAL（最终严谨性审阅）

审阅时间：2026-12-14。范围：仅对已发布素材（PR #7）做科研出版严谨性审阅与修复。
不开展新性能研究、未重跑正式 GPU 性能矩阵、未改动 PR #6 封存成果。

## 1. Host-to-GPU 事件准确统计（P00）

对 `profiling/raw/*.json.gz` 的直接重解析（每 trace 只存在两类记录）：

| 记录类型 | 结构 | 语义 |
|---|---|---|
| `(cat 缺省, ph 'X')` | 完整事件，含 dur | aten 算子调用 + record_function 标注 |
| `(cat 'cpu_to_cuda', ph 's')` | flow-start，唯一 flow id | kineto host→device 关联记录 |

**结论：不存在 HIP Runtime API Trace**（无任何 launch API 事件）。cpu_to_cuda 关联记录
的名称包含 as_strided/view/empty_strided 等纯 host 元数据算子（~97% 的 aten 算子都会产生
一条 flow-start），因此**不得**称为“实际 HIP Kernel Launch API 调用”。

稳定 decode 窗口（帧 30–39）逐帧统计（完整可确定窗口，9 帧，中位数）：

| 后端 | aten 算子事件/帧 | flow-start 事件/帧 | 实际 replay/帧 |
|---|---:|---:|---:|
| B1 official | **30,115** | 29,129 | 0 |
| F1 static_eager | 29,453 | 28,968 | 0 |
| F2 pred_graph | 8,633 | 8,415 | **1** |
| F4 full_graph | **227** | 223 | **1** |

字段定义（`profiling/extracted/trace_taxonomies.json` schema 2.0）：
`host_to_device_flow_event_count`（= `flow_start_count` = `unique_flow_count`，flow id 全唯一）、
`aten_operator_event_count`、`graph_replay_annotation_count`（20 条原始记录）、
`actual_graph_replay_count`（带时长 X 记录数）。

**历史值核验（29,140/28,962/8,421/223）**：v1 口径把全部 cpu_to_cuda 记录（含标注命名 flow）
计入并误称 launch API；按严格口径重统计后主指标改为 aten 算子事件数（上表）。旧值保留于
`trace_taxonomies.json → legacy_values_v1`，差异原因已注明（窗口集合 10→9 + 含标注 flow +
命名纠正）。**未为保持宣传数字而修改统计方法。**

## 2. 每帧 Replay 次数（P01）

- 原始语义：每次 replay 产生 **1 条带时长 'X' 记录**（3.3–3.8 ms CPU 提交墙钟）+ 1 条同 ts
  flow 记录。v1 的“2.0 次/帧”是两类记录混计，已在**提取层**修正（非图表层除 2）。
- 窗口内实际 replay = 10（= 窗口帧数）；整个生成 = **217 次（runtime 计数器）= 217 帧**。
- 最后一段窗口：结束时间为相邻帧间隔推算 → 已从逐帧统计中排除，保留
  `last_frame_window` 敏感性检查行（计入后中位数不变：30,115/29,453/8,633/227）。

## 3. 正式与演示性能口径（P04）

| 口径 | 数值 | 用途 |
|---|---|---|
| A 正式 vd_short | 24.850 s → 8.260 s，配对中位 **2.958×** | 文章正式结论 |
| B 本轮单次演示 | 16.852 s → 8.653 s，**1.9475×** | 仅证明同 seed 逐位复现；未受控，**不做任何归因** |
| C VoiceDesign 主场景几何平均 | **2.9536×** | “约 3×”表述依据 |

实时倍率按场景实际值（`data/realtime_speed.csv`，warm 口径，base_tech 另附全部记录列）：
官方 0.658/0.664/0.676/0.673 → Graph 1.980/1.975/1.972/1.957（vd_tech/vd_short/base_short/base_tech）。

## 4. 原生 PCM 与音频核验（P03）

codec tokens **217×16**（int64）· 原生 PCM **416,640 采样**（=217×1920，float32）·
**24,000 Hz** · **17.36 s** · token mismatch **0** · PCM element mismatch **0** · byte mismatch **0** ·
官方/Graph 的 PCM SHA256 与 WAV SHA256 各自相同，且 WAV 哈希 = 历史 q0 正式记录
（`a31d33dd…`）。**上一轮汇报中 “166,320 samples” 为汇报文字错误；已检查全部发布文件
（图表、音频说明、animation_data.json），无此错误，未重新生成任何音频。**

## 5. 声明修订落实（P05，10 条）

① GPU Kernel Timeline 未取得；② cpu_to_cuda flow 事件 ≠ HIP kernel launch API 次数；
③ ≈7,700 kernel/帧为历史估算且无法用 CPU trace 核验；④ Graph Node Count 不可直接取得；
⑤ 每帧实际 1 次 replay 由真实 runtime 计数器 + trace 双证；⑥ F1/F4 消融支持 Graph 执行方式
带来显著收益（同计算路径对照）；⑦ 不能凭现有 CPU trace 证明 GPU kernel 数量完全不变；
⑧ 不能将全部收益定量归因于纯 host launch 开销；⑨ 正式结论保持 2.9536×、60/60 逐位一致；
⑩ PUB04 拆分：CPU Profiling 子项 **PASS**，GPU Timeline 子项 **BLOCKED**（本栈不支持）。
已同步：README / 证据指南 / 声明矩阵 / 能力报告 / FIGURE_MANIFEST（随脚本重生成）/
验收矩阵 / animation_data.json / PR 正文 / fig03·fig14 文案。

## 6. 最终文章引用表

| # | 推荐文章结论 | 实际数据 | 图表 | 原始证据 | 必须注明的限制 |
|---|---|---|---|---|---|
| 1 | 官方基线性能 | 24.850/29.671/25.638/61.839 s（warm 配对中位） | fig01 | formal_11S_summary.json | 基线=本平台可运行的官方 SDPA MATH |
| 2 | 约 3× 加速 | 2.9536× 几何平均；2.895–2.958× | fig02 | final01_reconstruction.json | 不得称“统计证明≥3×”（CI 上界 3.044） |
| 3 | 进入实时区间 | 官方 0.658–0.676× → Graph 1.957–1.980× | fig03 | realtime_speed.csv | 换算标注 Projected；base_tech 为 warm 口径 |
| 4 | 一帧=16 次模型前向 | 15 predictor + 1 talker（trace 实证） | fig04 | codec_frame_execution.json | 语义追踪，非 GPU kernel 级 |
| 5 | 每帧海量小算子 | 官方 ≈30,115 次 aten 算子事件/帧；≈7,700 kernel/帧为历史估算 | fig06/fig28 | trace_taxonomies.json | flow 事件≠launch API；kernel 数不可核验 |
| 6 | Graph 每帧一次提交 | F4 ≈227 次算子事件 + 实际 1 次 replay/帧（3.3–3.8 ms CPU 提交） | fig07/fig29 | per_frame_launches.csv | replay≠kernel 减少；结构展示不证时长 |
| 7 | 同计算路径对照 | F1 ≈29,453 vs F4 ≈227 算子事件/帧；F4/F1 ≈2.55–2.60× | fig08/fig17 | qts01_ablation_*.json | 统计对照图非截图；比值不跨实验相乘 |
| 8 | 消融阶梯 | F0 1.0×→F1 1.17–1.21×→F4 2.89–3.05×（消融/正式分列） | fig15/16/18 | ablation_summary.csv | 消融 3.04× 与正式 2.9536× 口径不同 |
| 9 | 严格逐位一致 | 60/60 对（含 5 冷❄）；PCM 416,640 采样零差异 | fig19–22 | bit_exact_formal_matrix.json + pcm_difference.json | 仅代表已测样本 |
| 10 | 冷捕获与边界 | 捕获 335.8–421.1 ms（warmup 内）；盈亏平衡 ≈8–10 帧；KV 已验证范围 | fig23–27 | graph_cost.json + qts04_* | 1952↔3300 区间未钉死；F2 长文本另列 |

## 7. 交付清单（P06）

- 原始 trace 独立重解析 ✅（v3 提取层，schema 2.0）
- 受影响图表重渲染 ✅（fig01–29 全部重生成；fig06/07/08 新数据源+新类别；新增 fig28/29）
- 源数据与图表逐项核验 ✅（validate_assets.py 扩展断言：30,115/227、replay 1/帧、416,640、
  217×16、flow id 唯一、no_hip_runtime_api_trace）
- NPY 与 WAV 逐字节验证 ✅（§4）
- FIGURE_MANIFEST / SHA256SUMS ✅（29 图 / 164 文件重登记）
- 远端哈希核验 ✅（见 PR 评论/最终汇报；git-blob 抽查 remote==local）
- 插桩时间轴不用于证明加速倍率 ✅（fig28/29 注记）
