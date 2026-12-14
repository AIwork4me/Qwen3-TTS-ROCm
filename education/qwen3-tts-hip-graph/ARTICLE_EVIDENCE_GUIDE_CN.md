# ARTICLE_EVIDENCE_GUIDE_CN.md — 文章证据地图（按文章章节组织）

文章：《如何利用 HIP Graph 实现 Qwen3-TTS 约 3 倍严格无损加速》
平台：AMD Radeon RX 7900 XTX（gfx1100）· Windows Native ROCm · torch 2.12.0+rocm7.14.1
本指南按文章写作顺序组织，作者可直接取用每章的结论、数据、图表与源码位置。
所有倍率的口径与限制见 `CLAIM_EVIDENCE_MATRIX.csv`；四个证据类别
（MEASURED_TRACE / DERIVED_FROM_MEASUREMENTS / MECHANISM_SCHEMATIC / THEORETICAL_PROJECTION）
在 `FIGURE_MANIFEST.json` 中逐图标注，不得互换表述。

---

## 第 1 章 从真实技术视频旁白生成需求谈起

- **核心问题**：本地 TTS 要给技术视频配音：几分钟旁白、含中英混排术语，需要自然音色。
- **可用结论**：F01 冻结工作负载 = 真实中文科技讲解文本 + V1.8.0 发音词典（ROCm→"Rock 'em"）+ V4.0 声音描述（纪录片女声）。
- **素材**：`audio/official_demo.wav`、`audio/hip_graph_demo.wav`（同一文本/描述/seed 101 的官方与 Graph 输出，逐位一致）；`data/model_structure.json`、`profiling/logs/array_export_run.log`（真实运行日志）；示例代码 `code/official_inference_example.py` / `code/hip_graph_inference_example.py`。
- **条件注明**：BF16、batch=1、qwen-tts 0.1.1 默认采样、VoiceDesign 模型。
- **口径区分**：本轮单次演示（16.852 s → 8.653 s，1.9475×）是未受控会话的逐位复现证明，
  只用于展示同一 seed 输出逐字节一致；正式结论只能引用 A 正式口径（24.850→8.260，2.958×）
  与 C 几何平均（2.9536×）；未做受控实验，不得将演示数值差异归因于热状态或进程构成。
- **勿用表述**："媲美商用 TTS"（未做主观评测，任务纪律禁止 MOS/听审）。

## 第 2 章 官方 qwen-tts 包的 PyTorch 原生推理性能

- **核心数据**（预注册五进程正式矩阵，warm 配对中位数）：

| 场景 | 官方耗时 | F4 耗时 | 配对加速 | 实时倍率（官方→Graph） |
|---|---:|---:|---:|---|
| VoiceDesign Short | 24.850 s | 8.260 s | 2.958× | 0.664→1.975 |
| VoiceDesign Technical | 29.671 s | 9.894 s | 2.949× | 0.658→1.980 |
| Base ICL Short | 25.638 s | 8.701 s | 2.922× | 0.676→1.972 |
| Base ICL Technical | 61.839 s | 21.422 s | 2.895× | 0.673→1.957（warm） |

- **图表**：fig01（延迟）、fig02（配对加速+进程聚类 CI95）、fig03（实时倍率）。
- **条件注明**：基线是当前 Windows ROCm 环境可运行的官方 SDPA MATH（官方默认 fused SDPA 在本平台无法运行，r1/r2 平台证据，从不作为对照）；官方基线在轻进程中更快。
- **勿用表述**：不得把历史混合进程口径 3.13×–3.40× 作为主要宣传数字；不得说"统计证明至少 3×"（CI95 上界最高 3.04×）。

## 第 3 章 如何通过 Profiling 定位性能瓶颈

- **核心结论**：一帧 = 16 次模型前向（15 Predictor + 1 Talker，语义追踪 T1/T9 实测）；eager 每帧约 7,700 次小 kernel，每 kernel host 提交约 5–6 µs（微基准）。
- **本轮新增直接测量**（P00 修订口径）：真实 CPU trace 中官方路径每帧 **≈30,115 次 aten 算子
  调用事件**（Fig 06）；F4 每帧 **≈227 次算子事件 + 实际 1 次 Graph Replay**（Fig 07；带时长
  X 记录与 runtime 计数器 217/代 双重印证）；F1↔F4 同计算路径 ≈29,453 → ≈227 次对照（Fig 08）；
  Predictor 占帧时间约 76–80%（Fig 09）；真实 ts/dur 事件时间轴 Fig 28（官方）/Fig 29（F4）。
  注意：trace 中不存在 HIP runtime API 事件；cpu_to_cuda 是 kineto flow-start 关联记录
  （含 as_strided/view 等纯 host 元数据算子），不等于 kernel launch API 次数。
- **图表**：fig04（帧结构示意）、fig05（单步算子展开示意）、fig06–09（真实 trace 统计）。
- **条件注明（重要）**：本栈 Kineto HIP activity 不可用（`PROFILER_CAPABILITY_REPORT.md`），
  不存在 GPU kernel 时间线，也不存在 HIP runtime API trace；『约 7,700 kernel/帧』保持历史
  **估算口径**且无法用 CPU trace 核验；CPU trace 能证明的是 host 侧算子调用次数的量级差异。
- **勿用表述**：不要把 fig06/07 称为 Timeline（它们是逐帧事件统计图；真实时间轴是 fig28/29）；
  不要把 cpu_to_cuda flow 事件说成 launch API 调用；不要把 ~5 µs/算子称为『纯 CPU Launch 成本』
 （含同步与测量边界）；不得宣称 GPU kernel 数量不变已被证明（无法直接测量）。

## 第 4 章 HIP Graph 加速原理

- **核心结论**：CUDA/HIP Graph 把固定形状计算序列录制成图，一次 replay 一次 host 提交；Qwen3-TTS decode 每帧形状固定 → 天然适合。
- **素材**：fig07（F4 每帧事件统计）+ fig28/fig29（真实 ts/dur CPU 事件时间轴：官方连续稠密
  事件墙 vs F4 每帧一次事件簇 + 单次 replay 块）；`code/minimal_hip_graph_demo.py`
 （RX 7900 XTX 实机可运行教学示例）；`code/code_snippets.md` S4（capture_graph 源码，fork_rng
  RNG 保护）。
- **勿用表述**：不要说"数千 kernel 自动融合成一个 kernel"——kernel 数量不变，减少的是 host 逐个提交的调度开销。

## 第 5 章 StaticCache、Predictor Graph、Full HIP Graph 的具体实现

- **源码地图**（`code/code_snippets.md` + `code/source_reference_map.json`，行号对应封存 commit）：
  - S1 StaticCache 预分配（`qtt/core.py:308-313`）
  - S2 设备端 4D 掩码（`qtt/core.py:353`；H2D 问题记录于模块 docstring `13-17`）
  - S3 Predictor 15 步官方循环进图（`qtt/core.py:222-245`）
  - S4 捕获（`qtt/core.py:108-132`）
  - S5 每帧主回放（`qtt/core.py:731-758`）
  - S6 安装/卸载与生产入口（`runtime/qtt_runtime/select.py graph_backend`）
- **图表**：fig11–fig14（机制示意，MECHANISM_SCHEMATIC）。
- **条件注明**：示意图非 Profiler 截图；教学简化处已标注。

## 第 6 章 每项优化的独立贡献（消融）

- **数据**（同一消融矩阵、配对中位、全部逐位一致）：
  B1→F0 ≈1.00×（官方嵌套循环不是瓶颈）；F0→F1（StaticCache+设备端掩码）1.17–1.21×；
  F1→F4（同计算路径加图）≈2.55–2.60×；F2（仅 Predictor 进图）2.19–2.21×；
  F3（仅 Talker 进图）1.17–1.19×；F5 ≈F4（调度策略）。
- **图表**：fig15（完整阶梯）、fig16（每帧耗时 121→40 ms）、fig17（F1 科学控制组+F4/F1 分解）、fig18（F2 vs F3）。
- **条件注明**：消融 F4≈3.04×（单进程）与正式 2.9536×（五进程）口径不同，正文同时给出；不得跨实验相乘倍率。

## 第 7 章 如何证明严格逐位无损

- **核心证据链**：① 60/60 正式对（4 场景 × 5 独立进程 × 3 seed）：codec tokens SHA256、原生 PCM SHA256、帧数、采样率全一致（fig22；❄冷记录计入正确性）；② 官方基线跨进程同 seed 哈希一致；③ F1↔F4 逐位一致 → 计算未变仅执行机制不同；④ RNG 流经捕获/回退逐位一致（qts02）；⑤ 超限回退官方重跑仍逐位一致。
- **素材**：fig19（Codec Token 矩阵）、fig20（PCM 波形叠加）、fig21（PCM 差分=零线）、`arrays/*.npy`（原生 dtype 数组）、`audio/representative_pair_manifest.json`（含字节级比较字段）。
- **表述边界**：60/60 是**已测样本**上的逐位一致，不是对所有可能输入的数学证明——正文必须带此句。

## 第 8 章 RX 7900 XTX 实际验证结果

- 见第 2 章表 + fig01–03；主场景几何平均 **2.9536×**，表述为"约 3×"须附完整表。
- 消融/正式两口径并列；历史 3.13–3.40× 仅作次要口径（附进程构成说明）。

## 第 9 章 长文本、冷捕获成本及适用边界

- **冷捕获**：正式 cap512 捕获 335.8–421.1 ms/进程（warmup 内，不入正式统计）；微基准 376.7 ms；盈亏平衡 ≈8–10 帧（≈1 秒音频，fig25，THEORETICAL_PROJECTION 公式=捕获成本/每帧节省）。
- **内存**：cap512 融合图池 ≈976 MB；≈3.2 MB/缓存位（fig24）。
- **长文本**：F2 长文本 2.047× 逐位一致（KV≈3320，fig26）；F4 已验证自然 EOS 至 KV≈900、固定长度探针 KV=1952；KV≈3300+ F4 非逐位一致（已排除）；`exact_max_cap=2048` 是运行时限制；超限回退官方重跑 RNG 恢复后逐位一致（fig27）。
- **表述红线**：1952 与 ~3300 之间边界位置未钉死，不做内插；不宣称"2048 内全部已证明"。

## 第 10 章 科研结论及开发者复现方法

- **结论表述模板**（可直接引用）：
  > 在 Windows Native ROCm（RX 7900 XTX, gfx1100, 24 GB）上，对官方 Qwen3-TTS 12Hz-1.7B
  > （官方权重、BF16、官方 PyTorch 算子与官方采样语义完全不变），把官方每帧计算序列整体
  > 捕获为 HIP Graph 并逐帧回放，在预注册五进程正式实验中 60/60 条图路径记录与官方基线
  > 逐位一致，端到端配对中位加速 2.89×–2.96×（主场景几何平均 2.9536×，约 3×）。机制归因：
  > StaticCache+设备端掩码 ≈1.2×，其余 ≈2.55× 来自 HIP Graph 回放消除每帧数千次小 kernel
  > 的 host 提交开销（GPU kernel 数量不减少）。
- **复现**：`REPRODUCE.md` 全部命令；最小示例 `code/minimal_hip_graph_demo.py`；生产 API `code/qwen3_tts_graph_demo.py`（`qtt_runtime.graph_backend`，平台门控+安全回退内置）。
- **适用范围**：结论限定冻结平台指纹/模型快照/F01 资产/checkpoint 默认采样/batch=1；其它硬件（含 Radeon 8060S/gfx1151）由独立验证提供，本文不代述。

---

## 全文表述纪律（来自封存 FINAL02 规则，逐条适用）

1. "约 3×" 须附完整正式表；禁 "统计证明 ≥3×"。
2. 基线 = 当前 Windows ROCm 环境中的官方 SDPA MATH。
3. 不修改官方权重/BF16/采样语义；保留 PyTorch 原生算子。
4. HIP Graph 减少的是 host 重复提交与调度开销；不说"kernel 融合"、不宣称 kernel 数减少。
5. 未经直接测量的量（GPU kernel 计数、图节点数）标注估算/不可用（本栈 debug_dump 失败已记录）。
6. ~5 µs/算子微基准不无条件定义为纯 CPU Launch 成本。
7. 60/60 仅代表已验证样本。
8. 主性能口径 = 配对中位数 + 进程聚类 CI（中位数比 ≠ 配对加速中位，两种统计量不得混用）。
9. 历史 3.13–3.40× 不作为主宣传数据。
10. Profiling 插桩耗时不得作为端到端性能证据。
11. 避免模板化夸张表达（"不是…而是…"、"真正的"、"重新定义"、"颠覆"）。
