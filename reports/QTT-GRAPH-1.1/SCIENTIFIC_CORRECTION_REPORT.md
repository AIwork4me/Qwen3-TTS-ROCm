# QGC02 — Scientific Correction Report

生成：2026-12-13。重算脚本：`research/QTT-GRAPH-1.1/recompute_stats.py`；输入：**仅** QGC01 资格门禁通过的 121 条正式记录（`reports/QTT-GRAPH-1.1/FORMAL_DATASET_MANIFEST.json`）。输出：`research/QTT-GRAPH-1.0/benchmark/h2h_summary_v2.json` / `.md`。

**口径（先于结果冻结）**：主加速统计 = 配对中位数（每对 = 同 模型/场景/seed/进程 的 B1 与候选记录，B1 wall / 候选 wall，对配对取中位数），CI95 = 对配对做 4000 次自助法（seed 0）；同时保留 R1 的中位数比（ratio-of-medians）以便对照。ms/帧 = wall / **生成帧**（Base ICL 的记录帧数含参考音重建帧，生成帧由音频时长换算）。realtime = audio/wall；RTF = wall/audio。

---

## 1. Base ICL 加速倍率矛盾（3.20× vs 3.26×）— 已裁定

| 位置 | 原值 | 重算值（正式数据集） |
|---|---|---|
| MISSION_STATE.json r8_progress / EXPERIMENT_LEDGER R8-H2H-001 notes | "3.48x/**3.20x** Base" | **base_tech F4 = 3.271× [3.1843, 3.3349]（配对）/ 3.26（中位数比）**；base_short F4 = 3.402× [3.2393, 3.728] / 3.476 |

根因：3.20 是 **p1 单进程** 的中位数比（66.9965/20.913 = 3.204），写入了账本叙述；正式汇总用全部进程（68.28/20.9475 = 3.26）。**裁定：以全正式数据集为准 —— base_tech F4 = 3.26×（中位数比）/ 3.271×（配对中位）；"3.20×" 废弃。** 账本为不可变原始记录，不回改；以本报告为准。MISSION_STATE 已同步修正。

## 2. B1/B2 基线标签错误 — 已修复

`fill_report.py` 的 `ZN.get(backend)` 优先于注意力判别，导致 §13.1 中来自 `h2h_*_eager_p0.json` 的 **B2（transformers eager）** 行被标成「B1 官方 (sdpa+MATH)」（n=2/n=3、加速 0.74–0.85× 的行全部是 B2）。重算表按 (backend, attn) 规范身份统一标注（B0/B1/B2/F2/F3/F4/F5/CTRL-lean），REPORT_R1 §13.1 已重生成。quality_report.json 的 key 本来就正确。

## 3. 盲听页面样本数量（91 对 / 86 对 / 实际）— 已核定

当前 `artifacts/QTT-GRAPH-1.0/listening/ab_key.json` = **44 对（42 逐位相同 + 2 非逐位一致）**。历史 91/86 对无 manifest 依据（91 = 含冒烟样本的旧页面；86 = 移除部分后的中间态），两个数字均废弃。QGC06 将以 LISTENING_MANIFEST.json 重建最终最小听审集，届时以该 manifest 为唯一口径。正式 A/B 对数、逐位相同对数、需人工听审对数以 manifest 为准（当前：候选 42 对逐位相同 → 无需听审；非精确 2 对 vd_long + 少量 Tier S 抽检）。

## 4. 冷捕获成本 — 已按事件重提

R1 报告「冷启动捕获一次约 337 ms」实为 **vd_long 进程 cap-1024 桶的单次样本**（336.7 ms）。真实分布（捕获事件逐条列出，见 `h2h_summary_v2.md`）：

| 捕获对象 | 实测范围（ms） | 样本 |
|---|---|---|
| predictor 单图 | 201–233 | 每进程 1 次（p0/p1 × vd/base + long + warmup） |
| talker 步图 cap512（exact） | 127–382（talker_graph 专用 127–130；融合路径 279–382） | 每进程每桶 1 次 |
| cap1024 | 285–354 | |
| cap2048 | 281 | long 进程 |
| cap4096 | 287 | long 进程（Tier B 边界路径） |

约 200–380 ms/桶/进程；**不得以单一数字泛化**。正式计时中捕获发生在 warmup（不属于正式样本）或该后端首条正式记录（captured_this_run_ms 已逐条记录）。

## 5. 统一性能与时间口径 — 已修正

- **帧数口径（本次审计新发现的缺陷）**：Base ICL 记录的 `frames` **包含参考音重建帧**（本参考音 ≈217 帧：427 记录帧 = 217 prompt + 210 生成 = 16.8 s 音频 ✓）。R1 §13.1 的 base ms/帧用混合分母（wall/427），**低估每生成帧成本约 2 倍**（B1 base_short 68.71 → 正确 133.68 ms/生成帧）。加速倍率（wall 比）不受影响。v2 表已统一为生成帧口径并附 `generated_frames` / `prompt_frames_in_codes`。
- Real-time Speed = audio/gen，RTF = gen/audio，全表统一（与 faster-qwen3-tts 的相反约定已在 MISSION_STATE 声明）。
- Model Load / Reference Encoding（B3：base 进程 `icl_ref_encode_s`）/ Prompt Prefill（warmup 与首帧差异）/ Decode（wall−prefill 近似）与 Codec Decode（`speech_tokenizer.decode` 1 次/生成）各自的口径在 v2 表 + 本报告固定。

## 6. 统计严谨性 — 已修正

- **配对统计**：R1 的加速 = 中位数比 + 对两组独立自助；v2 主口径改为**配对中位 + 配对自助**（配对设计下更合理），中位数比保留为对照列。两者在本数据集上差异 ≤0.14×。
- **vd_long n=1**：标注 RESEARCH_SINGLE_SAMPLE，**不给出 CI、不进入逐位无损宣传**（R1 已如此，v2 表固化该约束并显式标注 "single sample"）。
- **非独立样本**：同进程内 rep 为重复测量；自助 CI 描述的是该混合效应下的抽样不确定性，报告中不解释为独立样本的总体推断（表注声明）。
- 样本数：vd 8(B1)/6(候选)/3(B2)、base 4/4/2，全部来自 manifest 计数（QGC01 门禁保证无冒烟、无重复、无缺失）。

## 7. 逐项修订记录（对 REPORT_R1.md）

| # | REPORT_R1 原文 | 修订后 | 依据 |
|---|---|---|---|
| 1 | §0「F4 …约 3.09× 加速」 | 「F4 …约 3.1×（vd 配对中位 3.128/3.152；中位数比 3.26/3.10）」 | v2 表 |
| 2 | §0「F2 …约 2.24×」 | 「约 2.25×（vd 配对 2.248/2.264；base 2.40/2.33）」 | v2 表 |
| 3 | §0「F5 …约 3.07×」 | 「约 3.13×（vd 配对 3.127/3.154）」 | v2 表 |
| 4 | §0「冷启动捕获一次约 337 ms」 | 「每进程每桶约 0.2–0.4 s（见 v2 捕获成本表）」 | §4 |
| 5 | §13.1 表 B2 行标签「B1 官方 (sdpa+MATH)」 | 「B2 官方（transformers eager）」 | §2 |
| 6 | §13.1 表 base 行 ms/帧（混合分母） | 生成帧口径 + 表注声明 prompt 帧 | §5 |
| 7 | §13.1 表 Tier 列 B1 n=8 行 | 保持 Tier S（参考自身跨进程逐位一致，QGC01 组级核验通过） | manifest |
| 8 | 附录 B L4 盲听页描述 | 标注 44 对（42 相同 + 2 非精确），以 LISTENING_MANIFEST 为准 | §3 |
| 9 | MISSION_STATE r8_progress「3.48x/3.20x Base」 | 「3.40×/3.27×（配对）；3.48×/3.26×（中位数比）」 | §1 |

历史文件不静默篡改：REPORT_R1.md 顶部加入「修订 2」横幅与修订表指针；原始账本 18 条不动；git 历史保留修订前版本。

## 8. 最终可靠数字（gfx1100 正式数据集，唯一口径）

| 模型 | 场景 | B1 gen s | F4 gen s | F4 加速（配对 [CI95]） | F4 加速（中位数比） | F4 实时倍率 | 逐位一致 |
|---|---|---|---|---|---|---|---|
| VoiceDesign | vd_short | 25.971 | 7.966 | **3.128 [3.0534, 3.3575]** | 3.26 | 2.0299× | 6/6 |
| VoiceDesign | vd_tech | 29.568 | 9.536 | **3.152 [3.0229, 3.4061]** | 3.101 | 2.0337× | 6/6 |
| VoiceDesign | vd_long | 306.96 | 114.724 | 2.676（**单样本研究值**） | 2.676 | 1.7266× | 0/1（Tier B） |
| Base ICL | base_short | 29.994 | 8.63 | **3.402 [3.2393, 3.728]** | 3.476 | 2.0395× | 4/4 |
| Base ICL | base_tech | 68.28 | 20.947 | **3.271 [3.1843, 3.3349]** | 3.26 | 2.0035× | 4/4 |

F2（predictor 单图）：vd 2.248/2.264、base 2.399/2.325（配对）；F5（混合）：vd 3.127/3.154、base 3.397/3.271。B2 慢于 B1（0.74–0.85×）。
