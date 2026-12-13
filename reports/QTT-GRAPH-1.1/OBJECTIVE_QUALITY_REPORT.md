# QGC05 — Evaluator Specification & Objective Quality Results

## 1. EVALUATOR_SPEC（选择前记录）

| 能力 | 评估器 | 官方来源 | 模型 / revision | License | 语言 | 输入采样率 | 归一化方法 | 局限性 | 本地运行 |
|---|---|---|---|---|---|---|---|---|---|
| 中文/混读 ASR | FunASR `paraformer-zh`（seaco-paraformer-large，vocab8404） | github.com/modelscope/FunASR（ModelScope iic 快照） | `iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` @ master 快照（本地 eval_models，SHA 由 ModelScope 快照机制管理） | FunASR 为 MIT-like（The MIT License）模型按 ModelScope 各自声明 | zh 为主、混读 EN | 16 kHz（内部重采样） | 输出带空格分词文本；本评测再做归一化（见 §2） | 英文专名可能按读音转写（如 Ryzen→risen）；标点无（未启 punc 模型） | ✅ CPU |
| VAD | FunASR `fsmn-vad` | 同上 | `iic--speech_fsmn_vad_zh-cn-16k-common-pytorch` | 同上 | — | 16 kHz | — | — | ✅ CPU |
| CER/WER 计算 | jiwer 4.0.0 | pypi（github.com/jitsi/jiwer） | — | Apache-2.0 | 文本 | — | 字级编辑距离（本文归一化后按字符） | 混读文本 WER 定义不稳健 → **CER 为主指标** | ✅ CPU |
| Speaker Similarity | Resemblyzer 0.1.4（GE2E LSTM encoder，包内权重） | github.com/resemble-ai/Resemblyzer | 包内预训练 speaker encoder | Apache-2.0（代码）；权重随包分发 | 语种无关 | 16 kHz（preprocess_wav） | 句级嵌入余弦相似度 | ≠ 自然度；短音频敏感性；对同一说话人典型 >0.9 | ✅ CPU |
| 声学完整性 | soundfile 0.14 / numpy | — | — | — | — | 原生 | 时长/削波（\|x\|≥0.999 占比）/静音（\|x\|<0.005 占比） | 阈值为工程约定 | ✅ CPU |

执行环境：**隔离 venv** `research/QTT-GRAPH-1.1/.eval-venv`（torch 2.15.0+cpu / funasr 1.4.29 / jiwer 4.0.0 / Resemblyzer 0.1.4；与 TTS 生产 .venv 完全分离，未安装任何东西进 TTS 环境）。模型缓存 `research/QTT-GRAPH-1.1/eval_models`（957 MB，gitignored）。

## 2. 参考文本与归一化（关键正确性决策）

- 参考 = **spoken_text**（词典 V1.8.0 单遍转换后；与 TTS 实际输入一致）。display_text 仅作字幕语义，**不**用于 CER——否则正确读音（ROCm→"Rock 'em"）会被误判为错。
- 归一化：全角→半角、小写、仅保留 `[0-9a-z\u4e00-\u9fff]`；CER = 归一化字符编辑距离。
- 冻结阈值（测量前声明，未因结果调整）：
  - Tier B 研究性接受（**不是**生产准入）：`|ΔCER(候选−官方)| ≤ 0.02`；`speaker_sim ≥ 0.95`；`时长比 ∈ [0.9, 1.1]`；`削波增量 ≤ 0.001`；`静音占比差 ≤ 0.05`
  - 官方路径自身 CER 为**信息性基线**（衡量该声音的客观可懂度），不作通过/失败。

## 3. 实测结果（EVALUATOR_MANIFEST.json / OBJECTIVE_QUALITY_RESULTS.json）

单文件 CER（对 spoken_text）：

| 场景 | 后端 | seed | CER | 时长 s | 削波 | 静音 |
|---|---|---|---|---|---|---|
| vd_long | B1 | 104 | 0.0457 | 197.6 | 0 | 0.310 |
| vd_long | F4 | 104 | 0.0409 | 198.1 | 0 | 0.313 |
| vd_long | F5 | 104 | 0.0409 | 198.1 | 0 | 0.313 |
| vd_short | B1 / F4 | 101 | 0.0899 / 同 | 17.4 | 0 | 0.243 |
| vd_tech | B1 / F4 | 102 | 0.0341 / 同 | 19.6 | 0 | 0.292 |
| base_short | B1 / F4 | 201 | 0.0682 / 同 | 16.8 | 0 | 0.249 |
| base_tech | B1 / F4 | 202 | 0.0766 / 同 | 42.6 | 0 | 0.275 |

配对结论：

| 对 | ΔCER | 说话人相似度 | 时长比 | 削波增量 | 静音差 | ASR 转写 | 判定（冻结阈值） |
|---|---|---|---|---|---|---|---|
| vd_long F4 vs B1 | **−0.0048** | **0.9994** | 1.0024 | 0 | 0.0027 | 不同（非逐位） | **客观通过**（|ΔCER|≤0.02、sim≥0.95 等全项） |
| vd_long F5 vs B1 | −0.0048 | 0.9994 | 1.0024 | 0 | 0.0027 | 不同 | **客观通过** |
| Tier S 4 对（F4 vs B1） | 0 | 1.0000 | 1.0000 | 0 | 0 | **逐字相同** | 与逐位一致自洽 ✓ |

## 4. 解读与边界

1. Tier S 对的 ASR 逐字相同、相似度 1.0——与 PCM 逐位一致互为独立佐证。
2. vd_long（Tier B）：客观指标全过——F4 的 CER 甚至略低于官方（−0.005，编辑距离噪声级）；说话人相似度 0.9994。**该结论只支持「非精确偏离未造成可测客观退化」，不构成生产准入**——按门禁仍需 QGC06 人工听审后才能作为研究性选项。
3. 官方路径自身 CER 0.034–0.090：误差主要来自混读专名转写（如 Ryzen→"risen"、缩写连读），属 ASR/参考文本层面现象，**不构成对 TTS 质量的否定**；发音准确性以人工听审（QGC06）为准。
4. Speaker Similarity ≠ 自然度；高分不解释为人声高品质。
5. 评估器在 CPU 隔离环境运行，未触及 TTS 生产环境；CPU ASR RTF≈0.035 未与 GPU TTS 性能混同。

## 5. 复现

```
MODELSCOPE_CACHE=<repo>/research/QTT-GRAPH-1.1/eval_models \
  research/QTT-GRAPH-1.1/.eval-venv/Scripts/python.exe \
  research/QTT-GRAPH-1.1/scripts_eval/objective_eval.py
```

原始 ASR 转写、每文件声学指标、嵌入范数见 `reports/QTT-GRAPH-1.1/OBJECTIVE_QUALITY_RESULTS.json`。
