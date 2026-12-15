# QGC05 — Evaluator Specification

## 选择前记录的评估器规格（冻结于测量之前）

| 能力 | 评估器 | 官方来源 | 模型 / revision | License | 语言 | 输入采样率 | 归一化方法 | 局限性 | 本地运行 |
|---|---|---|---|---|---|---|---|---|---|
| 中文/混读 ASR | FunASR `paraformer-zh`（seaco-paraformer-large，vocab8404） | github.com/modelscope/FunASR（ModelScope iic 快照） | `iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` @ master 快照（本地 eval_models，SHA 由 ModelScope 快照机制管理） | FunASR 为 MIT-like（The MIT License）模型按 ModelScope 各自声明 | zh 为主、混读 EN | 16 kHz（内部重采样） | 输出带空格分词文本；本评测再做归一化（见 §2） | 英文专名可能按读音转写（如 Ryzen→risen）；标点无（未启 punc 模型） | ✅ CPU |
| VAD | FunASR `fsmn-vad` | 同上 | `iic--speech_fsmn_vad_zh-cn-16k-common-pytorch` | 同上 | — | 16 kHz | — | — | ✅ CPU |
| CER/WER 计算 | jiwer 4.0.0 | pypi（github.com/jitsi/jiwer） | — | Apache-2.0 | 文本 | — | 字级编辑距离（本文归一化后按字符） | 混读文本 WER 定义不稳健 → **CER 为主指标** | ✅ CPU |
| Speaker Similarity | Resemblyzer 0.1.4（GE2E LSTM encoder，包内权重） | github.com/resemble-ai/Resemblyzer | 包内预训练 speaker encoder | Apache-2.0（代码）；权重随包分发 | 语种无关 | 16 kHz（preprocess_wav） | 句级嵌入余弦相似度 | ≠ 自然度；短音频敏感性；对同一说话人典型 >0.9 | ✅ CPU |
| 声学完整性 | soundfile 0.14 / numpy | — | — | — | — | 原生 | 时长/削波（\|x\|≥0.999 占比）/静音（\|x\|<0.005 占比） | 阈值为工程约定 | ✅ CPU |

执行环境：**隔离 venv** `research/QTT-GRAPH-1.1/.eval-venv`（torch 2.15.0+cpu / funasr 1.4.29 / jiwer 4.0.0 / Resemblyzer 0.1.4；与 TTS 生产 .venv 完全分离，未安装任何东西进 TTS 环境）。模型缓存 `research/QTT-GRAPH-1.1/eval_models`（957 MB，gitignored）。

机器可读清单（版本、pip freeze 哈希、模型快照路径、冻结阈值）见 [EVALUATOR_MANIFEST.json](EVALUATOR_MANIFEST.json)；
实测结果与归一化决策见 [OBJECTIVE_QUALITY_REPORT.md](OBJECTIVE_QUALITY_REPORT.md)。
