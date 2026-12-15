<p align="center"><img src="docs/hero.jpg" alt="Qwen3-TTS on AMD ROCm" width="100%"></p>

# Qwen3-TTS-ROCm

**在 AMD Radeon GPU 上本地生成自然语音、设计新音色并长期复用。**

社区开源项目，提供官方 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 模型的 ROCm 部署、双语声音工作台、原生 Python API 和可复现的性能优化研究。

[![CI](https://github.com/AIwork4me/Qwen3-TTS-ROCm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AIwork4me/Qwen3-TTS-ROCm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[English](README.md) · **简体中文** · [详细使用与历史验收](README_VALIDATION_CN.md)

## 快速开始

Linux（已验证的 gfx1100/gfx1151 ROCm 环境）：

```bash
git clone https://github.com/AIwork4me/Qwen3-TTS-ROCm.git
cd Qwen3-TTS-ROCm
bash scripts/install.sh
bash scripts/download_models.sh tokenizer custom-voice
bash scripts/run_demo.sh
```

打开 **http://localhost:8000**，选择预设说话人，输入文字即可生成音频。入门模型约 5 GB，另需环境与缓存空间；更轻量的选择是 `tokenizer custom-voice-0.6b`（约 3 GB）。

需要设计音色或复用参考声音时：

```bash
bash scripts/download_models.sh voice-design base
```

完整模型约 18 GB，无需首次全部下载。安装脚本要求 Linux AMD 驱动及设备访问权限；未知或不明确的 GPU 架构会明确报错，不盲目安装。

**Windows Native 用户：** 上述脚本不是 Windows 安装程序。请参考 [7900 XTX 研究环境与复现指南](research/QTT-GRAPH-1.1-S/REPRODUCE.md)。当前不宣称具备一键 Windows 安装或普遍可用的加速默认后端。

## 声音工作台

![Voice Design](docs/img/demo-voicedesign.png)

| 需求 | 功能 |
|---|---|
| 使用预设说话人 | CustomVoice 0.6B / 1.7B |
| 自然语言设计音色 | VoiceDesign 1.7B |
| 复用经授权的参考声音 | Base 0.6B / 1.7B |
| 设计、保存、复用原创音色 | Voice Studio |
| 语音编码及解码 | Tokenizer-12Hz |

标准推理使用官方未修改的 qwen-tts Python 包。双语 Gradio 界面支持历史记录及可复用克隆提示。仅加载可信提示文件。

## 性能研究

### Windows + RX 7900 XTX

VoiceDesign 两个主场景几何平均 **2.95× 加速**；四场景正式实验 **60/60 条配对记录 Codec Token 与原生 PCM 逐位一致**，实时生成倍速约 **1.96–1.98×**。

| 1.7B 场景 | 官方 B1 耗时 | F4 Graph 耗时 | 配对中位加速 |
|---|---:|---:|---:|
| VoiceDesign 短稿 | 24.850 s | 8.260 s | 2.958× |
| VoiceDesign 技术稿 | 29.671 s | 9.894 s | 2.949× |
| Base ICL 短稿 | 25.638 s | 8.701 s | 2.922× |
| Base ICL 技术稿 | 61.839 s | 21.422 s | 2.895× |

[正式报告](research/QTT-GRAPH-1.1-S/FINAL_REPORT.md) · [统计报告](research/QTT-GRAPH-1.1-S/FORMAL_HEAD_TO_HEAD_REPORT.md) · [复现指南](research/QTT-GRAPH-1.1-S/REPRODUCE.md)。

Windows 11、gfx1100、24 GB、torch 2.12.0+rocm7.14.1、qwen-tts 0.1.1、BF16、batch 1。对照为可运行的官方 SDPA MATH 路径（该环境默认融合 SDPA 失败）。每模型 5 个独立进程（合计10个）、每场景 3 个种子、4 个场景；Base 技术稿 15 条中 10 条 warm 配对。表中耗时为 warm 配对中位数，加速为配对比值中位数，不是两列中位数之比。

F4 在已测超长文本上不逐位一致；独立长文 F2 测试 2,470 帧一致，304.80 → 148.91 秒（2.047×，单对）。容量保护不等于任意输入的数学证明。

### Windows + Radeon 8060S

[已合并的 PR #8](https://github.com/AIwork4me/Qwen3-TTS-ROCm/pull/8) 报告 F2 VoiceDesign 几何平均 **1.8379×**、限定分桶 F4 **1.4536×**，两轮各 60/60 逐位一致。两轮采用各自独立的官方 SDPA MATH 基线，不代表相对默认融合 SDPA 的加速，也不能直接按倍率比较 F2 与 F4 的绝对速度。普通 auto 保留官方后端。[科研终审与复现](research/QTT-GRAPH-1.2-APU/FINAL_REPORT_CN.md)。

### Windows + Radeon 860M

[既有 F2 代表性实验](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/6c3820fade7e43294b5af5625469a36f2a86eec3/research/QTT-GRAPH-1.1/evidence/gfx1152-f2/README.md)显示 VoiceDesign 9.64→8.27 s、Base ICL 8.54→7.54 s、F01 A 65.88→56.14 s；每个场景为单对比较，记录的 codec、原生 PCM 和最终 GPU RNG 哈希一致。仅证明方法迁移的实例，不代表完整统计或生产资格。含专用 kernel 与 MIOpen immediate 的 F4 v2 另有失配，不作为纯 HIP Graph 无损结论。

[860M 多稿、多种子冷启动与热态对照](research/QTT-GRAPH-1.1/strict-860m/README.md)中，含补测、排除预热的 F4 v2 输出一致对数为 Base 53/53、VoiceDesign 50/53。[声音设计工作室](https://github.com/AIwork4me/VoiceDesignStudio)在验证过的 Windows 环境默认自动加速，选角走 F2，固定声音读稿走 F4 v2，不满足条件时回到标准推理。尚未实现稳定 3 倍。

HIP Graph 减少重复主机调度，不等于自动融合 GPU kernel。真实 GPU 硬件归因及跨会话参考复现仍在研究，见 [PR #9](https://github.com/AIwork4me/Qwen3-TTS-ROCm/pull/9)。

## 兼容性与文档

| 平台 | 状态 |
|---|---|
| Linux Radeon Pro W7900D / gfx1100 | [v0.3 实测](evidence/gfx1100-v0.3/) |
| Linux Radeon 8060S / gfx1151 | [历史实测](evidence/README.md) |
| Windows RX 7900 XTX | [已合入科研证据](research/QTT-GRAPH-1.1-S/FINAL_REPORT.md) |
| Windows Radeon 8060S | [已合并科研证据](research/QTT-GRAPH-1.2-APU/FINAL_REPORT_CN.md) |
| Windows Radeon 860M | [代表性 F2 证据](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/6c3820fade7e43294b5af5625469a36f2a86eec3/research/QTT-GRAPH-1.1/evidence/gfx1152-f2/README.md)；无生产资格 |
| 其他设备 / WSL | 欢迎提交验证，不继承 Graph 资格 |

[完整使用指南](README_VALIDATION_CN.md) · [故障排查](docs/troubleshooting.md) · [Docker](docker/README.md) · [微调](docs/finetuning-rocm.md) · [性能基准](docs/benchmarks-v2.md) · [vLLM-Omni](docs/vllm-omni-gfx1151-serving.md) · [证据索引](evidence/README.md)。

遇到问题请在 Linux 安装环境中执行 `qwen3-tts-rocm-check` 和 `bash scripts/verify_gpu.sh`，并附上设备、软件版本和脱敏错误日志。

## 参与贡献

欢迎提交硬件验证、可复现问题、文档改进和最小化兼容性修复。

[贡献指南](CONTRIBUTING.md) · [问题反馈](https://github.com/AIwork4me/Qwen3-TTS-ROCm/issues) · [硬件验证](https://github.com/AIwork4me/Qwen3-TTS-ROCm/issues/new?template=hardware-validation.yml)。

当前 main 的 Python 3.12 lint 尚未收口，历史 GPU 验收通过不代表当前 CI 全绿。实验加速与稳定推理分开交付。

## 致谢与许可

感谢 [Qwen](https://github.com/QwenLM/Qwen3-TTS)、[ROCm](https://github.com/ROCm/ROCm)、[PyTorch](https://github.com/pytorch/pytorch) 和 [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) 社区。

本项目为独立社区项目，并非 AMD 或阿里巴巴官方产品。代码采用 [Apache-2.0](LICENSE)，模型权重单独下载，遵循各自许可（[NOTICE](NOTICE)）。请仅使用获授权的参考音频并负责任地生成语音。
