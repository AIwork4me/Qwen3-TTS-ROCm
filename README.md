<p align="center"><img src="docs/hero.jpg" alt="Qwen3-TTS on AMD ROCm" width="100%"></p>

# Qwen3-TTS-ROCm

**Create natural speech, design new voices, and reuse them locally on AMD Radeon GPUs.**

A community project bringing the official [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) models to AMD ROCm with a guided setup, a browser-based voice studio, native Python APIs, and reproducible performance research.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/AIwork4me/Qwen3-TTS-ROCm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AIwork4me/Qwen3-TTS-ROCm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/AIwork4me/Qwen3-TTS-ROCm)](https://github.com/AIwork4me/Qwen3-TTS-ROCm/releases)

**English** · [简体中文](README_CN.md) · [Quick start](#quick-start) · [Performance](#performance) · [Compatibility](#compatibility) · [Contribute](#contributing)

## Why this project?

- **Local voice creation:** generate speech with preset speakers, describe a new voice in natural language, or clone a voice from an authorized reference recording.
- **Simple setup:** architecture-aware ROCm installation, GPU diagnostics, selective model downloads and a bilingual Gradio interface.
- **Official models and APIs:** the standard inference path uses the published `qwen-tts` package without upstream source edits. Model weights are not redistributed.
- **Faster inference research:** HIP Graph acceleration with measured end-to-end speedups and bit-exact codec/PCM comparisons on specific Windows Radeon configurations. Research and stable deployment have separate admission gates.

## Quick start

### Linux — recommended starting point

Requires a working AMD GPU driver, Python and access to `/dev/kfd` and `/dev/dri`. The installer selects the validated ROCm 7.14.0 wheel configuration for gfx1100 or gfx1151; unknown or ambiguous hardware fails closed. Keep additional free disk space for the Python environment and caches.

```bash
git clone https://github.com/AIwork4me/Qwen3-TTS-ROCm.git
cd Qwen3-TTS-ROCm
bash scripts/install.sh
bash scripts/download_models.sh tokenizer custom-voice
bash scripts/run_demo.sh
```

Open **http://localhost:8000**, select a preset speaker, type a sentence and generate your first audio. The starter checkpoints require approximately 5 GB of model storage. For a smaller download (~3 GB), use `tokenizer custom-voice-0.6b`.

To unlock Voice Design and Voice Clone:

```bash
bash scripts/download_models.sh voice-design base
```

Or download all six model repositories (~18 GB) with `bash scripts/download_models.sh`. Missing checkpoints are surfaced in the demo; downloading everything is not required.

### Python — generate your first WAV

Activate the environment created by the installer: `source .venv/bin/activate`.

```python
from qwen3_tts_rocm import loader
import soundfile as sf

tts = loader.load("custom-voice")
wavs, sr = tts.generate_custom_voice(
    text="Hello! Let's explore AI on AMD Radeon.",
    language="auto",
    speaker=tts.get_supported_speakers()[0],
)
sf.write("hello-rocm.wav", wavs[0], sr)
```

The loader returns the native official model object. See [the official API](https://github.com/QwenLM/Qwen3-TTS) and [the detailed validation and usage guide](README_VALIDATION.md) for voice design, reusable clone prompts and advanced settings.

### Windows Native — advanced research path

The Linux shell installer above is **not** a Windows installer. Windows HIP Graph experiments use a separately pinned environment and explicit research entry points. Start with the [RX 7900 XTX environment and reproduction guide](research/QTT-GRAPH-1.1-S/REPRODUCE.md). A turnkey Windows installer and a generally qualified accelerated default are not claimed here.

## Voice Studio

![Voice Design interface](docs/img/demo-voicedesign.png)

| What you want to do | Model / feature |
|---|---|
| Speak with a preset voice | CustomVoice 0.6B or 1.7B |
| Create a new voice from a description | VoiceDesign 1.7B |
| Reuse an authorized reference voice | Base 0.6B or 1.7B |
| Design, save and reuse an original voice | Voice Studio |
| Encode and decode speech tokens | Tokenizer-12Hz |

The six-tab bilingual demo also includes history, codec roundtrips and reusable voice prompts. Use only trusted saved prompt files and reference audio you have permission to use.

## Performance

### Windows Native HIP Graph research — RX 7900 XTX

**2.95×** VoiceDesign primary-scenario geometric mean speedup · **60/60** formal paired records with identical codec tokens and native PCM · **1.96–1.98×** real-time generation across four tested scenarios.

| 1.7B workload | Official B1 (s) | F4 HIP Graph (s) | Paired median speedup |
|---|---:|---:|---:|
| VoiceDesign short | 24.850 | 8.260 | 2.958× |
| VoiceDesign technical | 29.671 | 9.894 | 2.949× |
| Base ICL short | 25.638 | 8.701 | 2.922× |
| Base ICL technical | 61.839 | 21.422 | 2.895× |

Source: [formal report](research/QTT-GRAPH-1.1-S/FINAL_REPORT.md) · [statistical methodology](research/QTT-GRAPH-1.1-S/FORMAL_HEAD_TO_HEAD_REPORT.md) · [reproduce](research/QTT-GRAPH-1.1-S/REPRODUCE.md).

Windows 11, RX 7900 XTX (gfx1100, 24 GB), torch 2.12.0+rocm7.14.1, qwen-tts 0.1.1, BF16, batch 1, frozen model snapshots and sampling configuration. B1 is the runnable official **SDPA MATH** path, not default fused SDPA (which failed on this tested configuration). Times are warm-pair medians; speedups are paired medians, not ratios of displayed medians. Five independent processes per model (ten total), three seeds per scenario, four scenarios; Base technical has 10 warm pairs out of 15 records.

The full-graph path is not bit-exact on the tested extra-long workload. A separate predictor-only graph test generated the same 2,470 frames in 148.91 s versus 304.80 s (2.047×, single long-form comparison). The runtime capacity guard is not a proof of bit-exactness for all inputs.

### Radeon 8060S — merged research evidence

[PR #8](https://github.com/AIwork4me/Qwen3-TTS-ROCm/pull/8) reports a **1.8379×** VoiceDesign geometric mean speedup with predictor-only graph and 60/60 bit-exact pairs across VoiceDesign and Base ICL, relative to its own B1 SDPA MATH baseline. Default fused SDPA can run on that configuration but produces different outputs; the result does not establish a speedup over it. The corrected full-graph experiment reports **1.4536×** across its VoiceDesign primary scenarios, with another 60/60 exact pairs and a separate B1 timing matrix. Do not rank absolute F2/F4 speeds from those ratios. Ordinary auto selection remains official on gfx1151. See the [merged research report](research/QTT-GRAPH-1.2-APU/FINAL_REPORT_CN.md).

### Radeon 860M — representative transfer evidence

[Existing F2 observations](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/6c3820fade7e43294b5af5625469a36f2a86eec3/research/QTT-GRAPH-1.1/evidence/gfx1152-f2/README.md) show 9.64→8.27 s for VoiceDesign, 8.54→7.54 s for Base ICL and 65.88→56.14 s for F01 A. Each is a representative single pair with matching recorded codec, native PCM and final GPU RNG hashes. These are method-transfer examples, not a formal multi-process qualification or production admission. The separate custom-kernel/MIOpen F4 v2 experiment has mismatches and does not establish a pure HIP Graph lossless result.

[860M paired tests](research/QTT-GRAPH-1.1/strict-860m/README.md) cover cold and warm runs across scripts and seeds. F4 v2 matched output in 53/53 Base pairs and 50/53 VoiceDesign pairs including supplementary tests beyond warm-up. [Voice Design Studio](https://github.com/AIwork4me/VoiceDesignStudio) defaults to guarded acceleration on the tested Windows configuration. It uses F2 for casting and F4 v2 for Base narration with standard inference as fallback. No stable 3× guarantee.

### What the acceleration changes

Static KV cache and device-side masks prepare a stable execution path; HIP Graph replay reduces repeated host-side dispatch while retaining official model weights, BF16 precision and sampling semantics in the qualified experiments. The graph does not automatically fuse all GPU kernels. Hardware-level attribution and cross-session reference reproducibility remain active research: see [profiling PR #9](https://github.com/AIwork4me/Qwen3-TTS-ROCm/pull/9). Historical exact results are scoped to their recorded environments, not a universal guarantee.

For Linux standard inference benchmarks, see [benchmark methodology](docs/benchmarks.md) and [benchmark v2](docs/benchmarks-v2.md).

## Compatibility

| Platform | GPU | Status |
|---|---|---|
| Linux | Radeon Pro W7900D / gfx1100 | Standard inference: [v0.3 fresh-checkout validation](evidence/gfx1100-v0.3/) |
| Linux | Radeon 8060S / gfx1151 | Standard inference: [historical reference validation](evidence/README.md) |
| Windows Native | RX 7900 XTX / gfx1100 | [Merged, scoped graph research](research/QTT-GRAPH-1.1-S/FINAL_REPORT.md) |
| Windows Native | Radeon 8060S / gfx1151 | [Merged research evidence](research/QTT-GRAPH-1.2-APU/FINAL_REPORT_CN.md) |
| Windows Native | Radeon 860M / gfx1152 | [Representative F2 evidence](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/6c3820fade7e43294b5af5625469a36f2a86eec3/research/QTT-GRAPH-1.1/evidence/gfx1152-f2/README.md); no production admission |
| Other GPUs / WSL | Other configurations | Community validation welcome; no inherited graph qualification |

## Documentation

| Goal | Guide |
|---|---|
| Installation, all models, capabilities, historical test evidence | [Detailed validation and usage](README_VALIDATION.md) |
| Diagnose GPU, downloads, OOM or audio issues | [Troubleshooting](docs/troubleshooting.md) |
| Docker on Linux | [Docker guide](docker/README.md) |
| Fine-tuning | [ROCm fine-tuning guide](docs/finetuning-rocm.md) (execution smoke, not convergence evidence) |
| Online serving and streaming | [vLLM-Omni guide](docs/vllm-omni-gfx1151-serving.md) (separate runtime; official Python API is blocking) |
| Reproduce Windows graph results | [Research reproduction](research/QTT-GRAPH-1.1-S/REPRODUCE.md) |
| Understand validation scope | [Evidence index](evidence/README.md) |

## Troubleshooting

On Linux, activate the installed environment and run:

```bash
source .venv/bin/activate
qwen3-tts-rocm-check
bash scripts/verify_gpu.sh
```

If you encounter an error, include the OS, GPU architecture, driver, torch/HIP versions, model alias, exact command and diagnostic output in an [issue](https://github.com/AIwork4me/Qwen3-TTS-ROCm/issues). Remove private audio, credentials and personal paths before posting. The [troubleshooting guide](docs/troubleshooting.md) covers common failures.

## Contributing

Help make local speech generation accessible across AMD hardware. Hardware validation reports, documentation fixes, reproducible bugs, and minimal upstream-compatible improvements are especially welcome.

- [Contribution guide](CONTRIBUTING.md) · [Hardware report](https://github.com/AIwork4me/Qwen3-TTS-ROCm/issues/new?template=hardware-validation.yml) · [Security policy](SECURITY.md)
- Include exact hardware/software versions and reproducible evidence for performance claims.
- Preserve the standard official inference path; keep experimental graph changes isolated and disabled outside qualified configurations.
- Do not commit model weights or private reference recordings.

Current CI status is visible above; Python 3.12 lint is a known outstanding failure on main at the time of this documentation update. Historical GPU test passes are not a claim that current CI is fully green.

## Acknowledgments and license

Thanks to the [Qwen team](https://github.com/QwenLM/Qwen3-TTS), [AMD ROCm](https://github.com/ROCm/ROCm), [PyTorch](https://github.com/pytorch/pytorch), and [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) for the open models, software and graph-acceleration research that make this work possible.

This is an independent community project, not an official AMD or Alibaba product. Repository code is [Apache-2.0](LICENSE); official models are downloaded separately and subject to their own terms ([NOTICE](NOTICE)). Use generated speech responsibly and clone voices only with appropriate permission.
