#!/usr/bin/env python
"""official_inference_example.py — 官方 qwen-tts 推理示例（文章 §PUB01 场景 A）。

官方包调用方式，未加速基线（B1 的调用形态：SDPA MATH 注意力通过 ROCm 环境自动生效——
本平台官方默认 fused SDPA 无法执行，环境探针会禁用 fused 使官方 PyTorch 落到 MATH 后端，
这也是本文比较基线 "官方 PyTorch 原生推理" 的确切含义）。

运行（仓库根目录）：
  export QWEN3_TTS_ROCM_MODELS_DIR="$PWD/models"
  .venv/Scripts/python.exe -I education/qwen3-tts-hip-graph/code/official_inference_example.py
"""
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

import torch  # noqa: E402
from qwen3_tts_rocm import loader  # noqa: E402
from qtt import ensure_runnable_attention, hard_exit  # noqa: E402

TEXT = "你有没有想过，我们的个人电脑，也可以成为一个人工智能实验室？借助 AMD Ryzen 处理器、" \
       "AMD Radeon 显卡，以及开源 GPU 计算平台 ROCm，我们可以一起探索人工智能背后的计算原理。"
VOICE_DESCRIPTION = (
    "A sophisticated female science documentary narrator in her early thirties, with a warm, "
    "silky, resonant mid-to-low register voice. She is a native Mandarin speaker with clear "
    "articulation and standard broadcast pronunciation.")


def main() -> int:
    print("platform probe:", ensure_runnable_attention())   # fused SDPA 在本平台禁用 -> MATH
    tts = loader.load("voice-design")                        # Qwen3-TTS-12Hz-1.7B-VoiceDesign, BF16
    torch.manual_seed(101)
    t0 = time.perf_counter()
    wavs, sr = tts.generate_voice_design(text=TEXT, instruct=VOICE_DESCRIPTION, language="auto")
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    audio_s = len(wavs[0]) / sr
    import soundfile as sf
    sf.write("official_demo.wav", wavs[0], sr)
    print(f"official: {wall:.2f}s wall, {audio_s:.2f}s audio, realtime speed {audio_s / wall:.2f}x")
    return 0


if __name__ == "__main__":
    hard_exit(main())
