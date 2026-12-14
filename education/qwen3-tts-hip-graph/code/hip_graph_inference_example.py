#!/usr/bin/env python
"""hip_graph_inference_example.py — HIP Graph 加速推理示例（文章 §PUB01 场景 B）。

与官方示例相同的模型、文本、声音描述与采样配置；唯一差别是通过 graph_backend() 安装
F4 Full HIP Graph 后端。生产入口自带平台资格检查与安全回退。

运行（仓库根目录）：
  export QWEN3_TTS_ROCM_MODELS_DIR="$PWD/models"
  .venv/Scripts/python.exe -I education/qwen3-tts-hip-graph/code/hip_graph_inference_example.py
"""
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "runtime"))

import torch  # noqa: E402
from qwen3_tts_rocm import loader  # noqa: E402
from qtt_runtime import graph_backend, hard_exit  # noqa: E402

TEXT = "你有没有想过，我们的个人电脑，也可以成为一个人工智能实验室？借助 AMD Ryzen 处理器、" \
       "AMD Radeon 显卡，以及开源 GPU 计算平台 ROCm，我们可以一起探索人工智能背后的计算原理。"
VOICE_DESCRIPTION = (
    "A sophisticated female science documentary narrator in her early thirties, with a warm, "
    "silky, resonant mid-to-low register voice. She is a native Mandarin speaker with clear "
    "articulation and standard broadcast pronunciation.")


def main() -> int:
    tts = loader.load("voice-design")
    with graph_backend(tts, backend="auto") as sel:      # auto -> verified platform -> F4 graph
        print("backend:", sel.backend, "| reason:", sel.reason)
        torch.manual_seed(101)                           # 与官方示例相同的 seed
        t0 = time.perf_counter()
        wavs, sr = tts.generate_voice_design(text=TEXT, instruct=VOICE_DESCRIPTION, language="auto")
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    audio_s = len(wavs[0]) / sr
    import soundfile as sf
    sf.write("hip_graph_demo.wav", wavs[0], sr)
    print(f"hip graph: {wall:.2f}s wall, {audio_s:.2f}s audio, realtime speed {audio_s / wall:.2f}x")
    return 0


if __name__ == "__main__":
    hard_exit(main())
