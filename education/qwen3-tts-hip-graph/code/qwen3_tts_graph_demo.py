#!/usr/bin/env python
"""qwen3_tts_graph_demo.py — Qwen3-TTS HIP Graph 加速调用示例（已封存运行时真实 API）。

使用生产 runtime 包 `qtt_runtime`（PR #5 交付）的官方入口 graph_backend()：
  * 平台资格检查内置（非已验证平台会拒绝装图并说明原因）；
  * 图无法服务的请求整体回退官方路径并恢复 RNG（同 seed 逐位一致）；
  * 退出时 graph_backend 上下文自动卸载拦截。

运行（仓库根目录，模型已就位）：
  export QWEN3_TTS_ROCM_MODELS_DIR="$PWD/models"
  .venv/Scripts/python.exe -I education/qwen3-tts-hip-graph/code/qwen3_tts_graph_demo.py
"""
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)                       # 指向仓库内的 src/ 与 runtime/
sys.path.insert(0, os.path.join(REPO, "runtime"))

import torch  # noqa: E402
from qwen3_tts_rocm import loader  # noqa: E402
from qtt_runtime import graph_backend, hard_exit, platform_info  # noqa: E402

TEXT = "你有没有想过，我们的个人电脑，也可以成为一个人工智能实验室？借助 AMD Ryzen 处理器、" \
       "AMD Radeon 显卡，以及开源 GPU 计算平台 ROCm，我们可以一起探索人工智能背后的计算原理。"
VOICE_DESCRIPTION = (
    "A sophisticated female science documentary narrator in her early thirties, with a warm, "
    "silky, resonant mid-to-low register voice. She is a native Mandarin speaker with clear "
    "articulation and standard broadcast pronunciation.")
OUT = "qwen3_tts_graph_demo.wav"


def main() -> int:
    print("platform:", platform_info())
    t0 = time.perf_counter()
    tts = loader.load("voice-design")            # Qwen3-TTS-12Hz-1.7B-VoiceDesign
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    with graph_backend(tts, backend="auto") as sel:
        print(f"graph backend selected: {sel.backend} ({sel.reason})")
        torch.manual_seed(101)
        t0 = time.perf_counter()
        wavs, sr = tts.generate_voice_design(text=TEXT, instruct=VOICE_DESCRIPTION, language="auto")
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    audio_s = len(wavs[0]) / sr
    import soundfile as sf
    sf.write(OUT, wavs[0], sr)
    print(f"generated {audio_s:.2f}s audio in {wall:.2f}s "
          f"(realtime speed {audio_s / wall:.2f}x) -> {OUT}")
    return 0


if __name__ == "__main__":
    code = main()
    hard_exit(code)
