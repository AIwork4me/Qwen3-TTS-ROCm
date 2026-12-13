"""selftest.py — qtt_runtime automatic verification entry.

CPU part (always): selector gate regressions (fingerprint resolution, verification()
crash-fix, explicit-backend platform refusal, official passthrough).
GPU part (--gpu): loads the real model through qwen3_tts_rocm and checks the auto
path end-to-end bit-exactness on a short fixture (requires the repo .venv and models/).

Usage:
  .venv/Scripts/python.exe -m qtt_runtime.selftest            (CPU)
  .venv/Scripts/python.exe -m qtt_runtime.selftest --gpu      (needs repo root cwd)
"""
from __future__ import annotations

import os
import sys

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def cpu_part() -> None:
    import types
    from qtt_runtime import platform_info, verification, graph_backend, UnsupportedPlatform
    from qtt_runtime import select

    v = verification(dict(select.VERIFIED_PLATFORM))
    check("verification() full match", v["verified_platform"] is True and v["mismatch"] == {})
    v2 = verification(dict(select.VERIFIED_PLATFORM, qwen_tts="9.9.9"))
    check("verification() mismatch detected", v2["verified_platform"] is False)
    info = platform_info()
    check("qwen_tts version resolves", info["qwen_tts"] != "", repr(info["qwen_tts"]))

    saved = dict(select.VERIFIED_PLATFORM)
    try:
        select.VERIFIED_PLATFORM["torch"] = "0.0.0+never"

        def mock_tts():
            pred = types.SimpleNamespace(generate=lambda *a, **k: None,
                                         config=types.SimpleNamespace(_attn_implementation="sdpa"))
            talker = types.SimpleNamespace(generate=lambda *a, **k: None, code_predictor=pred,
                                           config=types.SimpleNamespace(hidden_size=2048, num_code_groups=16))
            return types.SimpleNamespace(model=types.SimpleNamespace(tts_model_type="voice_design", talker=talker))
        try:
            with graph_backend(mock_tts(), backend="rocm_graph"):
                pass
            check("explicit graph refused on unverified platform", False)
        except UnsupportedPlatform:
            check("explicit graph refused on unverified platform", True)
        with graph_backend(mock_tts(), backend="auto") as sel:
            check("auto -> official on unverified platform", sel.backend == "official")
        with graph_backend(mock_tts(), backend="official") as sel:
            check("official passthrough", sel.runtime is None)
    finally:
        select.VERIFIED_PLATFORM.clear()
        select.VERIFIED_PLATFORM.update(saved)


def gpu_part() -> None:
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(repo, "models"))
    os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
    sys.path.insert(0, os.path.join(repo, "research", "QTT-GRAPH-1.0", "scripts"))
    import functools
    import torch
    from qwen3_tts_rocm import loader
    from qtt_runtime import graph_backend

    tts = loader.load("voice-design")
    import bench_b0 as b0
    text, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]
    box = {}
    dec = tts.model.speech_tokenizer.decode

    @functools.wraps(dec)
    def dec2(*a, **k):
        r = dec(*a, **k)
        items = a[0] if a else k.get("x")
        if items:
            box["codes"] = items[0]["audio_codes"].detach().clone()
        return r

    def once():
        torch.manual_seed(101)
        return tts.generate_voice_design(text=text, instruct=instruct, language="auto")
    tts.model.speech_tokenizer.decode = dec2
    try:
        once(); ref = box["codes"].cpu().clone()
        with graph_backend(tts, backend="auto") as sel:
            check("auto selects the qualified graph backend",
                  sel.backend == "rocm_graph", sel.reason)
            once(); got = box["codes"].cpu()
            check("auto path bit-exact vs official (same seed)",
                  got.shape == ref.shape and torch.equal(got, ref))
    finally:
        tts.model.speech_tokenizer.decode = dec


def main(argv) -> int:
    print(f"qtt_runtime {__import__('qtt_runtime').__version__} selftest")
    cpu_part()
    if "--gpu" in argv:
        gpu_part()
    print("SELFTEST", "PASS" if not FAILURES else f"FAIL ({FAILURES})")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
