"""test_select_gate.py — QTT-GRAPH-1.1 / QGC03 regressions for the qtt.select fixes.

Covers the three P0/P1 defects found in the bounded review:
  P0-A  verification() crashed with TypeError whenever it had any work to do
        (`all(not diff.values())` — `not` binds the whole view, `all(bool)` explodes).
  P0-B  platform_info() read `qwen_tts.__version__`, which does not exist -> the
        fingerprint could NEVER match -> `auto` silently always chose official.
  P0-C  an explicit graph backend was installed with no platform check at all.

Run (repo root): .venv/Scripts/python.exe research/QTT-GRAPH-1.1/tests/test_select_gate.py
"""
from __future__ import annotations

import os
import sys
import types

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "research", "QTT-GRAPH-1.0"))

from qtt import select  # noqa: E402
from qtt.select import UnsupportedPlatform, graph_backend, platform_info, verification  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def mock_tts():
    """Minimal structure graph_backend/GraphRuntime touch during install()."""
    pred = types.SimpleNamespace(generate=lambda *a, **k: None, config=types.SimpleNamespace(_attn_implementation="sdpa"))
    talker = types.SimpleNamespace(generate=lambda *a, **k: None, code_predictor=pred,
                                   config=types.SimpleNamespace(hidden_size=2048, num_code_groups=16))
    model = types.SimpleNamespace(tts_model_type="voice_design", talker=talker)
    return types.SimpleNamespace(model=model)


def main() -> int:
    # P0-A: verification() must return a proper dict in every state
    v_match = verification(dict(select.VERIFIED_PLATFORM))
    check("verification() no-crash on full match", v_match["verified_platform"] is True and v_match["mismatch"] == {},
          str(v_match))
    v_part = verification(dict(select.VERIFIED_PLATFORM, qwen_tts="9.9.9"))
    check("verification() no-crash on mismatch",
          v_part["verified_platform"] is False and v_part["mismatch"]["qwen_tts"]["here"] == "9.9.9")
    v_none = verification({"gfx": "", "torch": "", "hip": "", "transformers": "", "qwen_tts": ""})
    check("verification() no-crash on empty-valued info", v_none["verified_platform"] is False, str(v_none))

    # P0-B: the qwen_tts fingerprint must come from installed distribution metadata
    info = platform_info()
    check("platform_info().qwen_tts resolves via importlib.metadata", info["qwen_tts"] != "",
          f"got {info['qwen_tts']!r}")
    check("Linux/WSL cannot inherit Windows qualification",
          not verification(dict(select.VERIFIED_PLATFORM, os="linux"))["verified_platform"])
    if info["gfx"] == "gfx1151":
        check("gfx1151 cannot inherit gfx1100 qualification", not verification(info)["verified_platform"])
    else:
        check("on THIS machine the full fingerprint matches the verified platform",
              verification(info)["verified_platform"], str(verification(info)["mismatch"]))

    # P0-C: explicit graph backend on an unverified platform must be refused
    saved = dict(select.VERIFIED_PLATFORM)
    try:
        select.VERIFIED_PLATFORM["torch"] = "0.0.0+never"      # force a mismatch
        tts = mock_tts()
        try:
            with graph_backend(tts, backend="rocm_graph"):
                pass
            check("explicit rocm_graph refused on unverified platform", False, "no exception raised")
        except UnsupportedPlatform as e:
            check("explicit rocm_graph refused on unverified platform", "torch" in str(e))
        # research override runs but says so
        with graph_backend(tts, backend="rocm_graph", research=True) as sel:
            check("research=True override installs graphs with loud reason",
                  sel.backend == "rocm_graph" and "RESEARCH OVERRIDE" in sel.reason and "0.0.0+never" in sel.reason)
        # auto degrades to official with the reason spelled out
        with graph_backend(tts, backend="auto") as sel:
            check("auto on unverified platform selects official",
                  sel.backend == "official" and "UNVERIFIED platform" in sel.reason)
    finally:
        select.VERIFIED_PLATFORM.clear()
        select.VERIFIED_PLATFORM.update(saved)

    # official always works, no runtime attached
    with graph_backend(mock_tts(), backend="official") as sel:
        check("official backend has no runtime", sel.runtime is None and sel.backend == "official")

    print("TEST", "PASS" if not FAILURES else f"FAIL ({FAILURES})")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
