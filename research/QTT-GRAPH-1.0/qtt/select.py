"""qtt.select — product-facing backend selection (QTT-GRAPH-1.0 / R10).

    from qtt.select import graph_backend
    with graph_backend(tts, backend="auto") as sel:
        print(sel.backend, sel.reason)          # e.g. "rocm_graph  verified platform: gfx1100 / torch 2.12.0+rocm7.14.1"
        wavs, sr = tts.generate_voice_design(text=..., instruct=...)    # the untouched official call

backends
  official       untouched official path (SDPA made runnable through the official PyTorch
                 switches only: on this stack the fused backends fail in plain eager mode)
  rocm_graph     GraphRuntime("full_graph")   one HIP graph per codec frame; bit-exact vs official
  hybrid_graph   GraphRuntime("hybrid")       full graph for long requests, predictor graph for short ones
  auto           a qualified graph backend if THIS platform is the verified one, else official

"auto" never enables a backend that has not passed the quality / compatibility gates on the
platform it runs on: the platform fingerprint (GPU arch, torch, HIP, transformers, qwen-tts)
must equal the verified one recorded below, otherwise it selects `official` and says why.
Requests the graphs cannot serve (prompt longer than the largest bucket, capacity beyond the
exact-attention memory limit, beam search, batch > 1, ...) raise UnsupportedGraph inside
GraphRuntime and are re-run on the official path; the reason lands in GraphRuntime.stats.
"""
from __future__ import annotations

import contextlib
import sys
from typing import Any, Optional

import torch

from .core import GraphRuntime, UnsupportedGraph, ensure_runnable_attention  # noqa: F401

VERIFIED_PLATFORM = {                      # evidence/environment_fingerprint.json + evidence/r3, r5
    "os": "win32", "gfx": "gfx1100", "torch": "2.12.0+rocm7.14.1", "hip": "7.14.60850",
    "transformers": "4.57.3", "qwen_tts": "0.1.1",
}
QUALIFIED = {                              # only backends with bit-exact evidence on VERIFIED_PLATFORM
    "rocm_graph": {"runtime": "full_graph", "tier": "bit_exact",
                   "evidence": ["evidence/r3/verify_sdpa_math.json (T1-T9)", "evidence/r5/verify_sampling.json",
                                "evidence/r3/frames_diag.json"]},
    "hybrid_graph": {"runtime": "hybrid", "tier": "bit_exact",
                     "evidence": ["evidence/r3/frames_diag.json", "evidence/r5/verify_sampling.json (S6)"]},
}
DISABLED = {                               # present in the code base, NOT qualified — "auto" never picks them
    "gqa_attention": "non bit-exact and output depends on K/V left by the previous request "
                     "(evidence/r3/state_diag.json X1, verify_sdpa_math.json T5/T6)",
}


def platform_info() -> dict[str, Any]:
    import transformers
    from importlib.metadata import version as _dist_version
    p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    try:
        qwen_tts_version = _dist_version("qwen-tts")
    except Exception:  # noqa: BLE001 - distribution metadata missing -> explicit empty, never a guess
        qwen_tts_version = ""
    return {"os": sys.platform, "gfx": (getattr(p, "gcnArchName", "") or "").split(":")[0], "gpu": p.name if p else "",
            "torch": torch.__version__, "hip": torch.version.hip or "",
            "transformers": transformers.__version__, "qwen_tts": qwen_tts_version}


def verification(info: Optional[dict] = None) -> dict[str, Any]:
    """Which parts of the verified platform fingerprint does this machine match?"""
    info = info or platform_info()
    diff = {k: {"verified": v, "here": info.get(k)} for k, v in VERIFIED_PLATFORM.items() if info.get(k) != v}
    return {"verified_platform": not diff, "mismatch": diff, "info": info}


class Selection:
    def __init__(self, backend: str, runtime: Optional[GraphRuntime], reason: str, info: dict):
        self.backend, self.runtime, self.reason, self.info = backend, runtime, reason, info

    @property
    def stats(self) -> dict:
        return self.runtime.stats if self.runtime is not None else {}


@contextlib.contextmanager
def graph_backend(tts, backend: str = "auto", *, research: bool = False, **runtime_kw):
    """Install the selected backend on ONE loaded `tts` instance for the duration of the block.

    Platform gating (QGC12): graph backends — explicit OR auto — are only installed on the
    VERIFIED platform. On any other platform an explicit graph request is refused with
    UnsupportedPlatform (fall back by catching it, or pass research=True in a research
    context to run unverified graphs on purpose; the reason string records that it did)."""
    if backend not in ("auto", "official", *QUALIFIED):
        raise ValueError(f"backend must be one of ('auto', 'official', {', '.join(QUALIFIED)}), got {backend!r}")
    info = platform_info()
    ver = verification(info)
    if backend == "auto":
        backend = "rocm_graph" if ver["verified_platform"] else "official"
        reason = ("verified platform: " + "/ ".join(VERIFIED_PLATFORM[k] for k in ("gfx", "torch"))) \
            if ver["verified_platform"] else \
            "UNVERIFIED platform " + ", ".join(f"{k}={v['here']} (verified: {v['verified']})" for k, v in ver["mismatch"].items()) \
            + " -> official path (re-verify on this platform first, see gfx1151 guide)"
    else:
        reason = "explicitly requested" if backend in QUALIFIED else "explicitly requested official path"
    if backend in QUALIFIED and not ver["verified_platform"]:
        if not research:
            raise UnsupportedPlatform(
                f"{backend} refused on unverified platform: "
                + ", ".join(f"{k}={v['here']} (verified: {v['verified']})" for k, v in ver["mismatch"].items())
                + ". Qualify this platform first (gfx1151 guide, DELIVERABLES_R1 §5); "
                  "research=True overrides in a research context.")
        reason = "RESEARCH OVERRIDE on UNVERIFIED platform " + ", ".join(
            f"{k}={v['here']} (verified: {v['verified']})" for k, v in ver["mismatch"].items())
    ensure_runnable_attention()
    rt = None
    if backend in QUALIFIED:
        rt = GraphRuntime(tts, QUALIFIED[backend]["runtime"], **runtime_kw)
        try:
            rt.install()
        except BaseException:                     # never leave half-installed patches behind
            rt.remove()
            raise
    try:
        yield Selection(backend, rt, reason, info)
    finally:
        if rt is not None:
            rt.remove()


class UnsupportedPlatform(Exception):
    """Raised when a graph backend was requested (explicitly or via research override) on a
    platform whose fingerprint does not match the verified one (QGC12 admission rule)."""


__all__ = ["graph_backend", "platform_info", "verification", "VERIFIED_PLATFORM", "QUALIFIED", "DISABLED",
           "Selection", "UnsupportedGraph", "UnsupportedPlatform"]
