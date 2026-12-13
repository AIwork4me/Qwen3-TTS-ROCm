"""qtt_runtime — production runtime for Qwen3-TTS HIP-graph acceleration (QTT-GRAPH-1.1).

Stable, minimal, revocable backend for consuming the qualified graph acceleration:

    from qtt_runtime import graph_backend
    with graph_backend(tts, backend="auto") as sel:
        print(sel.backend, sel.reason)     # e.g. rocm_graph / verified platform: ...
        wavs, sr = tts.generate_voice_design(text=spoken_text, instruct=voice_description)

Guarantees (see reports/QTT-GRAPH-1.1/PRODUCTION_BACKEND_CONTRACT.md):
  * graph backends install ONLY on the VERIFIED platform (explicit requests included);
  * anything a graph cannot serve falls back to the runnable official path for the
    WHOLE request, with the RNG restored so same-seed output stays bit-exact;
  * REJECTED paths (GQA attention, unsafe runtime stacking) cannot be reached;
  * instance-level interception only; no site-packages changes; no global patches.

Research-only escape hatches (research=True / allow_gqa=True) exist for platform
qualification work and default to refusal.
"""
import os
import signal
import sys

__version__ = "1.1.0"
SOURCE_COMMIT = "<set-at-publish>"        # pinned to the Qwen3-TTS-ROCm commit of this file
SOURCE_REPO = "AIwork4me/Qwen3-TTS-ROCm"

from .core import (GraphRuntime, PredictorRunner, TalkerStepRunner, UnsupportedGraph,  # noqa: F401,E402
                   ensure_runnable_attention, fused_sdpa_usable, capture_graph, BUCKETS)
from . import select  # noqa: F401,E402
from .select import (graph_backend, platform_info, verification, VERIFIED_PLATFORM,  # noqa: F401,E402
                     QUALIFIED, DISABLED, Selection, UnsupportedPlatform)


def hard_exit(code: int = 0) -> None:
    """Controlled exit for isolated TTS workers on Windows: after HIP-graph work the
    ROCm runtime's DLL unload can hang the interpreter for minutes (`os._exit` still
    runs it). TerminateProcess does not. Flush first; only ever call this in a worker
    process you own, after all artifacts/logs are on disk."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        os.kill(os.getpid(), signal.SIGTERM)
    os._exit(code)


__all__ = ["GraphRuntime", "PredictorRunner", "TalkerStepRunner", "UnsupportedGraph",
           "UnsupportedPlatform", "ensure_runnable_attention", "fused_sdpa_usable",
           "capture_graph", "BUCKETS", "hard_exit", "select", "graph_backend",
           "platform_info", "verification", "VERIFIED_PLATFORM", "QUALIFIED", "DISABLED",
           "Selection", "__version__", "SOURCE_COMMIT", "SOURCE_REPO"]
