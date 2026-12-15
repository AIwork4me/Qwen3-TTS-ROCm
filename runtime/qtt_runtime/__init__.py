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
SOURCE_COMMIT = "72308a7df23c473a330c1d74983645b285367f77"  # 1.1.0 runtime source
SOURCE_REPO = "AIwork4me/Qwen3-TTS-ROCm"

from . import select
from .core import (
    BUCKETS,
    GraphRuntime,
    PredictorRunner,
    TalkerStepRunner,
    UnsupportedGraph,
    capture_graph,
    ensure_runnable_attention,
    fused_sdpa_usable,
)
from .select import (
    DISABLED,
    QUALIFIED,
    VERIFIED_PLATFORM,
    Selection,
    UnsupportedPlatform,
    graph_backend,
    platform_info,
    verification,
)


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


__all__ = [
    "BUCKETS",
    "DISABLED",
    "QUALIFIED",
    "SOURCE_COMMIT",
    "SOURCE_REPO",
    "VERIFIED_PLATFORM",
    "GraphRuntime",
    "PredictorRunner",
    "Selection",
    "TalkerStepRunner",
    "UnsupportedGraph",
    "UnsupportedPlatform",
    "__version__",
    "capture_graph",
    "ensure_runnable_attention",
    "fused_sdpa_usable",
    "graph_backend",
    "hard_exit",
    "platform_info",
    "select",
    "verification",
]
