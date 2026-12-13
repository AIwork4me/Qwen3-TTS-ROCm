"""QTT-GRAPH-1.0 graph runtime (research prototype; see core.py)."""
import os
import signal
import sys

from .core import GraphRuntime, PredictorRunner, TalkerStepRunner, UnsupportedGraph, ensure_runnable_attention, fused_sdpa_usable, capture_graph, BUCKETS
from . import select


def hard_exit(code: int = 0) -> None:
    """Leave without interpreter / DLL shutdown. On Windows `os._exit` still runs the DLL
    detach routines of the ROCm runtime, which can hang for minutes after HIP-graph work;
    TerminateProcess (os.kill with SIGTERM on Windows) does not."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        os.kill(os.getpid(), signal.SIGTERM)
    os._exit(code)

__all__ = ["GraphRuntime", "PredictorRunner", "TalkerStepRunner", "UnsupportedGraph",
           "ensure_runnable_attention", "fused_sdpa_usable", "capture_graph", "BUCKETS", "hard_exit", "select"]
