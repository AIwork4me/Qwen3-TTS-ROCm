"""Guarded F2 overlay for qtt_runtime 1.1.0 on the Radeon 860M.

The outer generation loop, SDPA, variable-length KV cache and tokenizer are
official. Only the 15 fixed-shape sub-codebook steps are graph-replayed.
Keep this admission gate independent from the full-graph platform allowlist.
"""

import platform
import sys
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch

from . import GraphRuntime, Selection, UnsupportedGraph, __version__, ensure_runnable_attention, platform_info

PROFILE = "860m-f2-v1"
PLATFORM = {
    "gfx": "gfx1152",
    "gpu": "AMD Radeon(TM) 860M Graphics",
    "torch": "2.14.0+rocm10.2.0",
    "hip": "7.17.26434",
    "transformers": "4.57.3",
    "qwen_tts": "0.1.1",
}
REVISIONS = {
    "voice_design": "5ecdb67327fd37bb2e042aab12ff7391903235d3",
    "base": "fd4b254389122332181a7c3db7f27e918eec64e3",
}
PREDICTOR = {
    "max_new_tokens": 15,
    "do_sample": True,
    "top_k": 50,
    "top_p": 1.0,
    "temperature": 0.9,
    "output_hidden_states": True,
    "return_dict_in_generate": True,
}
CORE_SHA = "64e94355f5df2c21c8a7ec1c465a17edcdc9ba853db4cde8b93a804926aed9ea"


def _exclusion(tts, revision, info):
    if any(info.get(k) != v for k, v in PLATFORM.items()):
        return "different platform"
    if (
        sys.platform != "win32"
        or platform.release() != "11"
        or version("rocm") != "10.2.0"
        or __version__ != "1.1.0"
    ):
        return "different operating system or runtime"
    source = Path(__file__).with_name("core.py").read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != CORE_SHA:
        return "different graph implementation"
    model = tts.model
    if not revision or REVISIONS.get(model.tts_model_type) != revision:
        return "unqualified snapshot"
    talker = model.talker
    pred = talker.code_predictor
    if (
        talker.config.hidden_size != 2048
        or talker.config.num_code_groups != 16
        or pred.config.vocab_size != 2048
        or len(pred.model.layers) != 5
        or any(
            m.training
            or m.dtype != torch.bfloat16
            or m.device != torch.device("cuda:0")
            or m.config._attn_implementation != "sdpa"
            for m in (talker, pred)
        )
    ):
        return "different model layout, precision, attention or device"
    if getattr(talker, "_qtt_graph_runtime", None) is not None or getattr(talker, "_qtt_f2", None):
        raise UnsupportedGraph("cannot stack QTT backends")
    return ""


def _supports(kw):
    x = kw.get("inputs_embeds")
    return (
        x is not None
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[2] == 2048
        and kw.get("do_sample") is True
        and kw.get("num_beams", 1) == 1
        and kw.get("subtalker_dosample") is True
        and kw.get("subtalker_top_k") == 50
        and kw.get("subtalker_top_p") == 1.0
        and kw.get("subtalker_temperature") == 0.9
    )


def _state():
    return torch.get_rng_state(), torch.cuda.get_rng_state(0)


def _restore(state):
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1], 0)


class _Checked:
    """One model, one isolated worker, serial calls. Never stack graphs."""

    def __init__(self, tts):
        self.talker = tts.model.talker
        self.original = self.talker.generate
        self.graph = GraphRuntime(tts, "pred_graph")
        self.stats = self.graph.stats
        self.stats.update(frame_checks=0, profile=PROFILE)
        self.disabled = False

    def generate(self, *args, **kwargs):
        if self.disabled or args or not _supports(kwargs):
            self.stats["fallbacks"].append(
                "disabled after mismatch" if self.disabled else "unsupported request"
            )
            return self.original(*args, **kwargs)
        rng = _state()
        pred = self.talker.code_predictor
        eager = pred.generate
        first = True
        try:
            with self.graph:
                replay = pred.generate

                def checked(*pos, **kw):
                    nonlocal first
                    x = kw.get("inputs_embeds")
                    if (
                        pos
                        or x is None
                        or tuple(x.shape) != (1, 2, 2048)
                        or x.dtype != torch.bfloat16
                        or x.device != torch.device("cuda:0")
                        or {k: v for k, v in kw.items() if k != "inputs_embeds"} != PREDICTOR
                    ):
                        raise UnsupportedGraph("unexpected predictor call")
                    if first:
                        # Compare at the same offset without advancing the random stream.
                        with torch.random.fork_rng(devices=[0]):
                            reference = eager(**kw).sequences.clone()
                            after = _state()
                    n = self.stats["replays"]
                    result = replay(**kw)
                    if self.stats["replays"] != n + 1:
                        raise UnsupportedGraph("predictor replay unavailable")
                    if not first:
                        return result
                    if not torch.equal(reference, result.sequences) or not all(
                        torch.equal(a, b) for a, b in zip(after, _state(), strict=True)
                    ):
                        raise UnsupportedGraph("first frame or RNG mismatch")
                    self.stats["frame_checks"] += 1
                    first = False
                    return result

                pred.generate = checked
                return self.original(*args, **kwargs)
        except UnsupportedGraph as exc:
            # GraphRuntime has already removed the nested wrapper. Never
            # continue from partially sampled codes or swallow device errors.
            _restore(rng)
            self.disabled = True
            self.stats["fallbacks"].append(str(exc))
            return self.original(*args, **kwargs)


@contextmanager
def predictor_backend(tts, revision):
    """Call only for gfx1152. A failed gate leaves generation untouched."""
    info = platform_info()
    reason = _exclusion(tts, revision, info)
    ensure_runnable_attention()
    if reason:
        yield Selection("official", None, reason, info)
        return
    runner = _Checked(tts)
    talker = runner.talker
    talker._qtt_f2 = True
    talker.generate = runner.generate
    try:
        yield Selection("pred_graph", runner, PROFILE + " / official dynamic cache", info)
    finally:
        talker.generate = runner.original
        del talker._qtt_f2
