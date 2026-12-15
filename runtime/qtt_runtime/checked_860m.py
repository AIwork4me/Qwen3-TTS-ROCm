"""Narrow opt-in for the locally verified 860M stack. One isolated serial worker."""

from contextlib import contextmanager
from weakref import proxy

import torch
from transformers import DynamicCache
from transformers.generation.utils import GenerationMixin

from . import Selection, UnsupportedGraph, ensure_runnable_attention, platform_info
from .gemv_860m import kernel
from .gfx1152 import _exclusion, _restore, _state, _supports, predictor_backend
from .gfx1152_f4 import Aligned

PROFILE = "860m-f4-v1"


class ReplayCheck:
    """Check the first complete decode step after each bind or growth."""

    def __init__(self, runner, stats):
        self.runner = proxy(runner)
        self.stats = stats
        self.graph = runner.graph
        self.armed = True

    def reference(self):
        r = self.runner
        n = int(r.ctrl[1].item())
        t = int(r.t_max.item())
        kv = DynamicCache()
        for i, layer in enumerate(r.cache.layers):
            kv.update(layer.keys[:, :, :n].contiguous(), layer.values[:, :, :n].contiguous(), i)
        return r.tk(
            input_ids=r.ctrl[:1].view(1, 1),
            attention_mask=torch.ones((1, n + 1), device=r.dev, dtype=torch.long),
            past_key_values=kv,
            cache_position=r.ctrl[1:2],
            past_hidden=r.hidden,
            trailing_text_hidden=r.trail[:t].transpose(0, 1),
            tts_pad_embed=r.trail[t : t + 1],
            generation_step=n - int(r.l0.item()),
            subtalker_dosample=True,
            subtalker_top_k=50,
            subtalker_top_p=1.0,
            subtalker_temperature=0.9,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

    def replay(self):
        if not self.armed:
            return self.graph.replay()
        r = self.runner
        step = int(r.ctrl[1].item()) - int(r.l0.item())
        with torch.random.fork_rng(devices=[0]):
            expected = self.reference()
            after = _state()
        self.graph.replay()
        if (
            not torch.equal(r.codes[step : step + 1], expected.hidden_states[1])
            or not torch.equal(r.hidden, expected.past_hidden)
            or not torch.equal(r.logits, expected.logits)
            or not all(torch.equal(x, y) for x, y in zip(after, _state(), strict=True))
        ):
            raise UnsupportedGraph("F4 step or RNG mismatch")
        self.stats["frame_checks"] += 1
        self.armed = False


class CheckedF4(Aligned):
    def __init__(self, tts):
        super().__init__(tts, vector=True, grouped=True)
        self.stats.update(profile=PROFILE, frame_checks=0)
        self.disabled = False

    def _runner(self, cap, pred):
        r = super()._runner(cap, pred)
        if not isinstance(r.graph, ReplayCheck):
            r.graph = ReplayCheck(r, self.stats)
        r.graph.armed = True
        return r

    def _generate(self, *args, **kw):
        if self.disabled or args or not _supports(kw):
            self.stats["fallbacks"].append("F4 disabled" if self.disabled else "unsupported request")
            return GenerationMixin.generate(self.talker, *args, **kw)
        return super()._generate(*args, **kw)

    def _loop(self, pre):
        # The core handles the full official retry. Also restore the CPU RNG.
        rng = _state()
        try:
            return super()._loop(pre)
        except UnsupportedGraph:
            _restore(rng)
            self.disabled = True
            raise


@contextmanager
def backend(tts, revision):
    info = platform_info()
    reason = _exclusion(tts, revision, info)
    ensure_runnable_attention()
    if reason:
        yield Selection("official", None, reason, info)
        return
    if torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() or torch.cuda.current_device() != 0:
        yield Selection("official", None, "unexpected reduction or device", info)
        return
    try:
        for k in (1024, 2048, 3072, 6144):
            kernel(k)
    except (ImportError, FileNotFoundError, AttributeError, OSError, RuntimeError) as error:
        with predictor_backend(tts, revision) as fallback:
            fallback.reason = f"F4 compiler unavailable ({type(error).__name__}), using F2"
            yield fallback
        return
    with CheckedF4(tts) as runtime:
        yield Selection("full_graph", runtime, PROFILE + " / aligned value product + BF16 GEMV", info)
