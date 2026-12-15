"""Aligned F4 variant for Windows gfx1152 and qtt_runtime 1.1.0.

Match the effective-length FP32 reduction in the value product after softmax.
The Studio gate is in checked_860m. Only run in an isolated serial worker.
"""

from contextlib import contextmanager, nullcontext

import torch
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import qtt_runtime as qtt


class AlignedStep(qtt.TalkerStepRunner):
    grouped = False

    def layout(self):
        # The live length changes at replay time. Build the permutation on
        # the device once per step, shared by all 28 attention layers.
        if self.cap >= 128:
            n = self.ctrl[1:2] + 1
            bulk = n // 8 * 8
            width = self.cap // 8 * 8
            suffix = self.kp[:7] + bulk
            self.valid = torch.cat((self.kp[:width] < bulk, suffix < n))
            self.order = torch.cat((self.kp[:width], suffix.clamp(max=self.cap - 1)))

    def step(self):
        self.layout()
        super().step()

    def aligned(self, module, query, key, value, attention_mask=None, scaling=None, **kw):
        if (
            query.shape != (1, 16, 1, 128)
            or tuple(key.shape) != (1, 8, self.cap, 128)
            or attention_mask is None
        ):
            raise qtt.UnsupportedGraph("unexpected attention shape")
        # Match SDPA MATH scaling on both operands. Moving the tail before
        # softmax changes its own reduction order and fails the parity test.
        z = scaling**0.5
        if self.grouped:
            # Two adjacent query heads use the same KV head. Keep the
            # two queries as matrix rows instead of duplicating KV data.
            q = query.reshape(8, 2, 128)
            k = key[0]
            mask = attention_mask[0]
        else:
            q, k, mask = query, repeat_kv(key, 2), attention_mask
        logits = (q.float() * z) @ (k.float().transpose(-1, -2) * z) + mask.float()
        p = logits.softmax(-1)
        # Preserve all complete groups of eight, then pad with zero
        # probability before the final 0..7 entries, in the original order.
        probs = p.index_select(-1, self.order) * self.valid
        vv = value.index_select(-2, self.order)
        vv = vv[0] if self.grouped else repeat_kv(vv, 2)
        out = probs @ vv.float()
        return out.to(query.dtype).reshape(1, 1, 16, 128), None

    @contextmanager
    def attention(self):
        if self.cap == 127:
            yield
            return
        name = "qtt_860m_aligned"
        if name in ALL_ATTENTION_FUNCTIONS:
            raise qtt.UnsupportedGraph("attention override already installed")
        ALL_ATTENTION_FUNCTIONS[name] = self.aligned
        config = self.tk.model.config
        prev = config._attn_implementation
        try:
            config._attn_implementation = {"": name}
            if self.tk.code_predictor.config._attn_implementation != "sdpa":
                raise qtt.UnsupportedGraph("predictor must keep sdpa")
            yield
        finally:
            config._attn_implementation = {"": prev}
            del ALL_ATTENTION_FUNCTIONS[name]


class Aligned(qtt.GraphRuntime):
    def __init__(self, tts, vector=False, grouped=False):
        if (
            qtt.__version__ != "1.1.0"
            or qtt.platform_info()["gfx"] != "gfx1152"
            or torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
        ):
            raise qtt.UnsupportedGraph("requires gfx1152 and float32 math SDPA")
        super().__init__(tts, "full_graph")
        self.vector = vector
        self.grouped = grouped

    def _capacity(self, l0, max_frames, done, floor=0):
        # Do not make a 128- or 256-row reduction handle shorter lengths.
        n = max(l0 + done + 1, floor)
        for b in [127, 255, 512, 1024]:
            if n <= b:
                return b
        raise qtt.UnsupportedGraph("KV length > 1024")

    def _runner(self, cap, pred):
        key = (cap, pred.key)
        if key not in self._runners:
            ctx = nullcontext()
            if self.vector:
                from .gemv_860m import projections

                ctx = projections(self.talker)
            with ctx:
                r = AlignedStep(self.talker, cap, pred, attn="official")
                r.grouped = self.grouped
                r.build()
            self.stats["capture_ms"][str(cap)] = round(r.capture_ms, 1)
            self._runners[key] = r
            self.stats["step_attention"][f"cap{cap}"] = "aligned" if cap >= 128 else "official"
        return self._runners[key]
