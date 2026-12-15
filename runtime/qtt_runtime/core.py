"""qtt.core — HIP-graph accelerated decode for Qwen3-TTS 1.7B (talker + code predictor).

Design (each statement is backed by a test in scripts/verify_graph.py):

* The code-predictor loop is NOT re-implemented. `PredictorRunner.frame` is the
  official HF `_sample` sequence — official forward -> official logits processors ->
  softmax -> multinomial — unrolled for N steps and executed on the official modules
  with the official DynamicCache. It runs eagerly (`run_eager`) or captured into ONE
  HIP graph (`build`). Every shape inside a frame is constant (positions 0..15), so the
  captured kernels see exactly the shapes the official call sees.
* One talker decode step is the decode branch of the official
  `Qwen3TTSTalkerForConditionalGeneration.forward` (codec embedding -> predictor ->
  codec-embedding sum -> trailing text -> official `talker.model` -> codec_head),
  executed on a StaticCache with a 4D additive mask computed on the device.
  transformers 4.57.3 returns an already-4D `attention_mask` as-is, which bypasses
  `eager_mask` (whose `torch.tensor(0.0, device=cuda)` H2D copy makes capture
  impossible) WITHOUT touching the installed transformers. No layer loop is unrolled.
* The outer loop (`GraphRuntime.generate`) takes over exactly where HF `_sample` would
  start: the official `generate()` runs untouched up to the decoding call, with a
  per-instance subclass that intercepts `_sample` and hands over the official
  input_ids / LogitsProcessorList / StoppingCriteriaList / GenerationConfig /
  model_kwargs. Sampling, stopping and the returned GenerateDecoderOnlyOutput follow
  `_sample` line by line.

Numerical status (see evidence/r3): the predictor graph is the official computation
under capture (teacher-forced logits are compared bit-for-bit). The talker graph
attends over a bucket-sized static cache instead of the exact cache length, so its
logits are NOT guaranteed bit-identical to the official path; the deviation is
measured, never assumed.
"""
from __future__ import annotations

import functools
import time
from contextlib import nullcontext
from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers import DynamicCache, StaticCache
from transformers.cache_utils import DynamicLayer
from transformers.generation import GenerateDecoderOnlyOutput
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.utils import GenerationMixin

from .attention import NAME as GQA_ATTENTION, use_attention

__all__ = ["GraphRuntime", "PredictorRunner", "TalkerStepRunner", "UnsupportedGraph",
           "ensure_runnable_attention", "fused_sdpa_usable", "capture_graph", "BUCKETS"]

BUCKETS = (256, 512, 1024, 2048, 4096, 8192)
TRAIL_CAP = 8192          # rows of trailing-text hidden states a static buffer can address


class UnsupportedGraph(Exception):
    """Raised when a request cannot be served by the graphs; the caller must use the
    official path. The reason is recorded in GraphRuntime.stats['fallbacks']."""


# --------------------------------------------------------------------------- #
# platform
# --------------------------------------------------------------------------- #
def fused_sdpa_usable(device=None) -> bool:
    """True if the dispatcher can run a fused (flash / mem-efficient) SDPA kernel on a
    bf16 GQA tensor on this device. On Windows + gfx1100 + torch 2.12.0+rocm7.14.1 both
    fused backends raise hipErrorInvalidValue in plain eager mode (evidence/r1).

    RNG-safe (QGC15 root cause): the probe tensors come from a PRIVATE generator, so
    probing never perturbs the default CUDA generator — callers that seed before
    installing a backend keep their stream (torch.randn on the default generator here
    used to shift every subsequent same-seed draw)."""
    device = device or torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device)
    g.manual_seed(20261213)
    q = torch.randn(1, 16, 4, 128, device=device, dtype=torch.bfloat16, generator=g)
    k = torch.randn(1, 8, 4, 128, device=device, dtype=torch.bfloat16, generator=g)
    try:
        o = F.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=True)
        torch.cuda.synchronize(device)
        return bool(torch.isfinite(o).all())
    except Exception:  # noqa: BLE001 - a broken fused kernel is exactly what we probe for
        try:
            torch.cuda.synchronize(device)
        except Exception:  # noqa: BLE001
            pass
        return False


def ensure_runnable_attention(probe: bool = True) -> dict:
    """Make SDPA runnable: if the fused backends cannot execute, disable them through the
    official PyTorch switches so the dispatcher falls through to the MATH backend. This
    also covers SDPA calls inside the official speech tokenizer."""
    info = {"hip": torch.version.hip, "fused_disabled": False}
    if probe and torch.cuda.is_available() and not fused_sdpa_usable():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        info["fused_disabled"] = True
    info["flash_enabled"] = torch.backends.cuda.flash_sdp_enabled()
    info["mem_efficient_enabled"] = torch.backends.cuda.mem_efficient_sdp_enabled()
    info["math_enabled"] = torch.backends.cuda.math_sdp_enabled()
    return info


# --------------------------------------------------------------------------- #
# capture helper
# --------------------------------------------------------------------------- #
def capture_graph(fn, reset=None, warmup: int = 2):
    """Warm `fn` up on a side stream, then capture it.

    `reset()` runs before every warm-up iteration and before the capture iteration (it
    re-creates Python-side state such as a fresh cache object). Capture is wrapped in
    fork_rng so the eager RNG stream is exactly what it would have been without the
    capture (in-graph multinomial consumes RNG during warm-up / capture)."""
    dev = torch.cuda.current_device()
    with torch.random.fork_rng(devices=[dev]):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                if reset is not None:
                    reset()
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        if reset is not None:
            reset()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
    return g


def fresh_dynamic_cache(num_layers: int, device, dtype) -> DynamicCache:
    """The official DynamicCache with every layer already lazily initialised by an
    empty tensor, so no CPU->device copy can happen inside a capture."""
    c = DynamicCache()
    seed = torch.empty(0, device=device, dtype=dtype)
    for _ in range(num_layers):
        layer = DynamicLayer()
        layer.lazy_initialization(seed)
        c.layers.append(layer)
    return c


def _mask_additive(q: int, kv: int, dtype, device, causal: bool) -> torch.Tensor:
    """[1,1,q,kv] additive mask: 0 where attention is allowed, dtype-min elsewhere.
    Same values transformers' eager_mask produces (0 / finfo(dtype).min)."""
    m = torch.full((1, 1, q, kv), torch.finfo(dtype).min, dtype=dtype, device=device)
    for i in range(q):
        allowed = kv - q + i + 1 if causal else kv
        m[0, 0, i, :allowed] = 0.0
    return m


# --------------------------------------------------------------------------- #
# predictor
# --------------------------------------------------------------------------- #
GRAPH_SAFE_PROCESSORS = {
    "TemperatureLogitsWarper", "TopKLogitsWarper", "TopPLogitsWarper", "MinPLogitsWarper",
    "RepetitionPenaltyLogitsProcessor", "SuppressTokensLogitsProcessor",
    "MinNewTokensLengthLogitsProcessor", "MinLengthLogitsProcessor",
}


class PredictorRunner:
    """The official code-predictor `generate()` loop (HF `_sample`, N steps) as a function
    over the official modules. Eager (`run_eager`) or captured into one graph (`build`)."""

    def __init__(self, pred, gen_kwargs: dict):
        self.pred = pred
        self.dev = pred.device
        self.dtype = pred.dtype
        self.impl = pred.config._attn_implementation
        self.gen_kwargs = {k: v for k, v in gen_kwargs.items()}
        gc, _ = pred._prepare_generation_config(None, **self.gen_kwargs)
        pred._prepare_special_tokens(gc, kwargs_has_attention_mask=False, device=self.dev)
        self.generation_config = gc
        if gc.get_generation_mode() != "sample" and gc.do_sample is not True:
            # greedy is fine (argmax); anything beam-like is not
            if gc.num_beams != 1:
                raise UnsupportedGraph(f"predictor generation mode {gc.get_generation_mode()}")
        if gc._eos_token_tensor is not None or gc.eos_token_id is not None:
            raise UnsupportedGraph("predictor EOS stopping cannot be captured (data-dependent loop)")
        self.processors = pred._get_logits_processor(
            generation_config=gc, input_ids_seq_length=0, encoder_input_ids=None,
            prefix_allowed_tokens_fn=None, logits_processor=LogitsProcessorList(),
            device=self.dev, model_kwargs={})
        unsafe = sorted({type(p).__name__ for p in self.processors} - GRAPH_SAFE_PROCESSORS)
        if unsafe:
            raise UnsupportedGraph(f"predictor logits processors not graph-safe: {unsafe}")
        self.n_steps = int(gc.max_new_tokens)
        self.do_sample = bool(gc.do_sample)
        self.key = (self.impl, tuple(sorted((k, v) for k, v in self.gen_kwargs.items())))
        self.n_layers = len(pred.model.layers)
        E = pred.model.codec_embedding[0].embedding_dim        # talker hidden size (2048)
        V = pred.config.vocab_size                              # 2048
        self.in_buf = torch.zeros(1, 2, E, device=self.dev, dtype=self.dtype)
        self.out_buf = torch.zeros(self.n_steps, device=self.dev, dtype=torch.long)
        self.forced_buf = torch.zeros(self.n_steps, device=self.dev, dtype=torch.long)
        self.logits_buf = torch.zeros(self.n_steps, V, device=self.dev, dtype=torch.float32)
        # official prepare_inputs_for_generation feeds cache_position / position_ids:
        # prefill [0,1]; decode step s at position s+1
        self.cp = [torch.arange(0, 2, device=self.dev) if s == 0
                   else torch.tensor([s + 1], device=self.dev) for s in range(self.n_steps)]
        # attention_mask: sdpa -> None (the official 2D all-ones mask resolves to None in
        # create_causal_mask); eager -> the additive 4D mask eager_mask would have built
        self.am = ([None] * self.n_steps if self.impl == "sdpa" else
                   [_mask_additive(2, 2, self.dtype, self.dev, True)] +
                   [_mask_additive(1, s + 2, self.dtype, self.dev, False) for s in range(1, self.n_steps)])
        self._graphs: dict[str, Any] = {}
        self.capture_ms: dict[str, float] = {}

    # ---- the official loop ------------------------------------------------- #
    def frame(self, inputs_embeds, cache: DynamicCache, forced=None, collect=None, out_buf=None):
        """N official steps. Returns `sequences` [1, N]. If `collect` is given (a
        [N, V] fp32 buffer) it receives each step's raw last-position logits."""
        pred = self.pred
        input_ids = torch.ones((1, 0), dtype=torch.long, device=self.dev)
        tok = None
        for s in range(self.n_steps):
            if s == 0:
                out = pred(inputs_embeds=inputs_embeds, past_key_values=cache, cache_position=self.cp[0],
                           position_ids=self.cp[0].view(1, -1), attention_mask=self.am[0],
                           use_cache=True, output_hidden_states=False)
            else:
                out = pred(input_ids=tok, past_key_values=cache, cache_position=self.cp[s],
                           position_ids=self.cp[s].view(1, -1), attention_mask=self.am[s],
                           generation_steps=s, use_cache=True, output_hidden_states=False)
            logits = out.logits[:, -1, :]
            if collect is not None:
                collect[s].copy_(logits[0].float())
            scores = self.processors(input_ids, logits.to(copy=True, dtype=torch.float32))
            if forced is not None:
                next_tokens = forced[s:s + 1]
            elif self.do_sample:
                next_tokens = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(scores, dim=-1)
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            tok = input_ids[:, -1:]
        if out_buf is not None:
            out_buf.copy_(input_ids)
        return input_ids

    def run_eager(self, inputs_embeds, forced=None, collect=None):
        return self.frame(inputs_embeds, fresh_dynamic_cache(self.n_layers, self.dev, self.dtype),
                          forced=forced, collect=collect)

    # ---- capture ------------------------------------------------------------ #
    def _state(self):
        return {"cache": fresh_dynamic_cache(self.n_layers, self.dev, self.dtype)}

    def build(self, forced: bool = False):
        tag = "forced" if forced else "sample"
        if tag in self._graphs:
            return self._graphs[tag]
        st = self._state()
        t0 = time.perf_counter()
        self._graphs[tag] = capture_graph(
            lambda: self.frame(self.in_buf, st["cache"], self.forced_buf if forced else None,
                               collect=self.logits_buf, out_buf=self.out_buf.view(1, -1)),
            reset=lambda: st.update(cache=fresh_dynamic_cache(self.n_layers, self.dev, self.dtype)))
        self.capture_ms[tag] = round((time.perf_counter() - t0) * 1e3, 1)
        return self._graphs[tag]

    def replay(self, inputs_embeds) -> torch.Tensor:
        """Sampled in-graph. Returns the static `sequences` view [1, N]."""
        g = self._graphs.get("sample") or self.build(False)
        self.in_buf.copy_(inputs_embeds)
        g.replay()
        return self.out_buf.view(1, -1)

    def replay_forced(self, inputs_embeds, forced) -> torch.Tensor:
        g = self._graphs.get("forced") or self.build(True)
        self.in_buf.copy_(inputs_embeds)
        self.forced_buf.copy_(forced)
        g.replay()
        return self.out_buf.view(1, -1)

    def frame_in_graph(self, inputs_embeds, cache, forced=None) -> torch.Tensor:
        """To be called while a graph is being captured (fused talker step). `cache` must
        have been created before the capture started."""
        return self.frame(inputs_embeds, cache, forced, collect=self.logits_buf,
                          out_buf=self.out_buf.view(1, -1))


# --------------------------------------------------------------------------- #
# talker decode step
# --------------------------------------------------------------------------- #
class TalkerStepRunner:
    """One captured talker decode step for a fixed cache capacity."""

    def __init__(self, talker, capacity: int, pred: Optional[PredictorRunner] = None, attn: str = "gqa"):
        """attn: "gqa" = qtt.attention (no K/V expansion; default for the graph) or
        "official" = the model's own attention implementation (verification only: it
        materialises 16-head K/V on every layer, so graph memory grows with capacity)."""
        self.tk = talker
        self.cap = int(capacity)
        self.pred = pred
        self.attn = attn
        dev, dt = talker.device, talker.dtype
        self.dev, self.dtype = dev, dt
        cfg = talker.config
        H, NCG = cfg.hidden_size, cfg.num_code_groups
        self.n_cb = NCG - 1
        self.cache = StaticCache(config=talker.model.config, max_batch_size=1, max_cache_len=self.cap,
                                 device=dev, dtype=dt)
        mcfg = talker.model.config                      # allocate now: `begin()` may run before any
        self.cache.early_initialization(                # `update()` and the buffers must exist outside capture
            1, mcfg.num_key_value_heads, getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads),
            dt, dev)
        self.n_layers = len(self.cache.layers)
        self.ctrl = torch.zeros(2, dtype=torch.long, device=dev)      # [token, cache_position]
        self.l0 = torch.zeros(1, dtype=torch.long, device=dev)
        self.rope_delta = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.t_max = torch.zeros(1, dtype=torch.long, device=dev)
        self.trail = torch.zeros(TRAIL_CAP, 1, H, dtype=dt, device=dev)
        self.hidden = torch.zeros(1, 1, H, dtype=dt, device=dev)
        self.seq_in = torch.zeros(1, self.n_cb, dtype=torch.long, device=dev)
        self.kp = torch.arange(self.cap, device=dev)
        self.zero = torch.zeros((), dtype=dt, device=dev)
        self.neg = torch.full((), torch.finfo(dt).min, dtype=dt, device=dev)
        self.codes = torch.zeros(self.cap, NCG, dtype=torch.long, device=dev)
        self.hid = torch.zeros(self.cap, 1, 1, H, dtype=dt, device=dev)
        self.logits: Optional[torch.Tensor] = None
        self.graph = None
        self.capture_ms: Optional[float] = None
        self.forced = False
        self._pcache: Optional[DynamicCache] = None

    # ---- the official decode branch (Qwen3TTSTalkerForConditionalGeneration.forward) ----
    def step(self):
        tk, ctrl = self.tk, self.ctrl
        input_ids = ctrl[0:1].view(1, 1)
        pos = ctrl[1:2]                                   # cache_position
        step = pos - self.l0                              # generation_step
        last_id_hidden = tk.get_input_embeddings()(input_ids)
        if self.pred is not None:                         # code_predictor.generate(...)
            seq = self.pred.frame_in_graph(torch.cat((self.hidden, last_id_hidden), dim=1), self._pcache,
                                          self.pred.forced_buf if self.forced else None)
        else:
            seq = self.seq_in
        codec_ids = torch.cat((input_ids, seq), dim=-1)
        emb = tk.code_predictor.get_input_embeddings()
        codec_hiddens = torch.cat(
            [last_id_hidden] + [emb[i](seq[..., i:i + 1]) for i in range(self.n_cb)], dim=1)
        inputs_embeds = codec_hiddens.sum(1, keepdim=True)
        # + trailing_text_hidden[:, generation_step] while available, else + tts_pad_embed
        inputs_embeds = inputs_embeds + self.trail[torch.minimum(step, self.t_max)]
        position_ids = (pos + self.rope_delta).view(1, 1).expand(3, 1, 1)
        mask = torch.where(self.kp <= pos, self.zero, self.neg).view(1, 1, 1, self.cap)
        out = tk.model(inputs_embeds=inputs_embeds, attention_mask=mask, position_ids=position_ids,
                       past_key_values=self.cache, use_cache=True, output_hidden_states=False,
                       cache_position=pos)
        h = out.last_hidden_state
        self.hidden.copy_(h)                              # past_hidden for the next step
        self.logits = tk.codec_head(h)
        self.codes.index_copy_(0, step, codec_ids)
        self.hid.index_copy_(0, step, h.unsqueeze(0))

    def step_eager(self):
        """F1 control (QTS01): the `step` body executed eagerly — same StaticCache, same
        device-built 4D mask, same modules and the same op call order — with NO graph
        capture or replay. The predictor runs through `run_eager` (a fresh DynamicCache
        per frame, i.e. exactly the official nested-generate semantics) instead of the
        in-graph static buffers."""
        tk, ctrl = self.tk, self.ctrl
        input_ids = ctrl[0:1].view(1, 1)
        pos = ctrl[1:2]                                   # cache_position
        step = pos - self.l0                              # generation_step
        last_id_hidden = tk.get_input_embeddings()(input_ids)
        if self.pred is not None:
            seq = self.pred.run_eager(torch.cat((self.hidden, last_id_hidden), dim=1))
        else:
            seq = self.seq_in
        codec_ids = torch.cat((input_ids, seq), dim=-1)
        emb = tk.code_predictor.get_input_embeddings()
        codec_hiddens = torch.cat(
            [last_id_hidden] + [emb[i](seq[..., i:i + 1]) for i in range(self.n_cb)], dim=1)
        inputs_embeds = codec_hiddens.sum(1, keepdim=True)
        inputs_embeds = inputs_embeds + self.trail[torch.minimum(step, self.t_max)]
        position_ids = (pos + self.rope_delta).view(1, 1).expand(3, 1, 1)
        mask = torch.where(self.kp <= pos, self.zero, self.neg).view(1, 1, 1, self.cap)
        out = tk.model(inputs_embeds=inputs_embeds, attention_mask=mask, position_ids=position_ids,
                       past_key_values=self.cache, use_cache=True, output_hidden_states=False,
                       cache_position=pos)
        h = out.last_hidden_state
        self.hidden.copy_(h)                              # past_hidden for the next step
        self.logits = tk.codec_head(h)
        self.codes.index_copy_(0, step, codec_ids)
        self.hid.index_copy_(0, step, h.unsqueeze(0))

    def build(self, forced: bool = False):
        """Capture the step. `forced=True` is a verification-only variant in which the
        fused predictor reads `pred.forced_buf` instead of sampling, so a candidate can
        be teacher-forced against an official trajectory."""
        if self.graph is None:
            t0 = time.perf_counter()
            self.forced = forced
            new_cache = (lambda: self.__dict__.update(
                _pcache=fresh_dynamic_cache(self.pred.n_layers, self.dev, self.dtype))) if self.pred else None
            if new_cache is not None:
                new_cache()
            with self.attention():
                self.graph = capture_graph(self.step, reset=new_cache)
            self.capture_ms = round((time.perf_counter() - t0) * 1e3, 1)
            torch.cuda.synchronize()
        return self

    def attention(self):
        """Context selecting this runner's attention flavour. Used around the capture and
        around eager calls to `step()` in tests; only this instance's config object is
        touched and the previous value is always restored."""
        return use_attention(self.tk.model.config, GQA_ATTENTION) if self.attn == "gqa" else nullcontext()

    # ---- request state ------------------------------------------------------ #
    def begin(self, l0: int, past_hidden, rope_deltas, trailing_text_hidden, pad_embed,
              kv: Optional[DynamicCache] = None, rows: int = 0):
        """Bind the runner to a request. `l0` is the prompt length (official generation_step =
        cache_position - l0). The number of valid cache rows is taken from `kv` (the official
        cache, which may already contain decode steps when a test binds mid-trajectory) or from
        `rows` (state already present in this runner's cache)."""
        n = int(kv.layers[0].keys.shape[-2]) if kv is not None else int(rows)
        if max(int(l0), n) >= self.cap:
            raise UnsupportedGraph(f"prompt length {int(l0)} / cached {n} does not fit cache capacity {self.cap}")
        self.l0.fill_(int(l0))
        self.ctrl[1] = n
        self.ctrl[0] = 0
        self.hidden.copy_(past_hidden)
        self.rope_delta.copy_(rope_deltas.reshape(1, 1).to(torch.long))
        T = int(trailing_text_hidden.shape[1])
        if T > TRAIL_CAP:
            raise UnsupportedGraph(f"trailing text longer ({T}) than the static buffer ({TRAIL_CAP})")
        self.trail[:T].copy_(trailing_text_hidden[0].unsqueeze(1))
        self.trail[T] = pad_embed.reshape(1, 1, -1)[0]
        self.t_max.fill_(T)
        if kv is not None:
            for l in range(self.n_layers):
                self.cache.layers[l].keys[:, :, :n].copy_(kv.layers[l].keys)
                self.cache.layers[l].values[:, :, :n].copy_(kv.layers[l].values)

    def copy_state_from(self, other: "TalkerStepRunner", valid: int, frames: int):
        self.l0.copy_(other.l0); self.ctrl.copy_(other.ctrl); self.hidden.copy_(other.hidden)
        self.rope_delta.copy_(other.rope_delta); self.t_max.copy_(other.t_max)
        self.trail.copy_(other.trail); self.seq_in.copy_(other.seq_in)
        for l in range(self.n_layers):
            self.cache.layers[l].keys[:, :, :valid].copy_(other.cache.layers[l].keys[:, :, :valid])
            self.cache.layers[l].values[:, :, :valid].copy_(other.cache.layers[l].values[:, :, :valid])
        self.codes[:frames].copy_(other.codes[:frames])
        self.hid[:frames].copy_(other.hid[:frames])


# --------------------------------------------------------------------------- #
# runtime
# --------------------------------------------------------------------------- #
class _Intercepted(Exception):
    pass


class _StepOut:
    __slots__ = ("logits", "hidden_states")

    def __init__(self, logits, hidden_states):
        self.logits = logits
        self.hidden_states = hidden_states


class _Prepared:
    __slots__ = ("input_ids", "logits_processor", "stopping_criteria", "generation_config", "model_kwargs")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw[k])


class GraphRuntime:
    """Attach graph acceleration to a loaded official `Qwen3TTSModel`.

    backends
      lean_eager    official forwards, HF-prepare + lean `_sample` loop (control)
      pred_graph    official HF talker loop, predictor loop captured (H1)
      talker_graph  lean loop, talker step captured, predictor = official eager generate (H2)
      full_graph    lean loop, predictor frame + talker step captured in ONE graph (H3 / F4)
      hybrid        H4: per request, full_graph when the graphs are already captured or
                    the request is long enough to pay for their capture, else pred_graph

    History: until R3 the fused backends built the predictor's generation config with the
    kwarg names of the talker (subtalker_*) instead of the mapped names the official nested
    call uses (do_sample / top_k / top_p / temperature), so the predictor silently sampled
    with its checkpoint defaults: deterministic, exact compute, but not the official
    distribution (evidence/r3/frames_diag.json first run). Fixed; frames_diag re-run after
    the fix is the reference.
    Anything the graphs cannot serve raises UnsupportedGraph and is served by the
    untouched official path (reason recorded in stats['fallbacks']).
    """
    BACKENDS = ("lean_eager", "pred_graph", "talker_graph", "full_graph", "hybrid", "static_eager")

    def __init__(self, tts, backend: str = "full_graph", buckets=BUCKETS, initial_frames: int = 160,
                 hint_frames: Optional[int] = None, step_attention: str = "auto",
                 break_even_frames: int = 150, hybrid_max_bucket: Optional[int] = None,
                 exact_max_cap: int = 2048, allow_gqa: bool = False):
        if backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}, got {backend!r}")
        if tts.model.tts_model_type not in ("voice_design", "base"):
            raise UnsupportedGraph(f"model type {tts.model.tts_model_type}")
        if step_attention == "gqa" and not allow_gqa:
            # OPEN-2 (QGC07): REJECTED by the quality gate — non bit-exact AND the fused
            # graph's output depends on K/V left in the bucket by the previous request
            # (evidence/r3/state_diag.json X1). Only bounded research diagnostics may opt in.
            raise UnsupportedGraph(
                "step_attention='gqa' is REJECTED by the quality gate (OPEN-2: residual-K/V "
                "state pollution, non bit-exact). Pass allow_gqa=True explicitly in research "
                "diagnostics only; production always uses the exact official attention.")
        self.tts = tts
        self.talker = tts.model.talker
        self.backend = backend
        self.buckets = tuple(sorted(int(b) for b in buckets))
        self.initial_frames = int(initial_frames)
        self.hint_frames = hint_frames
        if step_attention not in ("gqa", "official", "auto"):
            raise ValueError("step_attention must be 'gqa', 'official' or 'auto'")
        # "auto": the exact (official) attention for every bucket up to `exact_max_cap`;
        # larger requests raise UnsupportedGraph (explicit fallback to the official path).
        # exact_max_cap default 2048 = the largest bucket verified bit-exact end to end
        # (T5/T6/T7, verify_sampling L1 with kv<=878). The vd_long formal run (audio ~198 s,
        # kv up to ~3800, bucket 4096) diverged from the official path (2470 -> 2476 frames):
        # at large kv the MATH SDPA reduction order depends on the tensor width, so a
        # bucket-width cache is no longer bit-exact there. Raise it only if you accept a
        # non-bit-exact (Tier B, human-review-pending) long-form regime.
        # The lean GQA attention is NOT qualified: non bit-exact (T5/T6) and its output
        # depends on K/V left in the bucket by the previous request (evidence/r3/state_diag.json
        # X1), which the exact attention is immune to. Measured on gfx1100: the exact
        # attention's graph pool grows ~3.2 MB per cached position (one MIOpen GEMM workspace
        # per call), the GQA one ~0.15 MB (evidence/r3/verify_*.json T6).
        self.step_attention = step_attention
        self.exact_max_cap = int(exact_max_cap)
        # hybrid (H4): the fused step graph is worth its one-time capture only when a
        # request is long enough (or the bucket is already captured); otherwise only the
        # predictor is replayed and the official talker step runs eagerly over the exact
        # cache length. 150 frames ~ (fused capture ~1.5 s) / (official step - graph step)
        self.break_even_frames = int(break_even_frames)
        self.hybrid_max_bucket = hybrid_max_bucket
        self._pred: dict[tuple, PredictorRunner] = {}
        self._runners: dict[tuple, TalkerStepRunner] = {}
        self._installed: list[tuple[object, str, object]] = []
        self.stats = {"requests": 0, "fallbacks": [], "replays": 0, "grows": 0, "lean_frames": 0,
                      "graph_frames": 0, "eager_frames": 0, "capture_ms": {}, "hybrid_decisions": [],
                      "step_attention": {}, "frames_by_attention": {"official": 0, "gqa": 0}}

    # ---- lifecycle ---------------------------------------------------------- #
    def __enter__(self):
        self.install()
        return self

    def __exit__(self, *exc):
        self.remove()

    def install(self):
        if self._installed:
            return self
        installed = getattr(self.talker, "_qtt_graph_runtime", None)
        if installed is not None and installed is not self:
            # OPEN-1 (QGC07): stacked runtimes (predictor-graph wrapper + a second runtime
            # capturing further step graphs) reproduced non-exact draws in
            # evidence/r3/twograph_diag.json variant Y. One runtime at a time, enforced.
            raise UnsupportedGraph(
                "another GraphRuntime is installed on this instance — OPEN-1 unsafe stacking; "
                "remove() it before installing another (one backend per process in production)")
        pred, tk = self.talker.code_predictor, self.talker
        if self.backend in ("pred_graph", "hybrid"):
            orig = pred.generate

            @functools.wraps(orig)
            def generate(*args, **kwargs):
                return self._predictor_generate(orig, *args, **kwargs)

            pred.generate = generate
            self._installed.append((pred, "generate", orig))
        if self.backend != "pred_graph":
            orig = GenerationMixin.generate

            @functools.wraps(orig)
            def generate(*args, **kwargs):
                return self._generate(*args, **kwargs)

            tk.generate = generate
            self._installed.append((tk, "generate", None))
        self.talker._qtt_graph_runtime = self
        return self

    def remove(self):
        for obj, name, orig in reversed(self._installed):
            if orig is None:
                delattr(obj, name)               # back to the class attribute
            else:
                setattr(obj, name, orig)
        self._installed.clear()
        if getattr(self.talker, "_qtt_graph_runtime", None) is self:
            delattr(self.talker, "_qtt_graph_runtime")

    # ---- predictor graphs --------------------------------------------------- #
    def _pred_runner(self, gen_kwargs: dict) -> PredictorRunner:
        key = (self.talker.code_predictor.config._attn_implementation,
               tuple(sorted((k, v) for k, v in gen_kwargs.items())))
        if key not in self._pred:
            self._pred[key] = PredictorRunner(self.talker.code_predictor, gen_kwargs)
        return self._pred[key]

    def _predictor_generate(self, orig, *args, **kwargs):
        """H1: the official HF talker loop keeps running; only the nested predictor call
        is replaced by one replay."""
        self.stats["requests"] += 1
        try:
            if args:
                raise UnsupportedGraph("predictor generate called with positional arguments")
            ie = kwargs.get("inputs_embeds")
            if ie is None or tuple(ie.shape) != (1, 2, self.talker.config.hidden_size):
                raise UnsupportedGraph(f"predictor inputs_embeds {None if ie is None else tuple(ie.shape)}")
            r = self._pred_runner({k: v for k, v in kwargs.items() if k != "inputs_embeds"})
            if r._graphs.get("sample") is None:
                r.build(False)
                self.stats["capture_ms"].setdefault("predictor_graph_ms", r.capture_ms["sample"])
            seq = r.replay(ie)
            self.stats["replays"] += 1
            self.stats["graph_frames"] += 1
            return GenerateDecoderOnlyOutput(sequences=seq, scores=None, logits=None, attentions=None,
                                             hidden_states=None, past_key_values=None)
        except UnsupportedGraph as e:
            self.stats["fallbacks"].append(str(e))
            return orig(*args, **kwargs)

    # ---- taking over from HF _sample ---------------------------------------- #
    def _handover(self, **kwargs):
        """Run the official generate() up to the decoding call and intercept `_sample`."""
        tk = self.talker
        box: dict[str, Any] = {}

        def _sample(self, input_ids, logits_processor, stopping_criteria, generation_config, **model_kwargs):
            box.update(input_ids=input_ids, logits_processor=logits_processor,
                       stopping_criteria=stopping_criteria, generation_config=generation_config,
                       model_kwargs=model_kwargs)
            raise _Intercepted()

        cls = type(tk)
        sub = type(cls.__name__ + "_QttHandover", (cls,), {"_sample": _sample})
        tk.__class__ = sub                       # this instance only; nothing global
        try:
            result = GenerationMixin.generate(tk, **kwargs)
        except _Intercepted:
            result = None
        finally:
            tk.__class__ = cls
        return result, (box or None)

    def _generate(self, *args, **kwargs):
        self.stats["requests"] += 1
        if args:
            return GenerationMixin.generate(self.talker, *args, **kwargs)
        official, box = self._handover(**kwargs)
        if box is None:                          # not a sample-mode call: official ran fully
            return official
        dev = next(self.talker.parameters()).device
        rng_state = torch.cuda.get_rng_state(dev)   # QGC08: a mid-loop fallback must be able to
        try:                                        # reproduce the clean official run of this seed
            return self._loop(_Prepared(**box))
        except UnsupportedGraph as e:
            self.stats["fallbacks"].append(str(e))
            torch.cuda.set_rng_state(rng_state, dev)   # graph replays already consumed philox
            self.stats["fallback_rng_restored"] = self.stats.get("fallback_rng_restored", 0) + 1
            return GenerationMixin.generate(self.talker, **kwargs)

    # ---- the loop (HF _sample, with pluggable step) -------------------------- #
    def _loop(self, pre: _Prepared):
        tk = self.talker
        gc = pre.generation_config
        mk = dict(pre.model_kwargs)
        dev = pre.input_ids.device
        if pre.input_ids.shape[0] != 1:
            raise UnsupportedGraph(f"batch {pre.input_ids.shape[0]} > 1 is not graph-served")
        if gc.num_beams != 1:
            raise UnsupportedGraph("beam search")
        if gc.do_sample is not True:
            # normal VoiceDesign / Base sampling is what was verified bit-exact; greedy decoding
            # was not, so it takes the official path instead of an unverified one
            raise UnsupportedGraph(f"do_sample={gc.do_sample!r}: only sampled generation is verified with the graphs")
        fused = self.backend in ("talker_graph", "full_graph", "static_eager")
        input_ids = pre.input_ids
        unfinished = torch.ones(input_ids.shape[0], dtype=torch.long, device=dev)
        has_eos = any(hasattr(c, "eos_token_id") for c in pre.stopping_criteria)
        mk = tk._get_initial_cache_position(input_ids.shape[1], dev, mk)
        model_inputs = tk.prepare_inputs_for_generation(input_ids, **mk)
        out = tk(**model_inputs, return_dict=True)                     # official prefill
        mk = tk._update_model_kwargs_for_generation(out, mk, is_encoder_decoder=False)
        frames = [(out.hidden_states[0], out.hidden_states[1])]
        runner, l0, k, cap, pred = None, 0, 0, 0, None
        if self.backend in ("full_graph", "hybrid", "static_eager"):
            # exactly the official nested call: code_predictor.generate(max_new_tokens=15,
            # do_sample=subtalker_dosample, top_p=.., top_k=.., temperature=.., ...)
            pred = self._pred_runner({"max_new_tokens": self.talker.config.num_code_groups - 1,
                                      "do_sample": mk["subtalker_dosample"], "top_p": mk["subtalker_top_p"],
                                      "top_k": mk["subtalker_top_k"], "temperature": mk["subtalker_temperature"],
                                      "output_hidden_states": True, "return_dict_in_generate": True})
        l0 = int(model_inputs["inputs_embeds"].shape[1])
        if self.backend == "hybrid":                        # H4 decision, recorded in stats
            expected = max(int(gc.max_length) - 1, 0)      # frames: HF counts the initial token too
            cap = self._capacity(l0, expected, 0)
            fused = (any(k[0] == cap for k in self._runners) or expected >= self.break_even_frames)
            if self.hybrid_max_bucket is not None and cap > self.hybrid_max_bucket:
                fused = False
            self.stats["hybrid_decisions"].append({"l0": l0, "cap": cap, "max_frames": expected, "fused": fused})
        if fused:
            cap = self._capacity(l0, max(int(gc.max_length) - 1, 0), 0)
            runner = self._runner(cap, pred)
            runner.begin(l0, out.past_hidden, tk.rope_deltas, mk["trailing_text_hidden"], mk["tts_pad_embed"],
                         kv=out.past_key_values)
        while True:
            next_tokens = self._draw(pre, input_ids, out.logits[:, -1, :], unfinished, has_eos)
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            unfinished = unfinished & ~pre.stopping_criteria(input_ids, ())
            if bool(unfinished.max() == 0):
                break
            if not fused:
                model_inputs = tk.prepare_inputs_for_generation(input_ids, **mk)
                out = tk(**model_inputs, return_dict=True)
                mk = tk._update_model_kwargs_for_generation(out, mk, is_encoder_decoder=False)
                frames.append((out.hidden_states[0], out.hidden_states[1]))
                self.stats["lean_frames"] += 1
                continue
            # ---- graph step ----
            if l0 + k >= runner.cap:                                   # bucket exhausted -> grow
                new = self._runner(self._capacity(l0, max(int(gc.max_length) - 1, 0), k, floor=runner.cap + 1), runner.pred)
                new.copy_state_from(runner, l0 + k, k)
                runner = new
                self.stats["grows"] += 1
            if runner.pred is None:                                    # H2: official predictor, eager
                ie = torch.cat((runner.hidden, tk.get_input_embeddings()(next_tokens.view(1, 1))), dim=1)
                seq = tk.code_predictor.generate(
                    inputs_embeds=ie, max_new_tokens=runner.n_cb,
                    do_sample=mk["subtalker_dosample"], top_p=mk["subtalker_top_p"], top_k=mk["subtalker_top_k"],
                    temperature=mk["subtalker_temperature"], output_hidden_states=True, return_dict_in_generate=True
                ).sequences
                runner.seq_in.copy_(seq)
            runner.ctrl[0] = int(next_tokens[0])                      # host-visible token (synced by stopping above)
            runner.ctrl[1] = l0 + k
            if self.backend == "static_eager":                        # F1 control: same step, NO graph
                with runner.attention():
                    runner.step_eager()
                self.stats["eager_frames"] += 1
            else:
                runner.graph.replay()
                self.stats["replays"] += 1
                self.stats["graph_frames"] += 1
            self.stats["frames_by_attention"][runner.attn] += 1
            frames.append((((runner.hid[k],), runner.codes[k:k + 1])))   # hid[k] [B,1,H], codes [B,16] as the official output
            out = _StepOut(runner.logits, None)
            k += 1
        return GenerateDecoderOnlyOutput(sequences=input_ids, scores=None, logits=None, attentions=None,
                                         hidden_states=tuple(frames), past_key_values=None)

    @staticmethod
    def _draw(pre: _Prepared, input_ids, last_logits, unfinished, has_eos: bool):
        """Exactly HF `_sample`'s token selection for one step."""
        gc = pre.generation_config
        next_token_logits = last_logits.to(copy=True, dtype=torch.float32, device=input_ids.device)
        scores = pre.logits_processor(input_ids, next_token_logits)
        if gc.do_sample:
            probs = F.softmax(scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(scores, dim=-1)
        if has_eos:
            pad = gc._pad_token_tensor
            next_tokens = next_tokens * unfinished + pad * (1 - unfinished)
        return next_tokens

    # ---- buckets ----------------------------------------------------------- #
    def _capacity(self, l0: int, max_frames: int, done: int, floor: int = 0) -> int:
        """Smallest bucket that can hold the prompt plus the frames still to come. On growth
        (`floor` = exhausted capacity + 1) the next larger bucket is taken, never larger than
        the request can need (l0 + max_frames)."""
        need = l0 + max(self.initial_frames if self.hint_frames is None else int(self.hint_frames * 1.1) + 8,
                        done + 1)
        need = max(need, floor)
        need = min(need, l0 + max_frames)              # never larger than the request can need
        for b in self.buckets:
            if b >= need:
                return b
        return ((need + 63) // 64) * 64                # beyond the largest bucket: explicit, rounded

    def _runner(self, cap: int, pred: Optional[PredictorRunner]) -> TalkerStepRunner:
        attn = self.step_attention
        if attn == "auto":
            if cap > self.exact_max_cap:
                raise UnsupportedGraph(
                    f"cache capacity {cap} exceeds the exact-attention graph limit {self.exact_max_cap}")
            attn = "official"
        single = pred is not None                        # the fused step graph runs the predictor inside
        key = (cap, None if not single else pred.key, attn)
        if key not in self._runners:
            # NOTE: no standalone predictor graph is captured here. Capturing one and then
            # capturing the step graph made the predictor graph's replays deviate from the
            # eager draws (evidence/r3/twograph_diag.json X vs Y); the predictor graph of the
            # pred_graph / hybrid-pred-only path is therefore captured lazily, after any
            # step graph (the order that was verified bit-exact).
            r = TalkerStepRunner(self.talker, cap, pred, attn=attn)
            if self.backend != "static_eager":                        # F1: StaticCache+mask control, no capture
                r.build()
                self.stats["capture_ms"][f"talker_step_cap{cap}_{attn}"] = r.capture_ms
            self._runners[key] = r
            self.stats["step_attention"][f"cap{cap}"] = attn
        return self._runners[key]
