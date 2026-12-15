"""CPU profiler verifies actual ATen dispatch. Exercise real inputs again under capture."""

import functools
import sys
import traceback

from run import D, Study, h, json, setup, sync, torch

# isort: split
# run adds the sibling study to sys.path before qtt is imported.
import torch.nn.functional as F
from qtt import capture_graph
from torch.profiler import ProfilerActivity, profile

b = sys.argv[1]
setup(b)
rows = []
phase = "model"
revisit = {}
sdpa = F.scaled_dot_product_attention


def probe(label, func):
    row = {"key": label}
    rows.append(row)
    try:
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            x = func()
            sync()
        row["ops"] = [e.key for e in prof.key_averages() if "attention" in e.key or "softmax" in e.key]
        row["finite"] = bool(x.isfinite().all())

        def run():
            nonlocal output
            output = func()

        output = None
        g = capture_graph(run)
        g.replay()
        sync()
        row["replay_equal"] = torch.equal(output.view(torch.uint8), x.view(torch.uint8))
    except (RuntimeError, ValueError, NotImplementedError):
        row["error"] = traceback.format_exc()
        traceback.print_exc()
    print(row, flush=True)
    (D / (b + "-ops.json")).write_text(json.dumps(rows, indent=1))


for dt in (torch.bfloat16, torch.float16):
    for n, m, mask in ((64, 64, False), (2, 2, False), (1, 100, False), (1, 512, True)):
        q = torch.randn(1, 16, n, 128, dtype=dt, device="cuda")
        k = torch.randn(1, 16 if mask else 8, m, 128, dtype=dt, device="cuda")
        bias = torch.zeros(1, 1, n, m, device="cuda", dtype=dt) if mask else None
        if mask:
            bias[:, :, :, 200:] = torch.finfo(dt).min
        probe(
            f"{dt}-{n}-{m}-mask={mask}",
            functools.partial(sdpa, q, k, k, attn_mask=bias, is_causal=n > 1, enable_gqa=not mask),
        )

a = Study("dispatch" + b, "vd", b)
tokenizer = a.tts.model.speech_tokenizer
orig = tokenizer.decode


def codec(*args, **kw):
    global phase
    phase = "codec"
    return orig(*args, **kw)


@functools.wraps(sdpa)
def track(q, k, v, *args, **kw):
    key = f"{phase}-{q.dtype}-{list(q.shape)}-{list(k.shape)}-{kw.get('attn_mask') is not None}"
    if key not in revisit:
        revisit[key] = functools.partial(sdpa, q, k, v, *args, **kw)
    return sdpa(q, k, v, *args, **kw)


tokenizer.decode = codec
F.scaled_dot_product_attention = track
try:
    a.one("vd_short", b, "SMOKE", seed=101, limit=3)
except (RuntimeError, ValueError, NotImplementedError):
    traceback.print_exc()
finally:
    F.scaled_dot_product_attention = sdpa
for key, fn in revisit.items():
    probe(key, fn)
h.hard_exit(0)
