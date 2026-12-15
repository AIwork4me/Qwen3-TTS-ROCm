"""Hold real B1 decode QKV fixed. Vary only representation/width, then capture."""

import torch.nn.functional as F
from run import Study, h, sync, torch

# isort: split
# run adds the sibling study to sys.path before qtt is imported.
from qtt import capture_graph

a = Study("width", "vd")
sdpa = F.scaled_dot_product_attention
layers = []


def save(q, k, v, *args, **kw):
    out = sdpa(q, k, v, *args, **kw)
    if q.shape[2] == 1 and k.shape[2] == 269:
        layers.append((q, k, v, kw, out))
    return out


F.scaled_dot_product_attention = save
a.one("vd_short", "B1", "SMOKE", seed=101, limit=3)
F.scaled_dot_product_attention = sdpa
assert len(layers) == 28
out = []
with torch.inference_mode():
    for i, (q, k, v, kw, y) in enumerate(layers):
        assert kw["attn_mask"] is None and kw["enable_gqa"]
        ref = y.contiguous().view(torch.int16)
        row = {"layer": i, "shape": [list(t.shape) for t in (q, k, v)], "scale": kw.get("scale")}
        for n in (0, 269, 270, 288, 320, 384, 512, 1024, 2048):
            pad = max(0, n - 269)
            kk, vv = [F.pad(t.repeat_interleave(2, 1), (0, 0, 0, pad)) for t in (k, v)]
            bias = None if n == 0 else torch.zeros(1, 1, 1, n, dtype=q.dtype, device=q.device)
            if bias is not None:
                bias[..., 269:] = torch.finfo(q.dtype).min

            def calc(q=q, kk=kk, vv=vv, kw=kw, bias=bias):
                return sdpa(q, kk, vv, **dict(kw, enable_gqa=False, attn_mask=bias))

            z = calc()
            item = {
                "different": int((z.contiguous().view(torch.int16) != ref).sum()),
                "max_abs": (z - y).abs().max().item(),
            }
            if n in (269, 512):
                box = []
                graph = capture_graph(lambda box=box, calc=calc: box.append(calc()), reset=box.clear)
                graph.replay()
                sync()
                item["graph_equal_eager"] = torch.equal(box[-1].view(torch.int16), z.view(torch.int16))
            row[str(n)] = item
        out.append(row)
a.data["isolated_attention"] = out
a.data["done"] = True
a.save()
print(
    {n: sum(r[str(n)]["different"] for r in out) for n in (0, 269, 270, 288, 320, 384, 512, 1024, 2048)}
)
h.hard_exit(0)
