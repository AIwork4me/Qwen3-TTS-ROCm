"""Supplemental width diagnosis. Never used to select formal seeds or rerank backends."""

from run import D, Study, GraphRuntime, h, torch, setup, json
from formal import exact
from torch.nn.functional import scaled_dot_product_attention as sdpa


@torch.inference_mode()
def sweep():
    # Synthetic controls exercise all valid KV lengths, independently of free sampling.
    # Probe up to 1024 with the same first query and valid prefix per test.
    setup("B1")
    out = {}
    for seed in (231, 232):
        torch.manual_seed(seed)

        def rand(h, n):
            return torch.randn((1, h, n, 128), device="cuda", dtype=torch.bfloat16)

        q, k, v = rand(16, 1), rand(8, 1024), rand(8, 1024)
        kk, vv = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
        widths = (
            224,
            256,
            288,
            320,
            352,
            384,
            416,
            448,
            480,
            511,
            512,
            576,
            640,
            704,
            768,
            832,
            896,
            960,
            1024,
        )
        results = {}
        for n in range(201, 1025):
            ref = sdpa(q, k[:, :, :n].contiguous(), v[:, :, :n].contiguous(), enable_gqa=True)
            tests = {}
            for cap in sorted({n, next(c for c in widths if c >= n), 512 if n <= 512 else 1024}):
                mask = torch.zeros(1, 1, 1, cap, device="cuda", dtype=q.dtype)
                mask[..., n:] = torch.finfo(q.dtype).min
                z = sdpa(q, kk[:, :, :cap].contiguous(), vv[:, :, :cap].contiguous(), attn_mask=mask)
                tests[cap] = int((ref.view(torch.int16) != z.view(torch.int16)).sum())
            results[n] = tests
        out[seed] = results
    (D / "bands.json").write_text(json.dumps(out))
    failed = [
        n
        for n in range(201, 1025)
        if any(d[n][next(c for c in widths if c >= n)] for d in out.values())
    ]
    print("padded mismatches", len(failed), failed[:30], flush=True)
    if failed:
        return
    # Even a clean synthetic sweep is not a qualification. Check complete natural outputs.
    for kind in ("vd", "base"):
        a = Study(kind + "bands", kind)
        refs = json.loads((D / (kind + "ablation.json")).read_bytes())["records"]
        rt = GraphRuntime(a.tts, "full_graph", buckets=widths, initial_frames=1, exact_max_cap=1024)
        for sc in a.scenes:
            ref = next(
                r
                for r in refs
                if r["scenario"] == sc and r["backend"] == "B1" and r["role"] == "ABLATION"
            )
            rec = a.one(sc, "F4", "DEBUG", rt, h.SCEN[sc][2])
            print(sc, exact(ref, rec))
        a.data["done"] = True
        a.save()


if __name__ == "__main__":
    sweep()
    h.hard_exit(0)
