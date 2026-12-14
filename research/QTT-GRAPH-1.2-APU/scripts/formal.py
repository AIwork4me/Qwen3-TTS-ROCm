"""One fresh worker per (model, process cluster)."""

import json
import sys

from run import D, GraphRuntime, Study, h, names

KEYS = ("input_sha256", "tokens", "pcm", "decoder_input", "sr", "frames", "last", "kv", "cap")


def exact(x, y):
    return all(x[k] == y[k] for k in KEYS) and x["natural"] and y["natural"]


def choose(kind):
    abl = json.loads((D / (kind + "ablation.json")).read_bytes())
    assert abl["done"]
    by = {(r["scenario"], r["backend"]): r for r in abl["records"] if r["role"] == "ABLATION"}
    refs = [r for (s, b), r in by.items() if b == "B1"]
    assert len(refs) == 2
    for b in ("F4", "F2"):
        pairs = [(ref, by[ref["scenario"], b]) for ref in refs]
        if all(
            exact(x, y) and not y["runtime"]["fallbacks"] and y["runtime"]["replays"] == y["frames"]
            for x, y in pairs
        ):
            return b, abl
    raise RuntimeError("No eligible graph")


def narrow_runtime(tts):
    """Supplemental F4 candidate only. Do not skip a width boundary at prefill."""
    return GraphRuntime(
        tts, "full_graph", buckets=(256, 384, 512, 1024), initial_frames=1, exact_max_cap=1024
    )


def main(kind, q, narrow=False):
    b, abl = choose(kind)
    if narrow:
        b = "F4"
        checks = json.loads((D / (kind + "bands.json")).read_bytes())
        assert checks["done"] and len(checks["records"]) == 2
        for candidate in checks["records"]:
            ref = next(
                r
                for r in abl["records"]
                if r["scenario"] == candidate["scenario"]
                and r["backend"] == "B1"
                and r["role"] == "ABLATION"
            )
            assert exact(ref, candidate) and not candidate["runtime"]["fallbacks"]
    a = Study(("narrow-" if narrow else "formal-") + f"{kind}-{q}", kind)
    for k in ("weights", "generation", "reference"):
        assert a.data.get(k) == abl.get(k)
    rt = narrow_runtime(a.tts) if narrow else GraphRuntime(a.tts, names[b])
    a.one(a.scenes[0], "B1", "SMOKE", seed=777, limit=48)
    # Exercise the same bucket ladder, including both workloads. Force only the
    # warmup's minimum bucket via the runtime hint, then restore default policy.
    for i, sc in enumerate(a.scenes):
        rt.hint_frames = None if narrow or i == 0 or b == "F2" else 400
        prime = a.one(sc, b, "COLD_REQUEST", rt, 777)
        if not prime["runtime"]["captured_this_run_ms"]:
            prime["role"] = "WARMUP"
            a.save()
    rt.hint_frames = None
    if b == "F4":
        caps = {k[0] for k in rt._runners}
        required = {
            int(k.split("cap")[1].split("_")[0])
            for r in abl["records"]
            if r["backend"] == b
            for k in r["runtime"]["captured_this_run_ms"]
        }
        if narrow:
            required = {384, 512} if kind == "vd" else {256, 384, 512, 1024}
        for cap in sorted(required - caps):
            rt._runner(cap, next(iter(rt._pred.values())))
        a.data["primed"] = rt.stats["capture_ms"].copy()
    for rep in range(3):
        for j, s in enumerate(a.scenes):
            rows = []
            seed = h.SCEN[s][2] + rep
            order = ["B1", b]
            if (q + j + rep) % 2:
                order.reverse()
            for arm in order:
                rows.append(a.one(s, arm, "FORMAL_BENCHMARK", None if arm == "B1" else rt, seed))
            if not exact(*rows):
                print("DIVERGENCE", s, seed, flush=True)
    a.data["done"] = True
    a.save()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--narrow" in sys.argv)
    h.hard_exit(0)
