"""Reuse the T1–9 probes and test sampling, order, L2 and RNG with native PCM and observed EOS."""

import sys
from run import Study, D, GraphRuntime, names, h, setup, np
from formal import exact


def verify():
    mode = sys.argv[1]
    if mode == "trajectory":
        import verify_graph as vg

        setup("B1")
        vg.EV = str(D)
        sys.argv = [vg.__file__, "--official-only"]
        return vg.main()
    a = Study(mode, "vd")
    s, t = a.scenes
    tests = a.data["checks"] = {}

    def gen(b="B1", rt=None, sc=s, seed=301, limit=None, **kw):
        rt = rt or (GraphRuntime(a.tts, names[b]) if b in names else None)
        return a.one(sc, b, "FIXED_TRAJECTORY" if limit else "DEBUG", rt, seed, limit, **kw)

    def compare(tag, x, y, fallback=False):
        z = y["runtime"]
        ok = (
            exact(x, y)
            if x["natural"]
            else all(
                x[k] == y[k] for k in ("input_sha256", "tokens", "pcm", "sr", "frames", "last", "cap")
            )
        )
        if bool(z.get("fallbacks")) != fallback or x["rng"] != y["rng"]:
            ok = False
        tests[tag] = dict(ok=ok, ids=[x["id"], y["id"]])
        if not ok:
            c, d = [np.load(D / (r["id"] + ".npz"))["tokens"] for r in (x, y)]
            n = min(len(c), len(d))
            diff = np.argwhere(c[:n] != d[:n])
            tests[tag]["first_token_difference"] = (
                diff[0].tolist() if len(diff) else [n, 0] if len(c) != len(d) else None
            )
        a.save()
        print(tag, ok, flush=True)

    if mode == "fallback":
        clean = gen()
        cont = gen(seed=None)
        assert clean["natural"] and cont["natural"]
        for key, cap in (("pre", 256), ("growth", 384), ("capture", 2048)):
            rt = GraphRuntime(
                a.tts,
                "full_graph",
                buckets=(384, 512, 1024, 2048),
                initial_frames=16,
                exact_max_cap=cap,
            )
            g = gen("F4", rt)
            f = key != "capture"
            compare(key, clean, g, f)
            if f:
                tests[key]["restored"] = rt.stats.get("fallback_rng_restored")
                tests[key]["ok"] &= (
                    rt.stats.get("fallback_rng_restored") == 1
                    and (rt.stats["replays"] > 0) == (key == "growth")
                    and any(
                        "exceeds the exact-attention graph limit" in m for m in rt.stats["fallbacks"]
                    )
                )
            compare(key + "-continuation", cont, gen(seed=None))
        # graph -> graph without reseeding
        rt = GraphRuntime(a.tts, "full_graph")
        compare("fresh", clean, gen("F4", rt))
        compare("no-reseed", cont, gen("F4", rt, seed=None))
        rt = GraphRuntime(a.tts, "pred_graph")
        compare("F2-capture", clean, gen("F2", rt))
        compare("F2-continuation", cont, gen("F2", rt, seed=None))
        # Inject one unsupported predictor call after ten real replays. The
        # guard fires before sampling. The next prediction resumes the graph.
        from qtt import UnsupportedGraph

        rt = GraphRuntime(a.tts, "pred_graph")
        original = rt._pred_runner

        def guarded(kw):
            if rt.stats["requests"] == 11:
                raise UnsupportedGraph("diagnostic refusal before predictor draw")
            return original(kw)

        rt._pred_runner = guarded
        compare("F2-refusal", clean, gen("F2", rt), True)
        tests["F2-refusal"]["ok"] &= rt.stats["replays"] == clean["frames"] - 1
        compare("F2-after-refusal", cont, gen("F2", rt, seed=None))
    if mode == "sampling":
        from verify_sampling import VOICE2

        cases = [
            dict(),
            dict(sc=t, seed=302),
            dict(),
            dict(desc=VOICE2),
            dict(params={"temperature": 0.7}),
            dict(params={"subtalker_temperature": 0.7}),
        ]
        refs = [gen(limit=48, **case) for case in cases]
        for b in names:
            rt = GraphRuntime(a.tts, names[b])
            for i, case in enumerate(cases):
                compare(b + str(i), refs[i], gen(b, rt, limit=48, **case))
        for order in ("42", "242", "424"):
            for i, digit in enumerate(order):
                rt = GraphRuntime(
                    a.tts,
                    names["F" + digit],
                    buckets=(1024, 2048) if order == "424" and i == 2 else (512, 1024, 2048),
                )
                compare(order + "-" + str(i), refs[0], gen("F" + digit, rt, limit=48))
    if mode == "boundary":
        base = gen(sc="vd_long", seed=112, limit=1100)
        rt = GraphRuntime(a.tts, "full_graph", hint_frames=1100)
        compare("cap2048", base, gen("F4", rt, "vd_long", 112, 1100))
        # Force a capacity refusal with the long prompt before any graph replay.
        rt = GraphRuntime(a.tts, "full_graph", hint_frames=1100, exact_max_cap=1024)
        compare("long-refusal", base, gen("F4", rt, "vd_long", 112, 1100), True)
    a.data["done"] = True
    a.save()
    return int(not tests or not all(v["ok"] for v in tests.values()))


if __name__ == "__main__":
    h.hard_exit(verify())
