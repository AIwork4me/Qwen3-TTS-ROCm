"""Direct no-graph control and default official long-form diagnostic. No formal samples."""

import sys

from formal import exact
from run import GraphRuntime, Study, h, names

mode = sys.argv[1]
if mode == "default":
    a = Study("longdefault", "vd", "B0")
    a.one("vd_long", "B0", "DEBUG", seed=104, limit=4096)
else:
    assert mode in ("vd", "base")
    a = Study(mode + "static", mode)
    rts = {
        b: GraphRuntime(
            a.tts, names[b], buckets=(256, 384, 512, 1024), initial_frames=1, exact_max_cap=1024
        )
        for b in ("F0", "F1")
    }
    for b, rt in rts.items():
        a.one(a.scenes[0], b, "SMOKE", rt, 777, 48)
    for j, s in enumerate(a.scenes):
        seed = h.SCEN[s][2]
        ref = a.one(s, "B1", "WARMUP", seed=seed)
        for b in ("F0", "F1") if not j else ("F1", "F0"):
            v = a.one(s, b, "CACHE_CONTROL", rts[b], seed)
            print(
                s,
                b,
                exact(ref, v) and not v["runtime"]["fallbacks"] and not v["runtime"]["replays"],
                flush=True,
            )
a.data["done"] = True
a.save()
h.hard_exit(0)
