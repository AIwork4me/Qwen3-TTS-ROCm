"""One supplementary same-process contrast after the static width correction."""

import sys

from formal import exact
from run import GraphRuntime, Study, h, names

kind = sys.argv[1]
a = Study(kind + "matched", kind)
rts = {
    b: GraphRuntime(
        a.tts, names[b], buckets=(256, 384, 512, 1024), initial_frames=1, exact_max_cap=1024
    )
    for b in ("F1", "F2", "F4")
}
# Prime both speaker-specific initial width and all growth transitions before the contrasts.
for b, rt in rts.items():
    a.one(a.scenes[1], b, "WARMUP", rt, 777)
a.one(a.scenes[0], "B1", "SMOKE", None, 777, 48)
for j, s in enumerate(a.scenes):
    rows = {}
    order = ["B1", "F1", "F2", "F4"]
    if j:
        order.reverse()
    for b in order:
        rows[b] = a.one(s, b, "MATCHED_ABLATION", rts.get(b), h.SCEN[s][2])
    ok = all(
        exact(rows["B1"], r)
        and not r["runtime"].get("fallbacks")
        and not r["runtime"].get("captured_this_run_ms")
        for r in rows.values()
    )
    print(s, ok, flush=True)
a.data["done"] = True
a.save()
h.hard_exit(0)
