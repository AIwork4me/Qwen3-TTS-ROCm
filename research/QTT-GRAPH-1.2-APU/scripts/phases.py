"""Synchronized phase diagnostics, not formal performance."""

import functools
import sys

from run import Study, clock, h, sync

kind = sys.argv[1]
a = Study(kind + "phases", kind)
tk = a.tts.model.talker
codec = a.tts.model.speech_tokenizer
marks = {}


def instrument(obj, attr, name):
    orig = getattr(obj, attr)

    @functools.wraps(orig)
    def call(*args, **kw):
        if name == "prefill" and "prefill" in marks:
            return orig(*args, **kw)
        sync()
        t = clock()
        result = orig(*args, **kw)
        sync()
        marks[name] = clock() - t
        return result

    setattr(obj, attr, call)


instrument(tk, "forward", "prefill")
instrument(tk, "generate", "generation")
instrument(codec, "decode", "codec")
for s in a.scenes + (["vd_long"] if kind == "vd" else []):
    marks.clear()
    r = a.one(s, "B1", "PROFILE", seed=h.SCEN[s][2], limit=4096 if s == "vd_long" else None)
    r["phases_s"] = {
        "prefill": marks["prefill"],
        "decode": marks["generation"] - marks["prefill"],
        "codec": marks["codec"],
        "other": r["wall_s"] - marks["generation"] - marks["codec"],
    }
    a.save()
a.data["done"] = True
a.save()
h.hard_exit(0)
