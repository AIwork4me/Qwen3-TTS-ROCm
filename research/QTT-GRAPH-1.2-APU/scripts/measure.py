"""Profiles are diagnostic only. Stream elapsed time includes waits for host submission."""

import functools
import gzip
import json
import sys
from contextlib import contextmanager

from run import D, GraphRuntime, Study, clock, h, names, sync, torch
from torch.profiler import ProfilerActivity, profile, record_function

# isort: split
# run adds the sibling study to sys.path before qtt is imported.
from qtt import PredictorRunner, TalkerStepRunner

b = sys.argv[1]
a = Study("prof" + b, "vd")
tk = a.tts.model.talker
pred = tk.code_predictor
rt = GraphRuntime(a.tts, names[b]) if b in names else None
s = "vd_short"
a.one(s, b, "SMOKE", rt, 777, 8)
events = []
paired = []
restores = []
tracing = False
in_trace = False
frame_count = 0
pred_calls = 0


@contextmanager
def span(label):
    global frame_count, in_trace
    frame = label in ("talker_frame", "static_frame", "full_replay")
    if frame:
        frame_count += 1
    trace_this = tracing and frame and frame_count == 3
    if trace_this:
        prof = profile(activities=[ProfilerActivity.CPU])
        prof.start()
        in_trace = True
    if in_trace:
        scope = record_function("APU/" + label)
        scope.__enter__()
    if not tracing:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        row = {"label": label, "frame": frame_count, "begin": clock()}
        events.append(row)
    try:
        yield
    finally:
        if not tracing:
            row["end"] = clock()
            end.record()
            paired.append((row, start, end))
        if in_trace:
            scope.__exit__(None, None, None)
        if trace_this:
            prof.stop()
            in_trace = False
            file = D / (b + ".trace.json")
            prof.export_chrome_trace(str(file))
            with gzip.open(str(file) + ".gz", "wb") as g:
                g.write(file.read_bytes())
            ops = {
                k.key: {
                    "count": k.count,
                    "self_us": k.self_cpu_time_total,
                    "inclusive_us": k.cpu_time_total,
                }
                for k in prof.key_averages()
            }
            (D / (b + "-operators.json")).write_text(json.dumps(ops, indent=1))


def wrap(obj, attr, label):
    orig = getattr(obj, attr)

    @functools.wraps(orig)
    def observe(*args, **kw):
        global pred_calls
        name = label
        if (
            name == "talker_frame"
            and kw.get("inputs_embeds") is not None
            and kw["inputs_embeds"].shape[1] > 1
        ):
            name = "prefill"
        if name == "pred_step":
            pred_calls += 1
            if not in_trace:
                return orig(*args, **kw)
        with span(name):
            return orig(*args, **kw)

    setattr(obj, attr, observe)
    restores.append((obj, attr, orig))


wrap(tk, "forward", "talker_frame")
wrap(pred, "forward", "pred_step")
wrap(pred, "generate", "predictor")
wrap(a.tts.model.speech_tokenizer, "decode", "codec")
wrap(TalkerStepRunner, "step_eager", "static_frame")
wrap(PredictorRunner, "run_eager", "static_predictor")
wrap(torch.cuda.CUDAGraph, "replay", "full_replay" if b == "F4" else "predictor_replay")
r = a.one(s, b, "PROFILE", rt, 101, 17)
sync()
first = events[0]["begin"]
for row, start, end in paired:
    row["stream_ms"] = start.elapsed_time(end)
    row["host_ms"] = 1000 * (row["end"] - row["begin"])
    row["start_ms"] = 1000 * (row.pop("begin") - first)
    del row["end"]
a.data["events"] = events
a.data["predictor_forward_calls"] = pred_calls
a.data["frame_count"] = frame_count
a.save()
frame_count = 0
tracing = True
a.one(s, b, "PROFILE", rt, 101, 6)
for obj, attr, orig in reversed(restores):
    setattr(obj, attr, orig)
a.data["done"] = True
a.save()
h.hard_exit(0)
