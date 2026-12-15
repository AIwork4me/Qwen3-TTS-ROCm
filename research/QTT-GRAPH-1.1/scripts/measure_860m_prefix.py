"""Bounded diagnostic using the 1.1-S vd_short prompt. No waveform decoding."""

import argparse
import functools
import json
import os
import re
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import probe_studio as probe
import qtt_runtime as qtt
import torch
from qwen_tts import Qwen3TTSModel


def prompt():
    data = json.loads(
        (Path(__file__).resolve().parents[2] / "QTT-GRAPH-1.0/configs/f01_assets.json").read_text("utf-8")
    )
    terms = data["pronunciation_dictionary_v1_8_0"]
    text = data["texts"]["casting_short_vd"]["display_text"]
    bound = r"(?<![A-Za-z0-9_.+-]){}(?![A-Za-z0-9_.+-])"
    repl = terms["replacements"]
    pattern = "(?:" + "|".join(map(re.escape, sorted(repl, key=len, reverse=True))) + ")"
    text = re.sub(bound.format(pattern), lambda m: repl[m[0]], text)
    for k, v in terms["verified_prosody_rules"].items():
        text = re.sub(bound.format(re.escape(k)), v, text)
    return text, data["voice_description_v4_0"]


class StopBeforeDecode(Exception):
    pass


def run_one(tts, call, runtime, frames):
    tok = tts.model.speech_tokenizer
    pred = tts.model.talker.code_predictor
    original_decode = tok.decode
    captured = []
    spans = []
    before = runtime.stats["replays"] if runtime else 0

    def observe(*args, **kw):
        batch = args[0] if args else kw["x"]
        captured.append(batch[0]["audio_codes"].detach().clone())
        raise StopBeforeDecode()

    with runtime or nullcontext():
        generate = pred.generate

        @functools.wraps(generate)
        def timed(*args, **kw):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            t = time.perf_counter()
            result = generate(*args, **kw)
            host = time.perf_counter() - t
            end.record()
            spans.append((start, end, host))
            return result

        tok.decode = observe
        pred.generate = timed
        try:
            torch.manual_seed(101)
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                call(max_new_tokens=frames + 1)
            except StopBeforeDecode:
                pass
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
        finally:
            pred.generate = generate
            tok.decode = original_decode
    codes = captured[0].cpu().numpy()
    row = {
        "frames": len(codes),
        "codes": probe.digest(codes),
        "wall_ms_frame": 1000 * elapsed / len(codes),
        "pred_calls": len(spans),
        "pred_stream_ms_frame": sum(a.elapsed_time(b) for a, b, _ in spans) / len(codes) if spans else None,
        "pred_host_ms_frame": sum(h for _, _, h in spans) * 1000 / len(codes) if spans else None,
        "replays": runtime.stats["replays"] - before if runtime else 0,
        "fallbacks": list(runtime.stats["fallbacks"]) if runtime else [],
    }
    if len(codes) != frames or row["fallbacks"] or (runtime and row["replays"] != frames):
        raise RuntimeError(row)
    return row, codes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    info = qtt.platform_info()
    if info["gfx"] != "gfx1152":
        raise RuntimeError(info)
    qtt.ensure_runnable_attention()
    revision = probe.REVS["VoiceDesign"]
    model = Qwen3TTSModel.from_pretrained(
        str(Path(os.environ["VDS_MODELS"]) / revision),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    text, style = prompt()
    call = functools.partial(model.generate_voice_design, text=text, instruct=style, language="auto")
    backends = {
        "official": None,
        "pred_graph": qtt.GraphRuntime(model, "pred_graph"),
        "full_graph": qtt.GraphRuntime(model, "full_graph"),
    }
    rows = []
    for name, rt in backends.items():
        run_one(model, call, rt, 5)
        print("primed", name, flush=True)
    for name in [*backends, *reversed(backends)]:
        row, codes = run_one(model, call, backends[name], 24)
        if not rows:
            ref = codes
        diff = np.argwhere(ref != codes)
        row.update(backend=name, first_diff=diff[0].tolist() if diff.size else None)
        rows.append(row)
        print(row, flush=True)
        args.out.write_text(
            json.dumps({"info": info, "revision": revision, "rows": rows}, indent=2) + "\n", "utf-8"
        )


if __name__ == "__main__":
    main()
