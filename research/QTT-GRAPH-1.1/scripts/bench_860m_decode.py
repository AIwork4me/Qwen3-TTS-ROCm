"""Isolate the public examples' waveform decoding. Keep generated code tensors outside Git."""

import argparse
import json
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import probe_studio as probe
import qtt_runtime as qtt
import torch
from qtt_runtime import miopen_860m
from qtt_runtime.checked_860m import CheckedF4
from qwen_tts import Qwen3TTSModel
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer


class Captured(Exception):
    pass


def collect(model_dir, cache):
    from studio.domain import blank
    from studio.engine import DICT, EXAMPLE, spec

    tts = Qwen3TTSModel.from_pretrained(
        str(model_dir), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    text = spec(EXAMPLE["text"], DICT)["spoken_text"]

    def save(*args, **kw):
        v = (args[0] if args else kw["x"])[0]["audio_codes"]
        torch.save(v.cpu(), cache / f"{index}.pt")
        raise Captured()

    with patch.object(tts.model.speech_tokenizer, "decode", save), CheckedF4(tts) as rt:
        for index in range(3):
            torch.manual_seed(3185854025 + index)
            try:
                tts.generate_voice_design(text=text, instruct=EXAMPLE["description"], **blank()["params"])
            except Captured:
                pass
            if rt.stats["fallbacks"]:
                raise RuntimeError(rt.stats["fallbacks"])


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["collect", "stock", "fast", "immediate"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--trace", action="store_true", help="trace layer hashes in a separate untimed run")
    args = p.parse_args()
    if (args.mode == "fast") != (os.getenv("MIOPEN_FIND_MODE") == "FAST"):
        p.error("Set MIOPEN_FIND_MODE=FAST before Python only for the rejected fast diagnostic")
    qtt.ensure_runnable_attention()
    folder = args.cache
    folder.mkdir(parents=True, exist_ok=True)
    model_dir = Path(os.environ["VDS_MODELS"]) / probe.REVS["VoiceDesign"]
    if args.mode == "collect":
        collect(model_dir, folder)
        return
    tok = Qwen3TTSTokenizer.from_pretrained(
        str(model_dir / "speech_tokenizer"),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    refs = json.loads(
        (Path(__file__).resolve().parents[1] / "evidence/gfx1152-f2/casting-control.json").read_text()
    )["rows"]
    layers = []

    def trace(mod, inputs, result):
        x = inputs[0]
        layers.append(
            [
                len(layers),
                type(mod).__name__,
                list(x.shape),
                list(mod.weight.shape),
                mod.stride,
                mod.dilation,
                mod.groups,
                probe.digest(x.view(torch.uint16).cpu().numpy()),
                probe.digest(result.view(torch.uint16).cpu().numpy()),
            ]
        )
        print("layer", len(layers) - 1, flush=True)

    if args.trace:
        for mod in tok.model.modules():
            if isinstance(mod, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
                mod.register_forward_hook(trace)
    state = SimpleNamespace(stats={}, decode_ready=True)
    # The isolated decoder study excludes handle setup. The paired harness
    # leaves it on the critical path where it can overlap generation.
    prepared = threading.Event()
    original_prepare = miopen_860m.prepare

    def setup(*a):
        try:
            return original_prepare(*a)
        finally:
            prepared.set()

    ctx = miopen_860m.decoder(tok, state) if args.mode == "immediate" else nullcontext()
    seq = [0, 0] if args.mode == "stock" else [0, 0, 1, 2, 0]
    rows = []
    with patch.object(miopen_860m, "prepare", setup), ctx:
        if args.mode == "immediate" and not prepared.wait(timeout=60):
            raise RuntimeError("MIOpen setup unavailable")
        for idx in [0] if args.trace else seq:
            before = state.stats.get("immediate_convs", 0)
            v = torch.load(folder / f"{idx}.pt", map_location="cpu", weights_only=True).to("cuda")
            torch.cuda.synchronize()
            begin = time.perf_counter()
            audio, sr = tok.decode([{"audio_codes": v}])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            h = probe.digest(audio[0])
            row = {
                "index": idx,
                "seconds": elapsed,
                "rate": sr,
                "pcm": h,
                "exact": h == refs[idx]["pcm_f32_sha256"],
            }
            print(row, flush=True)
            rows.append(row)
            if args.mode != "fast" and not row["exact"]:
                raise RuntimeError("waveform mismatch")
            if args.mode == "immediate" and state.stats["immediate_convs"] - before != 8:
                raise RuntimeError("expected eight accelerated convolutions")
    suffix = "-layers" if args.trace else ""
    (folder / f"{args.mode}{suffix}.json").write_text(
        json.dumps(layers if args.trace else rows, indent=2) + "\n", "utf8"
    )


if __name__ == "__main__":
    run()
