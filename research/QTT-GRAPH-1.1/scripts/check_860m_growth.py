"""Exercise bucket switches, first-step guards and fault recovery with no user workspace."""

import argparse
import functools
import json
import os
from pathlib import Path
from unittest.mock import patch

import probe_studio as probe
import qtt_runtime as qtt
import torch
from qtt_runtime import checked_860m as f4
from qwen_tts import Qwen3TTSModel


class HavePrompt(Exception):
    pass


class HaveCodes(Exception):
    pass


def build_prompt(tts, target):
    """Adjust the length of a synthetic instruction, leaving the speech text fixed."""
    sizes = []

    def size(**kw):
        sizes.append(kw["inputs_embeds"].shape[1])
        raise HavePrompt()

    extra = max(1, target - 44)
    with patch.object(tts.model.talker, "generate", size):
        for _ in range(6):
            style = probe.STYLE + " calm" * extra
            call = functools.partial(
                tts.generate_voice_design, text=probe.TEXT, instruct=style, language="auto", max_new_tokens=13
            )
            try:
                call()
            except HavePrompt:
                pass
            if sizes[-1] == target:
                return call
            extra += target - sizes[-1]
    raise RuntimeError(sizes)


def sample(tts, call):
    data = []

    def observe(*args, **kw):
        batch = args[0] if args else kw["x"]
        data.append(batch[0]["audio_codes"].clone())
        raise HaveCodes()

    with patch.object(tts.model.speech_tokenizer, "decode", observe):
        torch.manual_seed(101)
        try:
            call()
        except HaveCodes:
            pass
    return [
        probe.digest(x.cpu().numpy()) for x in (data[0], torch.get_rng_state(), torch.cuda.get_rng_state())
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--v2", action="store_true", help="test fused operations and the updated guard")
    args = ap.parse_args()
    rev = probe.REVS["VoiceDesign"]
    qtt.ensure_runnable_attention()
    tts = Qwen3TTSModel.from_pretrained(
        str(Path(os.environ["VDS_MODELS"]) / rev),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    calls = {k: build_prompt(tts, k) for k in (122, 250, 507)}
    refs = {k: sample(tts, call) for k, call in calls.items()}
    rows = []
    backend = f4.backend
    if args.v2:
        from qtt_runtime.fused_860m import backend

    with backend(tts, rev) as sel:
        if sel.backend != "full_graph":
            raise RuntimeError(sel.reason)
        s = sel.stats
        if args.v2 and s.get("profile") != "860m-f4-v2":
            raise RuntimeError("missing v2 profile")

        def test(n, phase):
            pre = [s["frame_checks"], s["grows"], s["replays"], len(s["fallbacks"])]
            got = sample(tts, calls[n])
            row = {
                "prompt": n,
                "phase": phase,
                "checks": s["frame_checks"] - pre[0],
                "grows": s["grows"] - pre[1],
                "replays": s["replays"] - pre[2],
                "fallbacks": s["fallbacks"][pre[3] :],
                "codec": got[0],
                "match_codes_cpu_gpu_rng": got == refs[n],
            }
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=2) + "\n", "utf8")
            print(row, flush=True)
            if got != refs[n]:
                raise RuntimeError("retry or prefix mismatch")
            if phase == "normal" and (
                row["checks"] != 2 or row["grows"] != 1 or row["replays"] != 12 or row["fallbacks"]
            ):
                raise RuntimeError("missing coverage or fallback")
            if phase == "inject" and (
                row["checks"] != 1 or row["grows"] != 1 or row["fallbacks"] != ["F4 step or RNG mismatch"]
            ):
                raise RuntimeError("missed corruption")
            if phase == "after" and (row["checks"] or row["replays"] or row["fallbacks"] != ["F4 disabled"]):
                raise RuntimeError("should disable after mismatch")

        for target in (122, 250, 507, 122):
            test(target, "normal")
        original = f4.ReplayCheck.reference

        def corrupt(self):
            prediction = original(self)
            if self.runner.cap == 255:
                prediction.logits[..., 0] += 10
                torch.rand(1)
                torch.rand(1, device="cuda")
            return prediction

        with patch.object(f4.ReplayCheck, "reference", corrupt):
            test(122, "inject")
        test(122, "after")
    if hasattr(tts.model.talker, "_qtt_graph_runtime"):
        raise RuntimeError("graph left installed")


if __name__ == "__main__":
    main()
