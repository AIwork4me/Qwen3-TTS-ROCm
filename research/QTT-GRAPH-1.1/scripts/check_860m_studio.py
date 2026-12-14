"""Exercise the actual Studio engine, including a deliberate graph mismatch."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import probe_studio as probe
import qtt_runtime as qtt
import soundfile as sf
import torch


def bad_replay(self, x):
    # Perturb both the graph output and the two random streams.
    seq = original(self, x).clone()
    seq[0, 0] ^= 1
    torch.rand(1)
    torch.rand(1, device=x.device)
    return seq


original = qtt.PredictorRunner.replay


def injection(full):
    if not full:
        return patch.object(qtt.PredictorRunner, "replay", bad_replay)
    from qtt_runtime.checked_860m import ReplayCheck

    reference = ReplayCheck.reference

    def drift(self):
        expected = reference(self)
        expected.logits[..., 0] += 10
        torch.rand(1)
        torch.rand(1, device="cuda")
        return expected

    return patch.object(ReplayCheck, "reference", drift)


def base_prefix(session):
    """Check a long Base prompt on grouped attention, stopping at the codec boundary."""
    from check_860m_growth import sample
    from transformers.generation.utils import GenerationMixin

    tts = session.model
    talker = tts.model.talker
    lengths = []

    def call():
        return tts.generate_voice_clone(
            text=(probe.NEXT + probe.TEXT) * 16,
            voice_clone_prompt=session.prompt,
            language="Auto",
            non_streaming_mode=True,
            max_new_tokens=17,
        )

    def official(**kw):
        lengths.append(kw["inputs_embeds"].shape[1])
        return GenerationMixin.generate(talker, **kw)

    with patch.object(talker, "generate", official):
        expected = sample(tts, call)
    s = session.selection.stats
    before = s["replays"], s["frame_checks"]
    actual = sample(tts, call)
    row = {
        "phase": "long_icl_prefix",
        "input_tokens": lengths[0],
        "replays": s["replays"] - before[0],
        "checks": s["frame_checks"] - before[1],
        "fallbacks": s["fallbacks"],
        "codec_including_reference": actual[0],
        "match_codes_cpu_gpu_rng": actual == expected,
    }
    if lengths[0] < 127 or row["replays"] != 16 or not row["checks"] or s["fallbacks"] or actual != expected:
        raise RuntimeError(row)
    return row


def casting(args):
    """Exercise B/C on F2 or A/B/C/A on F4 including a warm repeat."""
    from studio import domain, engine

    refs = json.loads(args.control.read_text())["rows"]
    if [r["seed"] for r in refs] != [3185854025, 3185854026, 3185854027]:
        raise ValueError("Expected the F01 casting controls")
    refs = refs + refs[:1] if args.f4 else refs[1:]
    folder = engine.ROOT / "job"
    folder.mkdir()
    item = engine.spec(engine.EXAMPLE["text"], engine.DICT)
    item.update(params=domain.blank()["params"], description=engine.EXAMPLE["description"])
    engine.save(
        folder / "request.json",
        {"kind": "VoiceDesign", "title": "F01", "items": [item | {"seed": r["seed"]} for r in refs]},
    )
    engine.worker(folder)
    end = engine.load(folder / "end.json")
    if end["state"] != "DONE":
        raise RuntimeError(end)
    rows = []
    for i, ref in enumerate(refs):
        record = engine.load(folder / f"{i}.json")
        samples, rate = sf.read(engine.verify(record), dtype="float32")
        trace = record["trace"]
        q = trace["qtt"]
        row = {
            "seed": record["seed"],
            "rate": rate,
            "samples": len(samples),
            "pcm_f32_sha256": probe.digest(samples),
        }
        if (
            row != ref
            or q["actual"] != ("full_graph" if args.f4 else "pred_graph")
            or q["profile"] != args.profile
            or (args.v2 and q.get("immediate_convs") != 8)
            or q["frame_checks"] != 1
            or q["replays"] != trace["generated_tokens"] - 1
            or q["fallbacks"]
            or not trace["eos"]
            or record["review"] != "PENDING_HUMAN"
        ):
            raise RuntimeError((row, q))
        row.update(
            backend=q["actual"],
            profile=q["profile"],
            fallbacks=q["fallbacks"],
            replays=q["replays"],
            checks=q["frame_checks"],
            generation_s=record["elapsed"],
            eos=trace["eos"],
        )
        if args.v2:
            row["immediate_convs"] = q["immediate_convs"]
        rows.append(row)
    args.out.write_text(json.dumps({"case": "casting", "rows": rows}, indent=2) + "\n", "utf-8")
    print("PASS casting", flush=True)


def run(args):
    from studio import engine

    is_base = args.case == "base"
    kind = "Base" if is_base else "VoiceDesign"
    engine.MEDIA.mkdir(parents=True, exist_ok=True)
    ref = None
    if is_base:
        ref = engine.record(*sf.read(args.reference, dtype="float32"))
        ref.update(host={"revision": engine.REVS["VoiceDesign"]}, transcript=probe.TEXT)
    item = engine.spec(probe.NEXT if is_base else probe.TEXT, engine.DICT)
    item.update(
        seed=101,
        params=engine.defaults(kind) | {"language": "Auto", "non_streaming_mode": True},
        description=probe.STYLE,
    )
    controls = {
        r["seed"]: r for r in json.loads(args.control.read_text())["rows"] if r["backend"] == "official"
    }
    rows = []
    expected_backend = "full_graph" if args.f4 else "pred_graph"
    reason = "F4 step or RNG mismatch" if args.f4 else "first frame or RNG mismatch"
    disabled = "F4 disabled" if args.f4 else "disabled after mismatch"
    with engine.engine_session(kind, ref) as session:
        phases = ["normal", "second_seed"] if args.v2 else ["normal"]
        if not is_base:
            phases.extend(["inject", "after"])
        tok = session.model.model.speech_tokenizer
        decode = tok.decode
        hashes = []

        def observe(*a, **kw):
            batch = a[0] if a else kw["x"]
            offset = len(session.prompt[0].ref_code) if is_base else 0
            hashes.append(probe.digest(batch[0]["audio_codes"][offset:].cpu().numpy()))
            return decode(*a, **kw)

        for phase in phases:
            inject = phase == "inject"
            seed = 991 if phase == "second_seed" else item["seed"]
            control = controls[seed]
            with (
                injection(args.f4) if inject else nullcontext(),
                patch.object(tok, "decode", observe) if args.v2 else nullcontext(),
            ):
                record = session.generate(item | {"seed": seed})
            samples, rate = sf.read(engine.verify(record), dtype="float32")
            trace = record["trace"]
            q = trace["qtt"]
            row = {
                "phase": phase,
                "actual": q["actual"],
                "profile": q["profile"],
                "replays": q["replays"],
                "checks": q["frame_checks"],
                "fallbacks": q["fallbacks"],
                "eos": trace["eos"],
                "rate": rate,
                "pcm_f32_sha256": probe.digest(samples),
                "rng": probe.digest(torch.cuda.get_rng_state().numpy()),
                "cpu_rng": probe.digest(torch.get_rng_state().numpy()),
            }
            normal = phase in ("normal", "second_seed")
            if (
                any(row[k] != control[k] for k in ("rate", "pcm_f32_sha256", "rng"))
                or (not normal and rows[0]["cpu_rng"] != row["cpu_rng"])
                or not row["eos"]
                or q["actual"] != (expected_backend if normal else "official")
                or q["profile"] != args.profile
                or (args.v2 and q.get("immediate_convs") not in (range(1, 9) if normal else [0]))
                or q["replays"] != (control["frames"] if normal else int(inject and not args.f4))
                or q["frame_checks"] != int(normal)
                or q["fallbacks"] != ([] if normal else [reason if inject else disabled])
            ):
                raise RuntimeError(row)
            if args.v2:
                row["immediate_convs"] = q["immediate_convs"]
                row.update(seed=seed, codec_sha256=hashes[-1])
                if row["codec_sha256"] != control["codec_sha256"]:
                    raise RuntimeError("mismatched codec")
            rows.append(row)
        if is_base and args.f4:
            rows.append(base_prefix(session))
    args.out.write_text(json.dumps({"case": args.case, "rows": rows}, indent=2) + "\n", "utf-8")
    print("PASS", kind, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["design", "base", "casting"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--f4", action="store_true", help="expect the guarded 860M F4 extension")
    parser.add_argument("--v2", action="store_true", help="require fused F4 and immediate decoder calls")
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.f4 = options.f4 or options.v2
    options.profile = "860m-f4-v2" if options.v2 else "860m-f4-v1" if options.f4 else "860m-f2-v1"
    if options.case == "base" and not options.reference:
        parser.error("Base requires --reference pointing to probe-reference.wav")
    with TemporaryDirectory() as home:
        os.environ.update(VDS_HOME=home, VDS_QTT="auto")
        if options.case == "casting":
            casting(options)
        else:
            run(options)
