"""Exercise the actual Studio engine, including a deliberate bad predictor replay."""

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


def casting(args):
    """A is paired in bench_860m_f2. Compare B and C in one fresh worker batch."""
    from studio import domain, engine

    refs = json.loads(args.control.read_text())["rows"][1:]
    if [r["seed"] for r in refs] != [3185854026, 3185854027]:
        raise ValueError("Expected the F01 casting controls")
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
            or q["actual"] != "pred_graph"
            or q["frame_checks"] != 1
            or q["replays"] != trace["generated_tokens"] - 1
            or q["fallbacks"]
            or not trace["eos"]
            or record["review"] != "PENDING_HUMAN"
        ):
            raise RuntimeError((row, q))
        row.update(
            backend=q["actual"],
            replays=q["replays"],
            checks=q["frame_checks"],
            generation_s=record["elapsed"],
            eos=trace["eos"],
        )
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
    control = next(
        r
        for r in json.loads(args.control.read_text())["rows"]
        if r["backend"] == "official" and r["seed"] == item["seed"]
    )
    rows = []
    with engine.engine_session(kind, ref) as session:
        for phase in ["normal"] if is_base else ["normal", "inject", "after"]:
            inject = phase == "inject"
            with patch.object(qtt.PredictorRunner, "replay", bad_replay) if inject else nullcontext():
                record = session.generate(item)
            samples, rate = sf.read(engine.verify(record), dtype="float32")
            trace = record["trace"]
            q = trace["qtt"]
            row = {
                "phase": phase,
                "actual": q["actual"],
                "replays": q["replays"],
                "checks": q["frame_checks"],
                "fallbacks": q["fallbacks"],
                "eos": trace["eos"],
                "rate": rate,
                "pcm_f32_sha256": probe.digest(samples),
                "rng": probe.digest(torch.cuda.get_rng_state().numpy()),
                "cpu_rng": probe.digest(torch.get_rng_state().numpy()),
            }
            normal = phase == "normal"
            if (
                any(row[k] != control[k] for k in ("rate", "pcm_f32_sha256", "rng"))
                or (rows and rows[0]["cpu_rng"] != row["cpu_rng"])
                or not row["eos"]
                or q["actual"] != ("pred_graph" if normal else "official")
                or q["replays"] != (control["frames"] if normal else int(inject))
                or q["frame_checks"] != int(normal)
                or q["fallbacks"]
                != (
                    [] if normal else ["first frame or RNG mismatch" if inject else "disabled after mismatch"]
                )
            ):
                raise RuntimeError(row)
            rows.append(row)
    args.out.write_text(json.dumps({"case": args.case, "rows": rows}, indent=2) + "\n", "utf-8")
    print("PASS", kind, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["design", "base", "casting"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if options.case == "base" and not options.reference:
        parser.error("Base requires --reference pointing to probe-reference.wav")
    with TemporaryDirectory() as home:
        os.environ.update(VDS_HOME=home, VDS_QTT="auto")
        if options.case == "casting":
            casting(options)
        else:
            run(options)
