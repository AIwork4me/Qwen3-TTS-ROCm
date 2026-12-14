"""Copy non-private evidence and verify every persisted native array and WAV."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from rebuild import A, B, ablation, formal, hashlib, read, sha, write

D = Path(os.environ.get("QTT_DATA", Path.home() / "QTT-data12"))
E = A / "evidence"
U = A / "education"
for directory in (
    E,
    E / "logs",
    B,
    B / "formal_raw",
    B / "narrow_raw",
    U / "audio",
    U / "traces",
    U / "data",
    U / "figures",
):
    directory.mkdir(exist_ok=True, parents=True)

manifest = []
for f in sorted([*D.iterdir(), *(D / "source").iterdir()]):
    if f.is_file():
        manifest.append(
            {"file": f.relative_to(D).as_posix(), "bytes": f.stat().st_size, "sha256": sha(f)}
        )
write(E / "local_manifest.json", {"path": str(D), "files": manifest})
for f in D.glob("*.log"):
    shutil.copyfile(f, E / "logs" / f.name)
models = {}
for p in Path("models").glob("*/config.json"):
    cfg = read(p)["talker_config"]
    extract = lambda c: {
        k: c[k] for k in ("num_code_groups", "num_attention_heads", "num_hidden_layers", "head_dim")
    }
    models[p.parent.name] = {
        "talker": extract(cfg),
        "predictor": extract(cfg["code_predictor_config"]),
        "config_sha256": sha(p),
    }
write(E / "model_structure.json", models)
docs = []
ledger = []
for f in sorted(D.glob("*.json")):
    if f.name.endswith(".trace.json"):
        continue
    d = read(f)
    dest = B / (f.stem.split("-")[0] + "_raw") if f.name.startswith(("formal-", "narrow-")) else E
    if "records" not in d or not isinstance(d, dict):
        write(dest / f.name, d)
        continue
    if f.stem.endswith("ablation"):
        docs.append(d)
    else:
        write(dest / f.name, d)
    for r in d["records"]:
        ledger.append(
            {
                k: r[k]
                for k in (
                    "id",
                    "role",
                    "utc",
                    "scenario",
                    "seed",
                    "backend",
                    "input_sha256",
                    "wall_s",
                    "frames",
                    "natural",
                    "tokens",
                    "pcm",
                    "runtime",
                )
            }
            | {
                "commit": d["commit"],
                "source": "benchmark/ablation_raw.json"
                if f.stem.endswith("ablation")
                else (dest / f.name).relative_to(A).as_posix(),
            }
        )
        if r["role"] == "SMOKE":
            continue
        path = D / (r["id"] + ".wav")
        with np.load(path.with_suffix(".npz")) as arrays:
            for k in ("pcm", "tokens"):
                arr = arrays[k]
                assert r[k] == {
                    "dtype": str(arr.dtype),
                    "shape": list(arr.shape),
                    "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                }, path
            wav, sr = sf.read(path, dtype="float32")
            assert (
                sr == r["sr"]
                and wav.tobytes() == arrays["pcm"].tobytes()
                and np.isfinite(wav).all()
                and np.any(wav)
            )
            assert r["wav_sha256"] == sha(path)
        if (
            r["scenario"] == "vd_short"
            and r["role"] == "ABLATION"
            and r["backend"] in ("B1", "F2", "F4")
        ):
            shutil.copyfile(path, U / "audio" / (r["backend"] + ".wav"))
            shutil.copyfile(path.with_suffix(".npz"), U / "data" / (r["backend"] + ".npz"))
        if f.stem == "vdbands" and r["scenario"] == "vd_short":
            shutil.copyfile(path, U / "audio" / "F4-width.wav")
            shutil.copyfile(path.with_suffix(".npz"), U / "data" / "F4-width.npz")
assert len(ledger) == len({r["id"] for r in ledger})
(A / "EXPERIMENT_LEDGER.jsonl").write_text(
    "".join(json.dumps(r) + "\n" for r in sorted(ledger, key=lambda r: r["utc"])),
    encoding="utf8",
    newline="\n",
)
for f in D.glob("*.trace.json.gz"):
    shutil.copyfile(f, U / "traces" / f.name)
write(B / "ablation_raw.json", docs)
ablation()
formal()
formal("narrow")
print(len(ledger), "requests,", sum("wav" in f["file"] for f in manifest), "WAVs")
