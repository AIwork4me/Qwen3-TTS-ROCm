"""Copy non-private evidence and verify every persisted native array and WAV."""

import os
import shutil
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from rebuild import A, B, read, write, sha, hashlib, ablation, formal

D = Path(os.environ.get("QTT_DATA", Path.home() / "QTT-data12"))
E = A / "evidence"
U = A / "education"
for directory in (
    E,
    E / "logs",
    B,
    B / "formal_raw",
    U / "audio",
    U / "traces",
    U / "data",
    U / "figures",
):
    directory.mkdir(exist_ok=True, parents=True)

manifest = []
for f in sorted(D.iterdir()):
    if f.is_file():
        manifest.append(dict(file=f.name, bytes=f.stat().st_size, sha256=sha(f)))
write(E / "local_manifest.json", dict(path=str(D), files=manifest))
for f in D.glob("*.log"):
    shutil.copyfile(f, E / "logs" / f.name)
docs = []
ledger = []
for f in sorted(D.glob("*.json")):
    if f.name.endswith(".trace.json"):
        continue
    d = read(f)
    dest = B / "formal_raw" if f.name.startswith("formal-") else E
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
            | dict(
                commit=d["commit"],
                source="benchmark/ablation_raw.json"
                if f.stem.endswith("ablation")
                else (dest / f.name).relative_to(A).as_posix(),
            )
        )
        if r["role"] == "SMOKE":
            continue
        path = D / (r["id"] + ".wav")
        with np.load(path.with_suffix(".npz")) as arrays:
            for k in ("pcm", "tokens"):
                arr = arrays[k]
                assert r[k] == dict(
                    dtype=str(arr.dtype),
                    shape=list(arr.shape),
                    sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
                ), path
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
print(len(ledger), "requests,", sum("wav" in f["file"] for f in manifest), "WAVs")
