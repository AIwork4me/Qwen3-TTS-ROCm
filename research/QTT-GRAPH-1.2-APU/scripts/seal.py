"""Validate the published evidence without a GPU. Optional raw verification on the measuring host."""

import argparse
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--write", action="store_true")
parser.add_argument("--raw", type=Path)
args = parser.parse_args()


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads((root / p).read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


by_id = {}
sources = set()
for folder in ("benchmark", "evidence"):
    for p in (root / folder).rglob("*.json"):
        raw = load(p)
        for doc in raw if p.name == "ablation_raw.json" else [raw]:
            if not isinstance(doc, dict) or "records" not in doc:
                continue
            sources.update(doc["sources"].values())
            for record in doc["records"]:
                key = record["id"]
                check(key not in by_id, key)
                by_id[key] = (p.relative_to(root).as_posix(), doc["commit"], record)
ledger = (root / "EXPERIMENT_LEDGER.jsonl").read_text(encoding="utf8").splitlines()
for line in ledger:
    row = json.loads(line)
    key = row["id"]
    source, commit, record = by_id.pop(key)
    check(row.pop("source") == source and row.pop("commit") == commit, key)
    check(all(record[k] == v for k, v in row.items()), key)
check(not by_id, "missing ledger rows")
for group, arm in [("formal", "F2"), ("narrow", "F4")]:
    m = load(f"benchmark/{group}_manifest.json")
    check(len(m["processes"]) == 10, group)
    for proc in m["processes"]:
        p = root / "benchmark" / (group + "_raw") / (proc["tag"] + ".json")
        check(digest(p) == proc["sha256"], p)
    check(len(m["pairs"]) == 4, group)
    for scene, rows in m["pairs"].items():
        check(len(rows) == 15 and len({r["tag"] for r in rows}) == 5, scene)
        check(
            all(r["admitted"] and r["graph"] == arm and r["exact"] and not r["cold"] for r in rows),
            scene,
        )
files = load("evidence/local_manifest.json")["files"]
index = {r["file"]: r["sha256"] for r in files}
for s in sources:
    check(index["source/" + s] == s, s)
for item in load("education/FIGURE_MANIFEST.json"):
    for ext in ("png", "svg"):
        p = root / "education" / "figures" / (item["stem"] + "." + ext)
        check(digest(p) == item[ext + "_sha256"], p)
if args.raw:
    import numpy as np
    from collections import defaultdict

    raw_pairs = defaultdict(list)
    for line in ledger:
        row = json.loads(line)
        if row["role"] in ("FORMAL_BENCHMARK", "LONG"):
            raw_pairs[row["source"], row["scenario"], row["seed"]].append(row)
    check(len(raw_pairs) == 121, "raw pairs")
    for pair in raw_pairs.values():
        x, y = sorted(pair, key=lambda r: r["backend"])
        check(x["backend"] == "B1" and y["backend"] in ("F2", "F4"), x["id"])
        with (
            np.load(args.raw / (x["id"] + ".npz")) as left,
            np.load(args.raw / (y["id"] + ".npz")) as right,
        ):
            for k in ("tokens", "pcm"):
                u, v = left[k], right[k]
                check(u.shape == v.shape and u.dtype == v.dtype and u.tobytes() == v.tobytes(), x["id"])
                check(
                    hashlib.sha256(u.tobytes()).hexdigest() == x[k]["sha256"] == y[k]["sha256"], y["id"]
                )
    print(len(raw_pairs), "native array pairs OK, including long")
    for rel, sha in index.items():
        check(digest(args.raw / rel) == sha, rel)
    print(len(files), "local hashes OK")
dest = root / "SHA256SUMS"
paths = sorted(
    (
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p != dest and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
)
data = "".join(f"{digest(root / rel)}  {rel}\n" for rel in paths).encode()
if args.write:
    dest.write_bytes(data)
check(data == dest.read_bytes(), "study contents differ from SHA256SUMS")
print(
    len(ledger), "requests,", len(sources), "source snapshots, 120 warm pairs,", len(paths), "files OK"
)
