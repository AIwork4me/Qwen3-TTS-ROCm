"""Byte-level audit. Counts are over common support. Length differences are separate."""

import numpy as np
from rebuild import A, B, read, same, sha, table, write

U = A / "education"
D = U / "data"


def compare(x, y):
    def diff(k):
        a, b = x[k], y[k]
        assert a.dtype == b.dtype and a.shape[1:] == b.shape[1:]
        n = min(len(a), len(b))
        d = a[:n].view("u" + str(a.dtype.itemsize)) != b[:n].view("u" + str(b.dtype.itemsize))
        idx = np.unravel_index(d.argmax(), d.shape) if d.any() else None
        return {
            "common_elements": d.size,
            "unequal": int(d.sum()),
            "unpaired": abs(a.size - b.size),
            "first": list(map(int, idx)) if idx is not None else None,
            "max_abs": float(np.abs(a[:n].astype("float64") - b[:n]).max()),
        }

    return {k: diff(k) for k in ("tokens", "pcm")}


def proof():
    rows = {}
    for b in ("B1", "F2", "F4", "F4-width"):
        rows[b] = np.load(D / (b + ".npz"))
    records = {
        r["backend"]: r
        for doc in read(B / "ablation_raw.json")
        for r in doc["records"]
        if r["scenario"] == "vd_short" and r["role"] == "ABLATION"
    }
    records["F4-width"] = read(A / "evidence/vdbands.json")["records"][0]
    data = {}
    for b, v in rows.items():
        rec = records[b]
        data[b] = dict(
            **{
                k: rec[k]
                for k in (
                    "id",
                    "input_sha256",
                    "sr",
                    "seed",
                    "tokens",
                    "pcm",
                    "last",
                    "frames",
                    "wav_sha256",
                )
            },
            delta=compare(rows["B1"], v),
            exact=same(records["B1"], rec),
        )
        assert sha(U / "audio" / (b + ".wav")) == rec["wav_sha256"]
        assert data[b]["exact"] == all(
            not (i["unequal"] or i["unpaired"]) for i in data[b]["delta"].values()
        )
    write(D / "proof.json", data)
    ref = rows["B1"]["pcm"]
    graph = rows["F2"]["pcm"]
    waveform = []
    for i, chunk in enumerate(np.array_split(np.arange(len(ref)), 512)):
        waveform.append(
            {
                "t_s": float(chunk[0]) / records["B1"]["sr"],
                "b1_min": float(ref[chunk].min()),
                "b1_max": float(ref[chunk].max()),
                "f2_min": float(graph[chunk].min()),
                "f2_max": float(graph[chunk].max()),
                "max_error": float(abs(ref[chunk] - graph[chunk]).max()),
            }
        )
    table(D / "waveform.csv", waveform)
    table(
        D / "matrix.csv",
        [
            dict(backend=b, frame=i, **{f"g{j}": int(n) for j, n in enumerate(row)})
            for b, v in rows.items()
            for i, row in enumerate(v["tokens"])
        ],
    )
    print({b: x["delta"]["tokens"] for b, x in data.items()})


if __name__ == "__main__":
    proof()
