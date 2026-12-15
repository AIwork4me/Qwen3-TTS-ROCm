"""Check the published F4 results against official controls without loading torch or audio."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def read(name, group="gfx1152-f4"):
    return json.loads((ROOT / group / f"{name}.json").read_text("utf8"))


def controls(case):
    rows = read(case, "gfx1152-f2")["rows"]
    return {r["seed"]: r for r in rows if r["backend"] == "official"}


class Results(unittest.TestCase):
    def test_full_calls(self):
        for case in ("design", "base", "f01"):
            refs = controls(case)
            for step in ("f4", "v", "checked") if case == "f01" else ("f4", "v"):
                data = read(f"{step}-{case}")
                self.assertEqual(data["revision"], read(case, "gfx1152-f2")["revision"])
                self.assertEqual({r["seed"] for r in data["rows"]}, set(refs))
                for r in data["rows"]:
                    ref = refs[r["seed"]]
                    for key in ("rate", "samples", "frames", "codec_sha256", "pcm_f32_sha256", "rng"):
                        self.assertEqual(r[key], ref[key], (case, step, key))
                    self.assertEqual(r["fallbacks"], [])
                    self.assertEqual(r["replays"], 0 if r["backend"] == "official" else r["frames"])
        cold, f2, stock, hot = read("checked-f01")["rows"]
        self.assertEqual(cold["backend"], hot["backend"])
        self.assertEqual(
            (f2["backend"], stock["backend"], hot["backend"]), ("pred_graph", "official", "checked_grouped")
        )
        self.assertEqual((cold["checks"], hot["checks"]), (1, 1))
        t = hot["generation_s"]
        b = stock["generation_s"]
        print(f"F01 A warm {b / t:.4f}x, {100 * (1 - t / b):.2f}% less time, gap to 3x {t - b / 3:.3f} s")

    def test_studio(self):
        for case in ("design", "base"):
            ref = controls(case)[101]
            rows = read(f"studio-{case}")["rows"]
            self.assertEqual(rows[0]["actual"], "full_graph")
            self.assertEqual(rows[0]["replays"], ref["frames"])
            self.assertEqual(rows[0]["checks"], 1)
            for r in rows:
                if r["phase"] == "long_icl_prefix":
                    self.assertTrue(r["match_codes_cpu_gpu_rng"])
                    continue
                for key in ("rate", "pcm_f32_sha256", "rng"):
                    self.assertEqual(r[key], ref[key])
                self.assertTrue(r["eos"])
                self.assertEqual(r["cpu_rng"], rows[0]["cpu_rng"])
        _, inject, after = read("studio-design")["rows"]
        self.assertEqual([inject["actual"], after["actual"]], ["official", "official"])
        self.assertEqual(inject["fallbacks"], ["F4 step or RNG mismatch"])
        self.assertEqual(after["fallbacks"], ["F4 disabled"])
        refs = read("casting-control", "gfx1152-f2")["rows"]
        batch = read("studio-casting")["rows"]
        for r, ref in zip(batch, refs + refs[:1], strict=True):
            self.assertEqual({key: r[key] for key in ref}, ref)
            self.assertEqual(r["backend"], "full_graph")
            self.assertTrue(r["eos"])
            self.assertEqual(r["fallbacks"], [])
            self.assertEqual(r["checks"], 1)
            self.assertEqual(r["replays"] * 1920, r["samples"])
        print(f"Studio A/B/C generation total {sum(r['generation_s'] for r in batch[:3]):.2f} s")

    def test_probes(self):
        probe = read("sdpa-order")
        self.assertEqual(sum(row["max"] - row["min"] + 1 for row in probe["synthetic"]), 1024)
        self.assertEqual(probe["live"]["diffs"]["padded_bf16"], 44)
        for row in [probe["live"], *probe["synthetic"]]:
            self.assertEqual(row["diffs"]["aligned_bf16"], 0)
            self.assertEqual(row["diffs"]["grouped_bf16"], 0)
        self.assertEqual(len(read("gemv")), 9)
        self.assertEqual(sum(r["hip_diff"] for r in read("gemv")), 0)
        self.assertEqual(sum(r["grouped_diff"] for r in read("attention")), 0)
        for run in ("grow", "growth"):
            rows = read(run)
            self.assertEqual([r["checks"] for r in rows], [2, 2, 2, 2, 1, 0])
            self.assertTrue(all(r["match_codes_cpu_gpu_rng"] for r in rows))


if __name__ == "__main__":
    unittest.main()
