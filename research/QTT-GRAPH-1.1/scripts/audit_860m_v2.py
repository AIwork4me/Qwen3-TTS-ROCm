"""Verify recorded v2 controls, work counts and paired speedups with the standard library."""

import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def read(name, profile="gfx1152-f4-v2"):
    return json.loads((ROOT / profile / f"{name}.json").read_text("utf8"))


def ref(case, seed):
    return next(
        r for r in read(case, "gfx1152-f2")["rows"] if r["backend"] == "official" and r["seed"] == seed
    )


class Results(unittest.TestCase):
    def test_pair_order(self):
        data = read("compare")
        rows = data["rows"]
        self.assertEqual(
            [(r["phase"], r["backend"]) for r in rows],
            [
                ("first", "v2"),
                ("first", "official"),
                ("pair1", "official"),
                ("pair1", "v2"),
                ("pair2", "v2"),
                ("pair2", "official"),
            ],
        )
        a = ref("f01", 3185854025)
        for r in rows:
            fast = r["backend"] == "v2"
            for k in ("seed", "frames", "samples", "rng", "codec_sha256", "pcm_f32_sha256", "rate"):
                self.assertEqual(r[k], a[k])
            self.assertEqual(r["cpu_rng"], rows[0]["cpu_rng"])
            self.assertEqual(
                [r["replays"], r["frame_checks"], r["immediate_convs"]], [181, 1, 8] if fast else [0, 0, 0]
            )
            self.assertEqual(r["fallbacks"], [])
            self.assertTrue(r["exact"])
        t = [r["generation_s"] for r in rows]
        x, y = t[2] / t[3], t[5] / t[4]
        print(f"Warm ratios {x:.4f}x and {y:.4f}x, geometric mean {math.sqrt(x * y):.4f}x")
        print(
            f"Warm means {(t[2] + t[5]) / 2:.3f} vs {(t[3] + t[4]) / 2:.3f} s. First v2 including setup {data['setup_s'] + t[0]:.3f} s."
        )

    def test_probes(self):
        sdpa = read("sdpa")
        self.assertEqual(sum(s["max"] - s["min"] + 1 for s in sdpa["synthetic"]), 1024)
        self.assertEqual(sdpa["live"]["layers"] * sdpa["live"]["frames"], 280)
        for part in [sdpa["live"], *sdpa["synthetic"]]:
            self.assertEqual(part["diffs"]["fused_bf16"], 0)
        pairs = read("pairs")
        self.assertEqual(sum(r["diff"] for r in pairs), 263)
        self.assertTrue(all(min(r["trial_diff"]) > 0 for r in pairs))
        ops = read("operations")
        self.assertEqual(len(ops), 12)
        self.assertEqual(sum(r["diff"] for r in ops), 0)
        self.assertEqual([r["layer"] for r in read("solver-diff")], [11, 13, 18, 20, 25, 27, 32, 34])
        a, b = read("stock-layers"), read("fast-layers")
        self.assertEqual(len(a), 37)
        self.assertEqual(a[:11], b[:11])
        self.assertEqual(a[11][:-1], b[11][:-1])
        self.assertNotEqual(a[11][-1], b[11][-1])
        controls = read("casting-control", "gfx1152-f2")["rows"]
        for case in ("stock", "fast", "immediate"):
            for r in read(case):
                self.assertEqual(r["pcm"] == controls[r["index"]]["pcm_f32_sha256"], case != "fast")

    def test_studio(self):
        batch = read("studio-casting")["rows"]
        original = read("casting-control", "gfx1152-f2")["rows"]
        for r, c in zip(batch, original + original[:1], strict=True):
            self.assertEqual({k: r[k] for k in c}, c)
            self.assertEqual(r["profile"], "860m-f4-v2")
            self.assertEqual([r["checks"], r["immediate_convs"], r["fallbacks"]], [1, 8, []])
            self.assertEqual(r["replays"] * 1920, r["samples"])
            self.assertTrue(r["eos"])
        print(f"A/B/C total {sum(r['generation_s'] for r in batch[:3]):.3f} s")
        for case in ("base", "design"):
            rows = read("studio-" + case)["rows"]
            self.assertEqual([r["seed"] for r in rows[:2]], [101, 991])
            for r in rows:
                if r["phase"] == "long_icl_prefix":
                    self.assertTrue(r["match_codes_cpu_gpu_rng"])
                    continue
                c = ref(case, r["seed"])
                for k in ("rate", "codec_sha256", "pcm_f32_sha256", "rng"):
                    self.assertEqual(r[k], c[k])
                if r["phase"] in ("normal", "second_seed"):
                    self.assertEqual(r["actual"], "full_graph")
                    self.assertEqual(r["replays"], c["frames"])
                    self.assertTrue(0 < r["immediate_convs"] <= 8)
                    self.assertFalse(r["fallbacks"])
                else:
                    self.assertEqual(r["actual"], "official")
                    self.assertEqual(r["cpu_rng"], rows[0]["cpu_rng"])
                    self.assertEqual(r["immediate_convs"], 0)
        growth = read("growth")
        self.assertEqual([r["checks"] for r in growth], [2, 2, 2, 2, 1, 0])
        self.assertTrue(all(r["match_codes_cpu_gpu_rng"] for r in growth))


if __name__ == "__main__":
    unittest.main()
