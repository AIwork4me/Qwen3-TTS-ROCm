"""Calibration against the archived 7900 XTX QTS05 data and negative controls."""

import json
import math
import unittest

from campaign import HERE, PLAN, spoken
from summarize import Q_CASES, dispatch, panel


class Validation(unittest.TestCase):
    def test_qts05(self):
        base = HERE.parents[1]
        ref = json.loads((base / "QTT-GRAPH-1.1-S/benchmark/formal_11S_summary.json").read_bytes())
        warm = []
        count = 0
        for tag in PLAN["tags"]:
            for model in ["voice-design", "base"]:
                path = base / "QTT-GRAPH-1.0/benchmark" / f"h2h_{model}_sdpa_math_{tag}.json"
                data = json.loads(path.read_bytes())
                self.assertTrue(data["done"])
                rows = data["records"]
                for b, f in zip(rows[::2], rows[1::2], strict=True):
                    self.assertEqual((b["backend"], f["backend"]), ("official", "full_graph"))
                    for k in ["scenario", "seed", "codes_sha256", "pcm_sha256", "frames", "sr", "complete"]:
                        self.assertEqual(b[k], f[k])
                    case = f["scenario"]
                    self.assertIn(f["seed"], PLAN["cases"][case][2])
                    self.assertEqual(f["text_chars"], len(spoken(PLAN["cases"][case][1])))
                    self.assertTrue(f["complete"] and not f["runtime"]["fallbacks"])
                    count += 1
                    if f["runtime"]["captured_this_run_ms"]:
                        continue
                    p = {
                        "scenario": case,
                        "tag": tag,
                        "seed": f["seed"],
                        "speed": b["wall_s"] / f["wall_s"],
                        "valid": True,
                        "equal": True,
                        "capture": False,
                        "fallback": False,
                    }
                    for arm, r in [("B1", b), ("F4", f)]:
                        for k in ("audio_s", "wall_s", "rtf"):
                            p[arm + "_" + k] = r[k]
                        p[arm + "_launch_to_audio_s"] = ""
                        p[arm + "_decode_tail_s"] = ""
                    warm.append(p)
        self.assertEqual((count, len(warm)), (60, 55))
        actual = panel(warm)
        for case in Q_CASES:
            a = actual[case]
            expected = ref["scenarios"][case]
            self.assertEqual(round(a["median"], 4), expected["speedup_paired_median"])
            for k, e in [("pairs_ci", "speedup_paired_ci95"), ("cluster_ci", "speedup_cluster_ci95")]:
                self.assertEqual([round(x, 4) for x in a[k]], expected[e])
        gm = math.sqrt(math.prod(round(actual[k]["median"], 4) for k in Q_CASES[:2]))
        self.assertEqual(round(gm, 4), ref["primary"]["geomean_vd_short_vd_tech_paired"])

    def test_dispatch(self):
        ok = {
            "arm": "F4",
            "grows": 2,
            "frame_checks": 3,
            "replays": 333,
            "frames": 333,
            "codes_shape": [333, 16],
            "immediate_convs": 16,
            "fallbacks": [],
        }
        self.assertTrue(dispatch(ok))
        self.assertFalse(dispatch(ok, original=True))
        for total, count in [(299, 8), (300, 8), (301, 16), (462, 16), (600, 16), (601, 24)]:
            base = {**ok, "codes_shape": [total, 16], "replays": total - 228, "frames": total - 228}
            self.assertTrue(dispatch({**base, "immediate_convs": count}))
            self.assertFalse(dispatch({**base, "immediate_convs": count - 8}))
            self.assertFalse(dispatch({**base, "immediate_convs": count + 8}))
        for key, miss in [
            ("frame_checks", 1),
            ("replays", 332),
            ("immediate_convs", 7),
            ("fallbacks", ["retry"]),
        ]:
            self.assertFalse(dispatch({**ok, key: miss}))


if __name__ == "__main__":
    unittest.main()
