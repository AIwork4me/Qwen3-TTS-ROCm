"""Check the corrected width on the same trajectory and sampling cases as stock F4."""

import sys

from formal import narrow_runtime
from run import D, Study, h, json, setup


def check():
    import verify_graph as vg
    from verify_sampling import VOICE2

    work = D / "narrow-trajectory"
    work.mkdir()
    setup("B1")
    vg.EV = str(work)
    vg.BUCKETS = (256, 384, 512, 1024)
    sys.argv = [vg.__file__, "--official-only", "--tests", "T7"]
    rc = vg.main()
    dest = D / "corrected_trajectory.json"
    (work / "verify_sdpa_math.json").rename(dest)
    t7 = json.loads(dest.read_bytes())["tests"]["T7_talker_rollout_tf"]
    if rc:
        return rc
    ok = True
    for key in ("step_only_official", "fused_forced_official"):
        r = t7[key]
        match = (
            r["cap"] == 384
            and r["bit_exact_frames"] == r["frames"] == 31
            and r["all_codec_ids_equal"]
            and r["valid_kv"] == {"0": True, "14": True, "29": True}
        )
        print(key, match, r["bit_exact_frames"], r["valid_kv"], flush=True)
        ok &= match

    a = Study("corrected_sampling", "vd")
    rt = narrow_runtime(a.tts)
    refs = json.loads((D / "sampling.json").read_bytes())["records"][:6]
    options = [
        {},
        {},
        {},
        {"desc": VOICE2},
        {"params": {"temperature": 0.7}},
        {"params": {"subtalker_temperature": 0.7}},
    ]
    a.data["comparisons"] = []
    for ref, kw in zip(refs, options, strict=True):
        assert ref["backend"] == "B1"
        row = a.one(ref["scenario"], "F4", "FIXED_TRAJECTORY", rt, ref["seed"], 48, **kw)
        match = all(
            row[k] == ref[k]
            for k in (
                "input_sha256",
                "tokens",
                "decoder_input",
                "pcm",
                "frames",
                "sr",
                "last",
                "cap",
                "rng",
                "kv",
            )
        )
        match &= not row["runtime"]["fallbacks"] and row["runtime"]["replays"] == row["frames"]
        a.data["comparisons"].append({"id": row["id"], "ref": ref["id"], "equal": match})
        ok &= match
    print("corrected", ok, a.data["comparisons"], flush=True)
    a.data["done"] = True
    a.save()
    return int(not ok)


if __name__ == "__main__":
    h.hard_exit(check())
