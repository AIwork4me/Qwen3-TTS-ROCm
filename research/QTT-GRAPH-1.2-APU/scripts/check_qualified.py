"""Validate the public research entry and additional F4 stream outside timing."""

import sys
from unittest.mock import patch

from formal import exact, narrow_runtime
from qualified import matches, research_model
from run import D, Study, b0, describe, h, json, np, text, torch


def check(kind):
    alias = "base" if kind == "base" else "voice-design"
    with patch("qualified.platform.platform", return_value="Linux"):
        assert not matches(alias)
    with patch("qualified.subprocess.check_output", return_value="nonmatching"):
        assert not matches(alias)
    seed = h.SCEN[kind + "_short"][2]
    ref = next(
        r
        for r in json.loads((D / (kind + "ablation.json")).read_bytes())["records"]
        if r["backend"] == "B1" and r["seed"] == seed
    )
    before = torch.backends.cuda.flash_sdp_enabled()
    with research_model(alias) as (model, rt):
        assert rt is not None and not torch.backends.cuda.flash_sdp_enabled()
        st = model.model.speech_tokenizer
        orig = st.decode
        bucket = []

        def observe(items, *args, **kw):
            bucket.append(items[0]["audio_codes"])
            return orig(items, *args, **kw)

        st.decode = observe
        if kind == "vd":
            fn = model.generate_voice_design
            kw = {"instruct": b0.ASSETS["voice_description_v4_0"]}
        else:
            fn = model.generate_voice_clone
            kw = {
                "voice_clone_prompt": model.create_voice_clone_prompt(
                    ref_audio=str(D / "ref.wav"), ref_text=text("vd_short")
                )
            }
        torch.manual_seed(seed)
        wavs, sr = fn(text=text(kind + "_short"), language="auto", **kw)
        st.decode = orig
        actual = {
            "sr": sr,
            "decoder_input": describe(bucket[0].cpu().numpy()),
            "pcm": describe(np.asarray(wavs[0])),
        }
        assert all(v == ref[k] for k, v in actual.items())
        assert rt.stats["replays"] == ref["frames"] and not rt.stats["fallbacks"]
    assert torch.backends.cuda.flash_sdp_enabled() == before
    print("PASS", alias, actual, rt.stats, flush=True)


def stream():
    a = Study("stream", "vd")
    ref = json.loads((D / "fallback.json").read_bytes())["records"]
    rt = narrow_runtime(a.tts)
    results = []
    for seed, i in [(301, 0), (None, 1), (301, 0)]:
        row = a.one("vd_short", "F4", "DEBUG", rt, seed)
        results.append(
            exact(ref[i], row) and row["rng"] == ref[i]["rng"] and not row["runtime"]["fallbacks"]
        )
    a.data["stream_checks"] = results
    a.data["done"] = True
    a.save()
    print("stream", results)


if __name__ == "__main__":
    if sys.argv[1] == "stream":
        stream()
    else:
        check(sys.argv[1])
    h.hard_exit(0)
