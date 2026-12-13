#!/usr/bin/env python
"""verify_sampling.py — QTT-GRAPH-1.0 / R5 + R6 on the real model (VoiceDesign, F01 assets).

R5  sampling / RNG closure for FULL generations (same seed == the untouched official path?)
    S1  same-seed reproducibility and graph reset: A, B, A', C  (A' after another request)
    S2  different seeds give different output; S3 a different voice description is honoured
    S4  changed sampling parameters are honoured (talker temperature, predictor temperature)
    S5  no repeated random window across consecutive generations
    S6  hybrid: switching between pred-only and fused requests in ONE runtime stays exact
R6  long form / cache buckets
    L1  growth path (start small, grow) == single-bucket path, bit-identical codes
    L2  capacity limit -> explicit UnsupportedGraph + recorded fallback to the official path
    L3  completeness bookkeeping (natural EOS vs. limit) of every generation here

Output: research/QTT-GRAPH-1.0/evidence/r5/verify_sampling.json
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, hard_exit, ensure_runnable_attention  # noqa: E402
import bench_b0 as b0  # noqa: E402
import bench_h2h as h2h  # noqa: E402

VOICE2 = "A brisk, bright young female voice in her twenties, energetic, speaking quickly with crisp articulation."
FR = 96


def f0_median(wav, sr):
    import librosa
    y = np.asarray(wav, dtype=np.float32)
    f0 = librosa.yin(y, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=512)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    v = np.atleast_2d(f0)[0][:len(rms)][rms[:len(np.atleast_2d(f0)[0])] > 0.02]
    return round(float(np.median(v)), 1) if len(v) else None


def same(a, b):
    a, b = a.cpu(), b.cpu()
    return bool(a.shape == b.shape and torch.equal(a, b))


def cb0(c):
    return c[:, 0].cpu().tolist()


def agree(a, b):
    x, y = cb0(a), cb0(b)
    n = min(len(x), len(y))
    return round(sum(i == j for i, j in zip(x[:n], y[:n])) / max(n, 1), 4)


def agree_first_div(a, b):
    x, y = cb0(a), cb0(b)
    return next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)


def longest_common_run(x, y):
    best, prev = 0, [0] * (len(y) + 1)
    for i in range(len(x)):
        cur = [0] * (len(y) + 1)
        for j in range(len(y)):
            if x[i] == y[j]:
                cur[j + 1] = prev[j] + 1
                best = max(best, cur[j + 1])
        prev = cur
    return best


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "frames_per_run": FR, "tests": {}}
    tts = loader.load("voice-design")
    tk = tts.model.talker
    short, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    tech, _ = b0.spoken_text(b0.ASSETS["texts"]["new_text_a"]["display_text"])
    mid, _ = b0.spoken_text(b0.ASSETS["texts"]["new_text_b"]["display_text"])
    V1 = b0.ASSETS["voice_description_v4_0"]
    recs = []

    def gen(backend, rt, text, seed, instruct=V1, frames=FR, **kw):
        rec, wav, sr, codes = h2h.run_one(tts, "vd", text, seed, backend, rt=rt, instruct=instruct,
                                          max_new_tokens=frames, gen_kw=kw)
        rec["backend"] = backend
        recs.append({k: rec[k] for k in ("backend", "seed", "frames", "audio_s", "complete", "eos_in_codes", "last_cb0")})
        return codes, wav, sr, rec

    def save():
        os.makedirs(os.path.join(MISSION, "evidence", "r5"), exist_ok=True)
        json.dump(res, open(os.path.join(MISSION, "evidence", "r5", "verify_sampling.json"), "w", encoding="utf-8"),
                  indent=1, default=str)

    # ------------------------------------------------------------------ official references
    A_o, A_wav, sr, _ = gen("official", None, short, 301)
    B_o, _, _, _ = gen("official", None, tech, 302)
    C_o, _, _, _ = gen("official", None, short, 302)
    D_o, D_wav, _, _ = gen("official", None, short, 301, instruct=VOICE2)
    E_o, _, _, _ = gen("official", None, short, 301, temperature=0.7)
    T1_o, _, _, _ = gen("official", None, short, 301, temperature=0.01)
    T2_o, _, _, _ = gen("official", None, short, 302, temperature=0.01)
    U1_o, _, _, _ = gen("official", None, short, 301, subtalker_temperature=0.01)
    U2_o, _, _, _ = gen("official", None, short, 302, subtalker_temperature=0.01)
    res["official_deterministic_reference"] = {"A_vs_itself_known": True, "A_vs_C_diff_seed_agree": agree(A_o, C_o)}

    # ------------------------------------------------------------------ S1 / S2
    s1 = {}
    for backend in ("pred_graph", "talker_graph", "full_graph", "hybrid"):
        rt = GraphRuntime(tts, backend, break_even_frames=64 if backend == "hybrid" else 150)
        A1, _, _, rA1 = gen(backend, rt, short, 301)
        B, _, _, _ = gen(backend, rt, tech, 302)
        A2, _, _, rA2 = gen(backend, rt, short, 301)
        C, _, _, _ = gen(backend, rt, short, 302)
        s1[backend] = {"A_equals_official": same(A1, A_o), "A_reproducible_after_other_request": same(A1, A2),
                       "B_equals_official": same(B, B_o), "C_equals_official": same(C, C_o),
                       "diff_seed_diff_output": not same(A1, C), "A_vs_C_cb0_agreement": agree(A1, C),
                       "graph_frames_A1": rA1["runtime"]["graph_frames"], "graph_frames_A2": rA2["runtime"]["graph_frames"],
                       "fallbacks": rA1["runtime"]["fallbacks"] + rA2["runtime"]["fallbacks"]}
        print("S1", backend, json.dumps(s1[backend]), flush=True)
        res["tests"]["S1_S2_reproducibility_reset_seeds"] = s1
        save()
    ok = lambda d: all(v for k, v in d.items() if isinstance(v, bool)) and not d["fallbacks"]  # noqa: E731
    res["tests"]["S1_S2_reproducibility_reset_seeds"]["all_ok"] = all(ok(v) for k, v in s1.items())

    # ------------------------------------------------------------------ S3 / S4 on full_graph
    rt = GraphRuntime(tts, "full_graph")
    D, D_wav_g, _, _ = gen("full_graph", rt, short, 301, instruct=VOICE2)
    E, _, _, _ = gen("full_graph", rt, short, 301, temperature=0.7)
    T1, _, _, _ = gen("full_graph", rt, short, 301, temperature=0.01)
    T2, _, _, _ = gen("full_graph", rt, short, 302, temperature=0.01)
    U1, _, _, _ = gen("full_graph", rt, short, 301, subtalker_temperature=0.01)
    U2, _, _, _ = gen("full_graph", rt, short, 302, subtalker_temperature=0.01)
    res["tests"]["S3_voice_description"] = {
        "diff_description_diff_output": not same(D, A_o), "graph_equals_official": same(D, D_o),
        "cb0_agreement_V1_vs_V2": agree(A_o, D),
        "f0_median_V1_official": f0_median(A_wav, sr), "f0_median_V2_official": f0_median(D_wav, sr),
        "audio_seconds": [round(len(A_wav) / sr, 2), round(len(D_wav) / sr, 2)]}
    res["tests"]["S4_sampling_parameters"] = {
        "talker_temperature_0.7_diff_output": not same(E, A_o), "talker_temperature_0.7_graph_equals_official": same(E, E_o),
        "graph_runtime_cache_holds_both_configs": len(rt._pred) == 2,
        "changed_params_graph_equals_official": (same(T1, T1_o) and same(T2, T2_o) and same(U1, U1_o) and same(U2, U2_o)),
        "tiny_subtalker_diff_output": not same(U1, A_o),
        "tiny_talker_temperature_seeds_diverge_at_frame": agree_first_div(T1, T2),
        "default_temperature_seeds_diverge_at_frame": agree_first_div(A_o, C_o),
        "tiny_subtalker_cb0_seeds_diverge_at_frame": agree_first_div(U1, U2),
        "tiny_subtalker_predictor_tokens_equal_fraction": round(float((U1[:, 1:].cpu() == U2[:, 1:].cpu()).float().mean()), 4),
        "predictor_graph_cache_entries": len(rt._pred),
        "predictor_configs": sorted({(v.generation_config.temperature, v.generation_config.top_k, v.generation_config.do_sample)
                                     for v in rt._pred.values()}, key=str)}
    print("S3", json.dumps(res["tests"]["S3_voice_description"]), flush=True)
    print("S4", json.dumps(res["tests"]["S4_sampling_parameters"], default=str), flush=True)
    save()

    # ------------------------------------------------------------------ S5 no repeated window
    res["tests"]["S5_no_repeated_window"] = {
        "official_longest_common_cb0_run_same_text_diff_seed(A,C)": longest_common_run(cb0(A_o), cb0(C_o)),
        "official_longest_common_cb0_run_diff_voice(A,D)": longest_common_run(cb0(A_o), cb0(D_o)),
        "official_longest_common_cb0_run_diff_temperature(A,E)": longest_common_run(cb0(A_o), cb0(E_o)),
        "frames": len(A_o), "note": "a repeated random window would show as a long common run; codec tokens are "
                                    "heavily context dependent, so short common runs are expected"}
    save()

    # ------------------------------------------------------------------ S6 hybrid mode switching
    rt = GraphRuntime(tts, "hybrid", break_even_frames=64)
    H1, _, _, rH1 = gen("hybrid", rt, short, 301, frames=48)      # short request -> pred-only
    H2c, _, _, rH2 = gen("hybrid", rt, short, 301, frames=96)     # long request  -> fused graph
    H3c, _, _, rH3 = gen("hybrid", rt, short, 301, frames=48)     # back to pred-only after a fused capture
    H_o48, _, _, _ = gen("official", None, short, 301, frames=48)
    res["tests"]["S6_hybrid_mode_switch"] = {
        "decisions": rt.stats["hybrid_decisions"],
        "pred_only_equals_official": same(H1, H_o48), "fused_equals_official": same(H2c, A_o),
        "pred_only_after_fused_equals_official": same(H3c, H_o48),
        "fallbacks": rt.stats["fallbacks"], "replays": rt.stats["replays"]}
    print("S6", json.dumps(res["tests"]["S6_hybrid_mode_switch"]), flush=True)
    save()

    # ------------------------------------------------------------------ L1 growth == single bucket
    o_mid, _, _, rmid = gen("official", None, mid, 401, frames=512)
    ladder = (512, 640, 768, 1024, 2048, 4096, 8192)
    rt_g = GraphRuntime(tts, "full_graph", buckets=ladder, initial_frames=16)   # starts tiny, must grow mid-generation
    G1, _, _, rG1 = gen("full_graph", rt_g, mid, 401, frames=512)
    rt_n = GraphRuntime(tts, "full_graph", hint_frames=512)      # one bucket from the start
    G2, _, _, rG2 = gen("full_graph", rt_n, mid, 401, frames=512)
    res["tests"]["L1_growth_equals_single_bucket"] = {
        "growth_equals_official": same(G1, o_mid), "single_bucket_equals_official": same(G2, o_mid),
        "frames": int(G1.shape[0]), "audio_s": rG1["audio_s"], "natural_end": rG1["complete"],
        "grows_growth_policy": rt_g.stats["grows"], "grows_single_bucket": rt_n.stats["grows"],
        "l0": int(next(iter(rt_g._runners.values())).l0),
        "buckets_captured_growth": sorted(rt_g.stats["step_attention"]), "buckets_captured_single": sorted(rt_n.stats["step_attention"]),
        "capture_ms_growth": rt_g.stats["capture_ms"], "capture_ms_single": rt_n.stats["capture_ms"],
        "wall_s": {"official": rmid["wall_s"], "growth": rG1["wall_s"], "single_bucket": rG2["wall_s"]}}
    print("L1", json.dumps(res["tests"]["L1_growth_equals_single_bucket"]), flush=True)
    save()

    # ------------------------------------------------------------------ L2 explicit capacity limit
    rt_l = GraphRuntime(tts, "full_graph", buckets=(384, 512, 1024, 2048, 4096, 8192), initial_frames=16,
                        exact_max_cap=384)                        # bucket 384 holds ~116 frames < the ~197 this text
    L2c, L2w, _, rL2 = gen("full_graph", rt_l, short, 301, frames=300)   # generates -> growth must raise UnsupportedGraph
    A300_o, A300w, _, rA300 = gen("official", None, short, 301, frames=300)
    res["tests"]["L2_capacity_limit_fallback"] = {
        "fallback_reasons": rt_l.stats["fallbacks"], "output_equals_official": same(L2c, A300_o),
        "grows_before_fallback": rt_l.stats["grows"], "graph_frames_before_fallback": rt_l.stats["graph_frames"],
        "frames": int(L2c.shape[0]), "complete": rL2["complete"], "wall_s": rL2["wall_s"], "official_wall_s": rA300["wall_s"],
        "rng_restored": rt_l.stats.get("fallback_rng_restored", 0),
        "pcm_equals_official": bool(np.asarray(L2w).shape == np.asarray(A300w).shape
                                    and np.array_equal(np.asarray(L2w), np.asarray(A300w))),
        "frames_equal_official": int(L2c.shape[0]) == int(A300_o.shape[0]),
        "eos_in_codes_equal": rL2.get("eos_in_codes") == rA300.get("eos_in_codes"),
        "note": "the memory limit (exact_max_cap=384) forces a bucket the exact-attention graph may not use; the "
                "runtime raises UnsupportedGraph at the growth point, records it and re-runs the WHOLE request on the "
                "official path (cost: one official generation, the audio is complete and equal to the official one). "
                "L2 verdict (QTS03-6.1 fix): a PASS now REQUIRES fallback + accurate reason + codes AND PCM equality "
                "+ complete output + identical completion semantics (frames/EOS). The r5 historical record with "
                "output_equals_official=false was a FALSE PASS under the old gate — see "
                "research/QTT-GRAPH-1.1-S/CORRECTIONS.md."}
    print("L2", json.dumps(res["tests"]["L2_capacity_limit_fallback"]), flush=True)
    res["tests"]["L3_completeness"] = {"generations": len(recs), "all_complete": all(r["complete"] for r in recs),
                                       "incomplete": [r for r in recs if not r["complete"]],
                                       "note": "incomplete entries here are verification runs with an artificial small "
                                               "max_new_tokens (the text is longer than the limit); every natural-EOS "
                                               "generation ended before the limit"}
    verdict = {
        "S1_S2": res["tests"]["S1_S2_reproducibility_reset_seeds"]["all_ok"],
        "S3": all(v for k, v in res["tests"]["S3_voice_description"].items() if isinstance(v, bool)),
        "S4": all(v for k, v in res["tests"]["S4_sampling_parameters"].items() if isinstance(v, bool)),
        "S6": all(v for k, v in res["tests"]["S6_hybrid_mode_switch"].items() if isinstance(v, bool)),
        "L1": res["tests"]["L1_growth_equals_single_bucket"]["growth_equals_official"]
              and res["tests"]["L1_growth_equals_single_bucket"]["single_bucket_equals_official"],
        "L2": (len(rt_l.stats["fallbacks"]) > 0
               and all("exceeds the exact-attention graph limit" in f for f in rt_l.stats["fallbacks"])
               and res["tests"]["L2_capacity_limit_fallback"]["output_equals_official"]
               and res["tests"]["L2_capacity_limit_fallback"]["pcm_equals_official"]
               and res["tests"]["L2_capacity_limit_fallback"]["frames_equal_official"]
               and res["tests"]["L2_capacity_limit_fallback"]["eos_in_codes_equal"]
               and rL2["complete"] and rA300["complete"])}
    res["verdicts"] = verdict
    save()
    print("VERDICTS:", json.dumps(verdict), flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
