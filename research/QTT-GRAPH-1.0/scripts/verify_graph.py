#!/usr/bin/env python
"""verify_graph.py — QTT-GRAPH-1.0 / R3+R4: qualify the graph runtime against the
OFFICIAL path on the real model, with machine-readable verdicts.

Every test compares against an untouched official generation that was traced in the
same process (qtt.trace.run_official), so inputs are bit-identical by construction.

  T1  predictor, eager replica  vs official   (teacher-forced logits, bit-for-bit)
  T2  predictor, captured graph vs official   (teacher-forced logits, bit-for-bit)
  T3  predictor in-graph sampling: RNG stream untouched by capture, same-seed
      reproducibility, different seeds differ, distribution matches the law
  T4  lean_eager loop vs official HF loop     (same seed -> identical codes + PCM)
  T5  talker step, EXACT cache length: eager and captured vs official (bug detector)
  T6  talker step, BUCKET-sized cache: deviation vs official, per capacity
  T7  talker step roll-out: free-running teacher-forced drift over all frames
  T8  end to end sampled: each graph backend vs official, determinism, timing
  T9  micro-benchmarks: replay cost per component

Usage:
  .venv/Scripts/python.exe verify_graph.py --attn sdpa_math
Output: research/QTT-GRAPH-1.0/evidence/r3/verify_<attn>.json (rewritten after every test)
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import BUCKETS, GraphRuntime, PredictorRunner, TalkerStepRunner, ensure_runnable_attention, hard_exit  # noqa: E402
from qtt.trace import run_official  # noqa: E402

EV = os.path.join(MISSION, "evidence", "r3")
GEN = dict(max_new_tokens=15, do_sample=True, top_p=1.0, top_k=50, temperature=0.9,
           output_hidden_states=True, return_dict_in_generate=True)


class _KV:
    """Minimal cache-shaped holder for a traced KV snapshot."""

    def __init__(self, pairs):
        self.layers = [SimpleNamespace(keys=k, values=v) for k, v in pairs]


def mem():
    f, _ = torch.cuda.mem_get_info()
    return {"alloc_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "device_free_mb": round(f / 2**20, 1)}


def cmp_logits(cand, ref) -> dict:
    c, r = cand.float(), ref.float()
    d = (c - r).abs()
    return {"bit_exact": bool(torch.equal(c, r)), "max_abs": round(float(d.max()), 5),
            "mean_abs": round(float(d.mean()), 7), "n_diff": int((d > 0).sum())}


def proc_dist(logits) -> torch.Tensor:
    """The official Temperature(0.9) + TopK(50) warpers applied in fp32."""
    s = logits.float() / 0.9
    thr = torch.topk(s, 50).values[..., -1]
    return F.softmax(s.masked_fill(s < thr, torch.finfo(torch.float32).min), -1)


def dist_metrics(cand, ref) -> dict:
    pc, pr = proc_dist(cand), proc_dist(ref)
    tc = set(torch.topk(cand.float(), 50).indices.tolist())
    tr = set(torch.topk(ref.float(), 50).indices.tolist())
    return {"kl_ref_vs_cand": round(float((pr * (torch.log(pr + 1e-30) - torch.log(pc + 1e-30))).sum()), 6),
            "top1_equal": bool(cand.argmax() == ref.argmax()),
            "top50_jaccard": round(len(tc & tr) / len(tc | tr), 4),
            "p_top1_ref": round(float(pr.max()), 5), "p_top1_cand": round(float(pc.max()), 5)}


def chi2(counts: torch.Tensor, expected: torch.Tensor) -> float:
    nz = expected > 1e-9
    e = expected[nz] * counts.sum()
    return round(float(((counts[nz].float() - e) ** 2 / e).sum()), 1)


def timed_replay(fn, n: int) -> float:
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1e3 / n, 3)


def generate(tts, *, text, instruct, max_new_tokens, seed):
    """Official top-level call; returns (codes, wav, sr, wall_s, capture_ms_now)."""
    box = {}
    dec = tts.model.speech_tokenizer.decode

    @functools.wraps(dec)
    def dec2(*a, **k):
        r = dec(*a, **k)
        items = a[0] if a else k.get("x")
        box["codes"] = items[0]["audio_codes"].clone()
        return r

    tts.model.speech_tokenizer.decode = dec2
    try:
        torch.cuda.synchronize()
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto",
                                             max_new_tokens=max_new_tokens)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    finally:
        tts.model.speech_tokenizer.decode = dec
    return box["codes"], np.asarray(wavs[0], dtype=np.float32), int(sr), wall


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn", choices=["eager", "sdpa_math"], default="sdpa_math")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--tests", default="T1,T2,T3,T4,T5,T6,T7,T8,T9")
    ap.add_argument("--step-attention", choices=["official", "gqa"], default="gqa",
                    help="attention inside the captured talker step for T8 (official = exact, memory heavy)")
    ap.add_argument("--official-only", action="store_true", help="MATH, no experimental GQA, cap <=2048")
    a = ap.parse_args()
    if a.official_only:
        a.step_attention = "official"
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    paths = ("official",) if a.official_only else ("official", "gqa")
    tests = set(a.tests.split(","))
    assets = json.load(open(os.path.join(MISSION, "configs", "f01_assets.json"), encoding="utf-8"))
    text = assets["texts"]["casting_short_vd"]["display_text"]
    instruct = assets["voice_description_v4_0"]

    platform = ensure_runnable_attention()
    tts = loader.load("voice-design", **({"attn_implementation": "eager"} if a.attn == "eager" else {}))
    talker, pred = tts.model.talker, tts.model.talker.code_predictor
    dev, V = pred.device, pred.config.vocab_size
    os.makedirs(EV, exist_ok=True)
    out = os.path.join(EV, f"verify_{a.attn}.json")
    R = {"attn": a.attn, "platform": platform, "torch": torch.__version__, "hip": torch.version.hip,
         "seed": a.seed, "frames_requested": a.frames, "tests": {}}
    R["step_attention"] = {"T8": a.step_attention}
    # partial runs accumulate: verdicts of tests not selected now are kept
    if os.path.exists(out):
        try:
            prev = json.load(open(out, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            prev = {}
        if all(prev.get(k) == R[k] for k in ("attn", "seed", "frames_requested")):
            R["tests"] = prev.get("tests", {})
        if prev.get("step_attention") != R["step_attention"]:   # T8 verdicts belong to one attention
            R["tests"].pop("T8_e2e_sampled", None)

    def save():
        with open(out, "w", encoding="utf-8") as f:
            json.dump(R, f, indent=1, default=str)

    def run(name, fn):
        if not any(name.split("_")[0] == t for t in tests):
            return
        print(f"==== {name} ====", flush=True)
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            R["tests"][name] = {"status": "OK", **fn(), "elapsed_s": round(time.perf_counter() - t0, 2),
                                "mem": mem()}
        except Exception as e:  # noqa: BLE001 - a failed test is a recorded verdict, not a crash
            import traceback
            R["tests"][name] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"[:600],
                                "trace": traceback.format_exc()[-1800:],
                                "elapsed_s": round(time.perf_counter() - t0, 2), "mem": mem()}
        print(json.dumps(R["tests"][name], default=str)[:1500], flush=True)
        save()
        err = R["tests"][name].get("error", "")
        if R["tests"][name]["status"] == "FAIL" and any(
                k in err for k in ("AcceleratorError", "CUDA error", "hipError", "capturing", "HIP error")):
            # a failed HIP call leaves this platform's runtime in a state where the
            # interpreter hangs at exit; hard-exit so the supervisor never blocks
            print("HIP-level failure recorded -> os._exit(3)", flush=True)
            sys.stdout.flush()
            hard_exit(3)

    # ------------------------------------------------------------------ trace
    kv_steps = {0, 14, 29}
    t0 = time.perf_counter()
    tr = run_official(tts, text=text, instruct=instruct, max_new_tokens=a.frames, seed=a.seed, kv_at=kv_steps)
    steps, prompt, pre = tr["steps"], tr["prompt"], tr["prefill"]
    l0, T = pre["l0"], len(steps)
    R["official"] = {"l0": l0, "decode_frames": T, "codes_shape": list(tr["codes"].shape),
                     "audio_s": round(len(tr["wav"]) / tr["sr"], 3), "trace_s": round(time.perf_counter() - t0, 2)}
    torch.save({"codes": tr["codes"].cpu(), "talker_logits": torch.stack([pre["logits"]] + [s["logits"] for s in steps]).cpu(),
                "pred_logits": torch.stack([f["logits"] for f in tr["pred_frames"]]).cpu(),
                "text": text, "instruct": instruct, "seed": a.seed, "attn": a.attn},
               os.path.join(EV, f"official_{a.attn}_seed{a.seed}.pt"))
    save()

    def kv_before(i):
        return _KV(pre["kv"] if i == 0 else steps[i - 1]["kv"])

    def bind(rn: TalkerStepRunner, i: int):
        st = steps[i]
        rn.begin(l0, st["past_hidden_in"], pre["rope_deltas"], prompt["trailing_text_hidden"], prompt["tts_pad_embed"],
                 kv=kv_before(i))
        rn.ctrl[0] = st["token"]
        rn.ctrl[1] = l0 + i
        rn.seq_in.copy_(st["codec_ids"][0, 1:])

    # ------------------------------------------------------------------ T1/T2
    def t_pred(captured: bool):
        r = PredictorRunner(pred, GEN)
        rows, m0 = [], mem()
        t0 = time.perf_counter()
        if captured:
            r.build(True)
        cap_ms = (time.perf_counter() - t0) * 1e3
        for f, fr in enumerate(tr["pred_frames"]):
            buf = torch.zeros(r.n_steps, V, device=dev)
            if captured:
                out = r.replay_forced(fr["inputs_embeds"], fr["tokens"])
                buf = r.logits_buf
            else:
                out = r.run_eager(fr["inputs_embeds"], forced=fr["tokens"], collect=buf)
            per = [cmp_logits(buf[s], fr["logits"][s]) for s in range(r.n_steps)]
            rows.append({"frame": f, "tokens_forced_ok": bool(torch.equal(out[0], fr["tokens"])),
                         "bit_exact_steps": sum(p["bit_exact"] for p in per),
                         "max_abs": max(p["max_abs"] for p in per)})
        return {"frames": len(rows), "bit_exact_frames": sum(x["bit_exact_steps"] == r.n_steps for x in rows),
                "bit_exact_steps": sum(x["bit_exact_steps"] for x in rows),
                "total_steps": len(rows) * r.n_steps, "max_abs_over_all": max(x["max_abs"] for x in rows),
                "capture_ms": round(cap_ms, 1), "mem_before": m0, "mem_after": mem(), "detail": rows[:4]}

    run("T1_pred_eager_replica_vs_official", lambda: t_pred(False))
    run("T2_pred_graph_vs_official", lambda: t_pred(True))

    # ------------------------------------------------------------------ T3
    def t_pred_rng():
        r = PredictorRunner(pred, GEN)
        ie = tr["pred_frames"][0]["inputs_embeds"]
        torch.manual_seed(5)
        x_a = torch.rand(8, device=dev)
        r.build(False)
        x_b = torch.rand(8, device=dev)
        torch.manual_seed(5)
        x_a2, x_b2 = torch.rand(8, device=dev), torch.rand(8, device=dev)
        untouched = bool(torch.equal(x_a, x_a2) and torch.equal(x_b, x_b2))

        def seq(seed, n=40):
            torch.manual_seed(seed)
            return torch.stack([r.replay(ie)[0].clone() for _ in range(n)])

        s1, s1b, s2 = seq(11), seq(11), seq(12)
        N = 3000
        exp = proc_dist(tr["pred_frames"][0]["logits"][0])
        torch.manual_seed(3)
        acc = torch.empty(N, r.n_steps, dtype=torch.long, device=dev)      # no per-replay sync
        for i in range(N):
            acc[i].copy_(r.replay(ie)[0])
        torch.cuda.synchronize()
        torch.manual_seed(4)
        e = torch.multinomial(exp.expand(N, -1), 1)[:, 0]
        cnt_g, cnt_e = torch.bincount(acc[:, 0], minlength=V), torch.bincount(e, minlength=V)
        replay_ms_syncfree = timed_replay(lambda: r.replay(ie), 200)
        dof = int((exp > 1e-6).sum()) - 1
        return {"eager_rng_stream_untouched_by_capture": untouched,
                "same_seed_same_replay_sequence": bool(torch.equal(s1, s1b)),
                "diff_seed_diff_sequence": not bool(torch.equal(s1, s2)),
                "distinct_of_40": int(len({tuple(x.tolist()) for x in s1})),
                "window_overlap_20_vs_20": int(len({tuple(x.tolist()) for x in s1[:20]} &
                                                      {tuple(x.tolist()) for x in s1[20:]})),
                "step0_dist_chi2_graph": chi2(cnt_g, exp), "step0_dist_chi2_eager": chi2(cnt_e, exp),
                "dof": dof, "chi2_crit_p001": round(dof + 3.0 * (2 * dof) ** 0.5, 1),
                "graph_counts_nnz": int((cnt_g > 0).sum()), "eager_counts_nnz": int((cnt_e > 0).sum()),
                "tokens_min": int(s1.min()), "tokens_max": int(s1.max()), "vocab": V,
                "graph_matches_official_processor_support": bool(int((cnt_g > 0).nonzero().max()) < int(torch.topk(exp, 50).indices.max()) + 1),
                "replay_ms_syncfree": replay_ms_syncfree}

    run("T3_pred_ingraph_rng", t_pred_rng)

    # ------------------------------------------------------------------ T4
    def t_lean():
        with GraphRuntime(tts, "lean_eager") as rt:
            codes, wav, sr, wall = generate(tts, text=text, instruct=instruct, max_new_tokens=a.frames, seed=a.seed)
        pcm_equal = bool(wav.shape == tr["wav"].shape and np.array_equal(wav, tr["wav"]))
        return {"codes_bit_exact": bool(torch.equal(codes, tr["codes"])), "codes_shape": list(codes.shape),
                "official_codes_shape": list(tr["codes"].shape),
                "pcm_bit_exact": pcm_equal, "wall_s": round(wall, 3),
                "runtime_stats": json.loads(json.dumps(rt.stats, default=str))}

    run("T4_lean_eager_vs_official", t_lean)

    # ------------------------------------------------------------------ T5
    def t_exact():
        res = {}
        for attn in paths:
            rows = []
            for i in (0, 1, 15, 29, 30):
                if i >= T or (i > 0 and "kv" not in steps[i - 1]):
                    continue
                rn = TalkerStepRunner(talker, l0 + i + 1, None, attn=attn)
                bind(rn, i)
                with rn.attention():
                    rn.step()
                eager, hid_e = rn.logits[0, 0].float().clone(), rn.hidden.clone()
                rn.build()
                rn.graph.replay()
                rows.append({"step": i, "kv_len": l0 + i + 1,
                             "eager_vs_official": cmp_logits(eager, steps[i]["logits"]),
                             **dist_metrics(eager, steps[i]["logits"]),
                             "graph_vs_eager": cmp_logits(rn.logits[0, 0].float(), eager),
                             "hidden_graph_vs_eager": cmp_logits(rn.hidden, hid_e),
                             "codec_ids_equal": bool(torch.equal(rn.codes[i], steps[i]["codec_ids"][0])),
                             "capture_ms": rn.capture_ms})
                del rn
            res[attn] = {"steps": [x["step"] for x in rows],
                         "all_eager_bit_exact": all(x["eager_vs_official"]["bit_exact"] for x in rows),
                         "all_graph_bit_exact": all(x["graph_vs_eager"]["bit_exact"] for x in rows),
                         "all_hidden_graph_bit_exact": all(x["hidden_graph_vs_eager"]["bit_exact"] for x in rows),
                         "all_top1_equal": all(x["top1_equal"] for x in rows),
                         "max_abs": max(x["eager_vs_official"]["max_abs"] for x in rows),
                         "max_kl": max(x["kl_ref_vs_cand"] for x in rows),
                         "detail": rows}
        return res

    run("T5_talker_step_exact_len", t_exact)

    # ------------------------------------------------------------------ T6
    def t_bucket():
        idx = [i for i in (0, 1, 15, 29, 30) if i < T and (i == 0 or "kv" in steps[i - 1])]
        res = {}
        for cap in (BUCKETS[:4] if a.official_only else BUCKETS):
            if cap <= l0 + 1:                               # a bucket that cannot hold this prompt
                continue                                    # is never selected for it (UnsupportedGraph)
            # the official attention materialises 16-head K/V per layer: ~52 KB per cached
            # token of graph pool, so it is only probed up to 2048 on a 24 GB card
            for attn in (paths if cap <= 2048 else ("gqa",)):
                m0 = mem()
                rn = TalkerStepRunner(talker, cap, None, attn=attn)
                rows = []
                for i in idx:                               # eager step on a bucket-sized cache
                    bind(rn, i)
                    with rn.attention():
                        rn.step()
                    rows.append({"step": i, "kv_len": l0 + i + 1,
                                 **cmp_logits(rn.logits[0, 0].float(), steps[i]["logits"]),
                                 **dist_metrics(rn.logits[0, 0].float(), steps[i]["logits"])})
                rn.build()                                  # captured step on the same bucket
                m1 = mem()
                bind(rn, idx[0])
                rn.graph.replay()
                torch.cuda.synchronize()
                graph_out = rn.logits[0, 0].float().clone()
                with rn.attention():
                    rn.step()                               # eager reference for the identical state
                eager_out = rn.logits[0, 0].float().clone()
                res[f"cap{cap}_{attn}"] = {
                    "static_cache_mb": round(2 * rn.n_layers * 8 * cap * 128 * 2 / 2**20, 1),
                    "runner_mb_including_graph_pool": round(m1["alloc_mb"] - m0["alloc_mb"], 1),
                    "capture_ms": rn.capture_ms,
                    "graph_vs_eager": cmp_logits(graph_out, eager_out),
                    "bit_exact_steps": sum(r["bit_exact"] for r in rows), "steps": len(rows),
                    "top1_equal_steps": sum(r["top1_equal"] for r in rows),
                    "max_abs": max(r["max_abs"] for r in rows),
                    "max_kl": max(r["kl_ref_vs_cand"] for r in rows),
                    "min_top50_jaccard": min(r["top50_jaccard"] for r in rows),
                    "rows": rows}
                del rn
                torch.cuda.empty_cache()
        return res

    run("T6_talker_step_bucket_effect", t_bucket)

    # ------------------------------------------------------------------ T7
    def t_rollout():
        out = {}
        cap = next(b for b in BUCKETS if b > l0 + 1)      # the bucket this prompt would get
        for attn in paths:
            for tag, fused in (("step_only", False), ("fused_forced", True)):
                key = f"{tag}_{attn}"
                P = PredictorRunner(pred, GEN) if fused else None
                rn = TalkerStepRunner(talker, cap, P, attn=attn).build(forced=True)
                rn.begin(l0, pre["past_hidden"], pre["rope_deltas"], prompt["trailing_text_hidden"],
                         prompt["tts_pad_embed"], kv=_KV(pre["kv"]))
                rows = []
                for i in range(min(T, cap - l0)):
                    st = steps[i]
                    rn.ctrl[0], rn.ctrl[1] = st["token"], l0 + i
                    if fused:
                        P.forced_buf.copy_(st["codec_ids"][0, 1:])
                    else:
                        rn.seq_in.copy_(st["codec_ids"][0, 1:])
                    rn.graph.replay()
                    kv_equal = None
                    if "kv" in st:
                        kv_equal = all(
                            torch.equal(actual[:, :, :l0+i+1].contiguous().view(torch.uint8),
                                        expected.contiguous().view(torch.uint8))
                            for layer, pair in zip(rn.cache.layers, st["kv"], strict=True)
                            for actual, expected in zip((layer.keys, layer.values), pair, strict=True)
                        )
                    rows.append({"step": i, "valid_kv": kv_equal,
                                 **cmp_logits(rn.logits[0, 0].float(), st["logits"]),
                                 **dist_metrics(rn.logits[0, 0].float(), st["logits"]),
                                 "codec_ids_equal": bool(torch.equal(rn.codes[i], st["codec_ids"][0]))})
                out[key] = {"cap": cap, "frames": len(rows),
                            "valid_kv": {r["step"]: r["valid_kv"] for r in rows if r["valid_kv"] is not None},
                            "bit_exact_frames": sum(r["bit_exact"] for r in rows),
                            "top1_equal_frames": sum(r["top1_equal"] for r in rows),
                            "max_abs": max(r["max_abs"] for r in rows),
                            "mean_of_mean_abs": round(float(np.mean([r["mean_abs"] for r in rows])), 7),
                            "max_kl": max(r["kl_ref_vs_cand"] for r in rows),
                            "mean_kl": round(float(np.mean([r["kl_ref_vs_cand"] for r in rows])), 7),
                            "min_top50_jaccard": min(r["top50_jaccard"] for r in rows),
                            "all_codec_ids_equal": all(r["codec_ids_equal"] for r in rows),
                            "first_non_exact_step": next((r["step"] for r in rows if not r["bit_exact"]), None),
                            "per_step_max_abs": [r["max_abs"] for r in rows][:12], "capture_ms": rn.capture_ms}
                del rn, P
                torch.cuda.empty_cache()
        return out

    run("T7_talker_rollout_tf", t_rollout)

    # ------------------------------------------------------------------ T8
    def t_e2e():
        res = {}
        for backend in ("pred_graph", "talker_graph", "full_graph"):
            runs = []
            with GraphRuntime(tts, backend, hint_frames=T, step_attention=a.step_attention,
                             allow_gqa=(a.step_attention == "gqa")) as rt:  # bounded research diagnostics (QGC07)
                for rep in range(2):
                    codes, wav, sr, wall = generate(tts, text=text, instruct=instruct,
                                                    max_new_tokens=a.frames, seed=a.seed)
                    runs.append((codes, wav, wall))
                res[backend] = {"stats": json.loads(json.dumps(rt.stats, default=str))}
            c0, c1, ref = runs[0][0], runs[1][0], tr["codes"]
            wav0 = runs[0][1]
            n = min(c0.shape[0], ref.shape[0])
            same_pos = int((c0[:n, 0] == ref[:n, 0]).sum())
            res[backend].update({
                "frames": [int(r[0].shape[0]) for r in runs], "official_frames": int(ref.shape[0]),
                "step_attention": rt.stats.get("step_attention"),
                "frames_by_attention": rt.stats.get("frames_by_attention"),
                "deterministic_same_seed": bool(torch.equal(c0, c1)),
                "cb0_agreement": round(same_pos / max(n, 1), 4), "agreeing_positions": same_pos, "compared": n,
                "first_divergence": next((i for i in range(n) if int(c0[i, 0]) != int(ref[i, 0])), None),
                "codes_bit_exact_vs_official": bool(c0.shape == ref.shape and torch.equal(c0, ref)),
                "pcm_bit_exact_vs_official": bool(wav0.shape == tr["wav"].shape and np.array_equal(wav0, tr["wav"])),
                "wall_s": [round(r[2], 3) for r in runs],
                "ms_per_frame": [round(r[2] * 1e3 / max(r[0].shape[0], 1), 2) for r in runs],
                "audio_s": [round(len(r[1]) / sr, 3) for r in runs],
                "pcm_sha256_12": [__import__("hashlib").sha256(r[1].tobytes()).hexdigest()[:12] for r in runs]})
        return res

    run("T8_e2e_sampled", t_e2e)

    # ------------------------------------------------------------------ T9
    def t_micro():
        r = PredictorRunner(pred, GEN)
        r.build(False)
        ie = tr["pred_frames"][0]["inputs_embeds"]
        res = {"pred_graph_replay_ms": timed_replay(lambda: r.replay(ie), 100), "pred_capture_ms": r.capture_ms}
        t0 = time.perf_counter()
        for _ in range(10):
            r.run_eager(ie)
        torch.cuda.synchronize()
        res["pred_eager_replica_ms"] = round((time.perf_counter() - t0) * 100, 1)
        tk = tts.model.talker
        ph = pre["past_hidden"]
        t0 = time.perf_counter()
        for _ in range(10):
            tk.code_predictor.generate(inputs_embeds=torch.cat((ph, ph), dim=1), max_new_tokens=15, do_sample=True,
                                       top_p=1.0, top_k=50, temperature=0.9, output_hidden_states=True,
                                       return_dict_in_generate=True)
        torch.cuda.synchronize()
        res["pred_official_hf_ms"] = round((time.perf_counter() - t0) * 100, 1)
        res["step_replay"] = {}
        for cap in ((512, 1024, 2048) if a.official_only else (512, 1024, 4096)):
            for attn in (paths if cap <= 4096 else ("gqa",)):
                m0 = mem()
                rn = TalkerStepRunner(talker, cap, None, attn=attn).build()
                rn.begin(l0, pre["past_hidden"], pre["rope_deltas"], prompt["trailing_text_hidden"],
                         prompt["tts_pad_embed"], kv=_KV(pre["kv"]))
                bind(rn, 0)
                row = {"replay_ms": timed_replay(rn.graph.replay, 100), "capture_ms": rn.capture_ms,
                       "runner_mb_including_graph_pool": round(mem()["alloc_mb"] - m0["alloc_mb"], 1)}
                del rn
                torch.cuda.empty_cache()
                m0 = mem()
                rn = TalkerStepRunner(talker, cap, r, attn=attn).build()     # fused frame
                rn.begin(l0, pre["past_hidden"], pre["rope_deltas"], prompt["trailing_text_hidden"],
                         prompt["tts_pad_embed"], kv=_KV(pre["kv"]))
                bind(rn, 0)
                row.update({"fused_replay_ms": timed_replay(rn.graph.replay, 60), "fused_capture_ms": rn.capture_ms,
                            "fused_runner_mb": round(mem()["alloc_mb"] - m0["alloc_mb"], 1)})
                res["step_replay"][f"cap{cap}_{attn}"] = row
                del rn
                torch.cuda.empty_cache()
        return res

    run("T9_microbench", t_micro)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=str)
    ok = {k: v["status"] for k, v in R["tests"].items()}
    print("VERDICTS:", json.dumps(ok))
    return 0 if all(v == "OK" for v in ok.values()) else 1


if __name__ == "__main__":
    code = main()
    # after HIP-graph work this platform's interpreter can hang in teardown; the verdict
    # file is already written, so leave without running interpreter / DLL shutdown
    hard_exit(code)
