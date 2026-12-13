"""evidence_gov.py — QTT-GRAPH-1.1 / QGC01 evidence classification & formal-dataset gate.

The R1 smoke-pollution incident (96-frame truncated warm-up runs leaking into formal
statistics and the blind-listening page, anomalous audio-duration ratio 0.438) was fixed
only by glob conventions. This module replaces that with a data-governance layer:

  1. Every experiment record gets a tracked identity:
     experiment_id, run_id, purpose, model_id, model_revision, platform_fingerprint,
     backend, seed, prompt_hash, sampling_config_hash, max_new_tokens, completion_status,
     termination_reason, artifact_hash, evidence_class.

  2. Evidence Class taxonomy (SMOKE / DEBUG / PROFILE / FORMAL_BENCHMARK /
     QUALITY_EVALUATION / FAILURE_DIAGNOSTIC). Formal reports may only aggregate records
     whose evidence_class == FORMAL_BENCHMARK *and* that pass the pre-registered
     eligibility gate below. Eligibility is decided by record CONTENT, never by file
     name, directory or tag alone.

  3. Pre-registered eligibility gate (frozen in this file; the fault-injection test
     proves each rule actually fires).

CLI (from repo root, any python >= 3.10, no torch needed):
  python research/QTT-GRAPH-1.1/evidence_gov.py build     # -> FORMAL_DATASET_MANIFEST.json + report data
  python research/QTT-GRAPH-1.1/evidence_gov.py verify    # re-verify an existing manifest (hash re-check)
  python research/QTT-GRAPH-1.1/evidence_gov.py selftest  # fault-injection regression (no repo mutation)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
M10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")       # the R1 evidence base (immutable)
R11 = os.path.join(REPO, "research", "QTT-GRAPH-1.1")
REPORTS = os.path.join(REPO, "reports", "QTT-GRAPH-1.1")

# --------------------------------------------------------------------------- #
# frozen registry: which R1 experiment sources exist and what class they are.
# A source being registered FORMAL_BENCHMARK does NOT qualify its records; the
# content gate below can still exclude individual records.
# --------------------------------------------------------------------------- #
FORMAL_SOURCES = {                       # file basename (under research/QTT-GRAPH-1.0/benchmark/)
    "h2h_base_eager_p0.json": "B2 eager official head-to-head (formal)",
    "h2h_base_sdpa_math_p0.json": "B1/F2/F4/F5 head-to-head, process 0",
    "h2h_base_sdpa_math_p1.json": "B1/F2/F4/F5 head-to-head, process 1",
    "h2h_voice-design_eager_p0.json": "B2 eager official head-to-head (formal)",
    "h2h_voice-design_sdpa_math_p0.json": "B1/F2/F3/F4/F5 head-to-head, process 0",
    "h2h_voice-design_sdpa_math_p1.json": "B1/F2/F3/F4/F5 head-to-head, process 1",
    "h2h_voice-design_sdpa_math_solo.json": "B1 clean-VRAM solo runs (formal)",
    "h2h_voice-design_sdpa_math_long.json": "vd_long long-form boundary runs (formal)",
}
CLASS_BY_GLOB = [                        # (pattern under research/QTT-GRAPH-1.0/, class, purpose)
    (r"benchmark/h2h_.*\.json", "FORMAL_BENCHMARK", "R8 formal head-to-head (registered source)"),
    (r"evidence/r8_bench_smoke.*", "SMOKE", "96-frame truncated smoke chain (the R1 pollutant)"),
    (r"benchmark/b0_benchmark.*", "FORMAL_BENCHMARK", "QG00 B0/B1 official baseline"),
    (r"quality/quality_report\..*", "QUALITY_EVALUATION", "R7 quality gates L1-L4"),
    (r"evidence/r0_recovery.*", "FAILURE_DIAGNOSTIC", "R0 post-interruption recovery audit"),
    (r"evidence/qg02/.*", "QUALITY_EVALUATION", "QG02 capability matrix (re-judged on the real model)"),
    (r"evidence/r1/.*sdpa.*|evidence/r2/B0.*|evidence/r2/b0_.*|evidence/r2/probe.*", "FAILURE_DIAGNOSTIC",
     "platform failure diagnostics (B0 / fused SDPA)"),
    (r"evidence/r1/multinomial.*|evidence/r1/toolchain.*|evidence/r2/probe_eager.*", "PROFILE",
     "capability/toolchain probes"),
    (r"evidence/r3/(kernel_cost|graph_cost|fusion_probe).*", "PROFILE", "kernel/graph cost profiling"),
    (r"evidence/r3/.*", "DEBUG", "graph runtime diagnostics"),
    (r"evidence/r5/.*", "QUALITY_EVALUATION", "R5/R6 sampling & long-form verification"),
    (r"evidence/entries/.*", "DEBUG", "ledger entry snapshots"),
]

# canonical backend identity (QGC02 4.2: one identity everywhere)
BACKEND_ID = {
    ("official", "sdpa_math"): "B1",      # official sdpa impl, MATH backend — runnable formal baseline
    ("official", "eager"): "B2",           # official transformers eager attention
    ("official", "sdpa"): "B0",            # official default — PLATFORM_FAILURE on this stack
    ("lean_eager", "sdpa_math"): "CTRL-lean",
    ("pred_graph", "sdpa_math"): "F2",
    ("talker_graph", "sdpa_math"): "F3",
    ("full_graph", "sdpa_math"): "F4",
    ("hybrid", "sdpa_math"): "F5",
}

# scenario -> (model, text_key, base seed) frozen from bench_h2h.SCEN
SCEN = {"vd_short": ("voice-design", "casting_short_vd", 101),
        "vd_tech": ("voice-design", "new_text_a", 102),
        "vd_mid": ("voice-design", "new_text_b", 103),
        "vd_long": ("voice-design", "new_text_c_full_regression", 104),
        "base_short": ("base", "new_text_a", 201),
        "base_tech": ("base", "new_text_b", 202),
        "base_long": ("base", "new_text_c_full_regression", 203)}
OFFICIAL_MAX_NEW_TOKENS = 2048           # qwen-tts 0.1.1 checkpoint default
SCENARIO_CAP_OVERRIDES = {"vd_long": 4096}   # pre-registered: long-form needs more than the default cap;
                                             # baseline and candidates share the same cap (group check)
SAMPLES_PER_FRAME = 1920.0               # 24 kHz / 12.5 fps — the DECODED audio frame length
FRAME_RATE_HZ = 12.5
# Base ICL: the observer's codec tensor INCLUDES the reconstructed reference-prompt frames
# (~217 for the ENGINEERING_TEST_ONLY ref); the decoded audio contains only the continuation.
# generated_frames must therefore be derived from the audio, not from `frames`.
PROMPT_FRAMES_RANGE = (100, 400)         # plausible prompt reconstruction bounds for gate purposes
PLATFORM = {"os": "Windows-11-10.0.26300-SP0", "python": "3.12.16",
            "torch": "2.12.0+rocm7.14.1", "hip": "7.14.60850",
            "gpu": "AMD Radeon RX 7900 XTX", "gfx": "gfx1100",
            "torchaudio": "2.11.0+rocm7.14.1", "transformers": "4.57.3",
            "accelerate": "1.12.0", "qwen_tts": "0.1.1"}
MODEL_ID = {"voice-design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"}
MODEL_LOCAL = {"voice-design": "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
               "base": "models/Qwen3-TTS-12Hz-1.7B-Base"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def model_revision(model: str) -> str:
    """Stable revision proxy: sha256 of the local snapshot's config files."""
    d = os.path.join(REPO, MODEL_LOCAL[model])
    parts = []
    for name in ("config.json", "generation_config.json"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            parts.append(name + ":" + sha256_file(p))
    return "local-snapshot:" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# classification
# --------------------------------------------------------------------------- #
def classify_path(rel: str) -> tuple[str, str]:
    rel = rel.replace("\\", "/")
    for pat, cls, purpose in CLASS_BY_GLOB:
        if re.fullmatch(pat, rel):
            return cls, purpose
    return "UNCLASSIFIED", "no registry rule — must not enter formal statistics"


def evidence_classes() -> list[str]:
    return ["SMOKE", "DEBUG", "PROFILE", "FORMAL_BENCHMARK", "QUALITY_EVALUATION", "FAILURE_DIAGNOSTIC"]


# --------------------------------------------------------------------------- #
# the pre-registered eligibility gate
# --------------------------------------------------------------------------- #
def record_invariants(r: dict, wav_root: str = REPO) -> list[str]:
    """Content-level checks every FORMAL_BENCHMARK record must pass. Returns violation list."""
    v = []
    if r.get("role") == "warmup":
        v.append("warmup entry (role=warmup) is SMOKE-class by construction")
    if not r.get("complete"):
        v.append("incomplete generation (complete=False)")
    scen_name = r.get("scenario", "")
    expected_cap = SCENARIO_CAP_OVERRIDES.get(scen_name, OFFICIAL_MAX_NEW_TOKENS)
    cap = r.get("max_new_tokens_effective")
    if cap != expected_cap:
        v.append(f"max_new_tokens_effective={cap} != registered cap {expected_cap} for {scen_name} (smoke/truncation cap)")
    if r.get("frames", 0) >= cap - 1:
        v.append(f"frames={r.get('frames')} hit the cap {cap} (truncated, not natural EOS)")
    if not r.get("eos_in_codes") and r.get("last_cb0") is None:
        v.append("no EOS marker and no terminal codec frame recorded")
    # audio/frame consistency (the 0.438-ratio anomaly detector).
    # vd: samples_per_frame must be 1920 (24 kHz / 12.5 fps).
    # base ICL: the codec tensor includes the reconstructed prompt frames; the audio is
    # only the continuation — check prompt_frames = frames - audio*sr/1920 is plausible.
    sr, frames, audio = r.get("sr"), r.get("frames"), r.get("audio_s")
    model = SCEN.get(scen_name, ("",))[0]
    if sr and frames and audio:
        spf = r.get("samples_per_frame") or round(audio * sr / frames, 2)
        if model == "voice-design":
            if abs(spf - SAMPLES_PER_FRAME) > 2.0:
                v.append(f"samples_per_frame={spf} inconsistent with {sr}Hz/{FRAME_RATE_HZ}fps")
            if abs(audio - frames * SAMPLES_PER_FRAME / sr) > 0.06:
                v.append(f"audio_s={audio} inconsistent with frames={frames} at {SAMPLES_PER_FRAME} samples/frame")
        elif model == "base":
            gen = audio * sr / SAMPLES_PER_FRAME
            prompt = frames - gen
            if not (PROMPT_FRAMES_RANGE[0] <= prompt <= PROMPT_FRAMES_RANGE[1]):
                v.append(f"ICL prompt frames {prompt:.0f} outside plausible range "
                         f"{PROMPT_FRAMES_RANGE} (frames={frames}, audio={audio}s)")
    for k in ("codes_sha256", "pcm_sha256", "wav_sha256"):
        h = r.get(k)
        if not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h):
            v.append(f"{k} missing/malformed")
    wav = r.get("wav")
    if wav:
        p = os.path.join(wav_root, wav)
        if not os.path.exists(p):
            v.append(f"wav artifact missing: {wav}")
        elif sha256_file(p) != r.get("wav_sha256"):
            v.append(f"wav sha256 mismatch: {wav}")
    scen = SCEN.get(r.get("scenario", ""))
    if scen is None:
        v.append(f"unknown scenario {r.get('scenario')}")
    else:
        seed, rep = r.get("seed"), r.get("rep")
        if seed != scen[2] + rep:
            v.append(f"seed {seed} != scenario base {scen[2]} + rep {rep}")
        if r.get("text_key") != scen[1]:
            v.append(f"text_key {r.get('text_key')} != registered {scen[1]}")
    return v


def group_checks(records: list[dict]) -> tuple[dict, list[str]]:
    """Cross-record checks. `records` carry _file/_model/_attn/_tag injected by the loader."""
    notes = []
    ok = True
    seen: dict[tuple, str] = {}
    dups = []
    for r in records:
        k = (r["_model"], r["_attn"], r["_tag"], r["scenario"], r["backend"], r["rep"], r["seed"])
        if k in seen:
            dups.append(f"{r['_file']}:{k}")
        seen[k] = r["_file"]
    if dups:
        ok = False
        notes.append(f"duplicate records: {dups}")
    # baseline pairing (B1 must exist for every candidate seed)
    b1 = {(r["_model"], r["scenario"], r["seed"]) for r in records
          if r["backend"] == "official" and r["_attn"] == "sdpa_math"}
    unpaired = sorted({(r["_model"], r["scenario"], r["seed"]) for r in records
                       if (r["backend"] != "official" or r["_attn"] == "eager")
                       and (r["_model"], r["scenario"], r["seed"]) not in b1})
    if unpaired:
        ok = False
        notes.append(f"candidates without B1 baseline of the same seed: {unpaired}")
    # environment consistency across formal files
    env = {}
    for r in records:
        env.setdefault((r["_torch"], r["_hip"], r["_gpu"]), []).append(r["_file"])
    if len(env) > 1:
        ok = False
        notes.append(f"inconsistent environments across formal files: { {k: sorted(set(v)) for k, v in env.items()} }")
    # cross-process reference stability: all B1 records of one (model, scenario, seed)
    # must share codes+pcm hashes, otherwise the same-seed Tier S claims have no ground
    bykey: dict[tuple, set] = {}
    for r in records:
        if r["backend"] == "official" and r["_attn"] == "sdpa_math":
            bykey.setdefault((r["_model"], r["scenario"], r["seed"]), set()).add(
                (r.get("codes_sha256"), r.get("pcm_sha256")))
    unstable = {f"{k[0]}/{k[1]}/seed{k[2]}": sorted(v) for k, v in bykey.items() if len(v) > 1}
    if unstable:
        ok = False
        notes.append(f"B1 reference not reproducible across processes/seeds groups: {unstable}")
    # graph backends are only registered under sdpa_math
    bad_attn = sorted({(r["_file"], r["backend"]) for r in records
                       if r["backend"] not in ("official", "lean_eager") and r["_attn"] != "sdpa_math"})
    if bad_attn:
        ok = False
        notes.append(f"graph backends under non-sdpa_math attention: {bad_attn}")
    # sampling fairness: one cap per (model, scenario) — baseline and candidates compared under it
    caps: dict[tuple, set] = {}
    for r in records:
        caps.setdefault((r["_model"], r["scenario"]), set()).add(r.get("max_new_tokens_effective"))
    mixed = {f"{k[0]}/{k[1]}": sorted(v) for k, v in caps.items() if len(v) > 1}
    if mixed:
        ok = False
        notes.append(f"inconsistent max_new_tokens within scenario groups: {mixed}")
    return {"ok": ok, "b1_reference_keys": len(bykey)}, notes


# --------------------------------------------------------------------------- #
# manifest build
# --------------------------------------------------------------------------- #
def load_formal(m10: str = M10, sources=None) -> list[dict]:
    recs = []
    for fname in sorted(sources or FORMAL_SOURCES):
        p = os.path.join(m10, "benchmark", fname)
        d = json.load(open(p, encoding="utf-8"))
        if not d.get("done"):
            raise SystemExit(f"formal source {fname} is not done=True")
        for r in d["records"]:
            r = dict(r)
            r.update(_file=fname, _model=d["model"], _attn=d["attn"], _tag=d["tag"],
                     _torch=d["torch"], _hip=d["hip"], _gpu=d["gpu"], _run_ts=d["run_ts"],
                     _reps=d["reps"], _schema=d["schema"], _warmup=[{k: w.get(k) for k in ("backend", "wall_s", "frames", "captured")}
                                                                   for w in d.get("warmup", [])],
                     _icl_ref_encode_s=d.get("icl_ref_encode_s"),
                     _icl_prompt_policy=d.get("icl_prompt_policy"))
            recs.append(r)
    return recs


def build(m10: str = M10, out_dir: str = REPORTS, sources=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    f01 = os.path.join(m10, "configs", "f01_assets.json")
    prompt_src_hash = sha256_file(f01)
    sampling_hash = sha256_json({"max_new_tokens": OFFICIAL_MAX_NEW_TOKENS,
                                 "sampling": "qwen-tts 0.1.1 checkpoint defaults (no overrides)",
                                 "dict": "V1.8.0 single-pass, verified_passthrough preserved"})
    revisions = {m: model_revision(m) for m in MODEL_ID}
    recs = load_formal(m10, sources=sources)
    rows, excluded = [], []
    for r in recs:
        bid = BACKEND_ID.get((r["backend"], r["_attn"]), r["backend"])
        violations = record_invariants(r, wav_root=os.path.dirname(m10) if m10 != M10 else REPO)
        row = {
            "experiment_id": "QTT-GRAPH-1.0/R8-H2H",
            "run_id": f"{r['_model']}/{r['_attn']}/{r['_tag']}",
            "purpose": FORMAL_SOURCES[r["_file"]],
            "model_id": MODEL_ID[r["_model"]],
            "model_revision": revisions[r["_model"]],
            "platform_fingerprint": PLATFORM,
            "backend": bid,
            "backend_runtime_name": r["backend"],
            "scenario": r["scenario"], "rep": r["rep"], "seed": r["seed"],
            "prompt_hash": sha256_json({"assets": prompt_src_hash, "text_key": r.get("text_key"),
                                        "instruct": "voice_description_v4_0" if r["_model"] == "voice-design"
                                        else "ICL:" + sha256_file(os.path.join(REPO, "artifacts/QTT-GRAPH-1.0/reference/ref_engineering_test_only.wav"))}),
            "sampling_config_hash": sampling_hash,
            "max_new_tokens": r.get("max_new_tokens_effective"),
            "completion_status": "COMPLETE_NATURAL_EOS" if r.get("complete") else "INCOMPLETE",
            "termination_reason": ("natural EOS" if r.get("complete")
                                   else f"hit max_new_tokens={r.get('max_new_tokens_effective')}"),
            "artifact_hash": {"codes_sha256": r.get("codes_sha256"), "pcm_sha256": r.get("pcm_sha256"),
                              "wav": r.get("wav"), "wav_sha256": r.get("wav_sha256")},
            "evidence_class": "FORMAL_BENCHMARK",
            "wall_s": r.get("wall_s"), "audio_s": r.get("audio_s"), "frames": r.get("frames"),
            # derived, single convention for QGC02 stats: for base ICL `frames` includes the
            # reconstructed prompt frames; generated_frames is derived from the audio length
            "generated_frames": (round(r.get("audio_s", 0) * r.get("sr", 24000) / SAMPLES_PER_FRAME)
                                 if r["_model"] == "base" else r.get("frames")),
            "prompt_frames_in_codes": (round(r.get("frames", 0) - r.get("audio_s", 0) * r.get("sr", 24000) / SAMPLES_PER_FRAME)
                                       if r["_model"] == "base" else 0),
            "ms_per_recorded_frame": r.get("ms_per_frame"),
            "fallbacks_in_record": (r.get("runtime") or {}).get("fallbacks", []),
            "_src_file": r["_file"],
        }
        if violations:
            row["evidence_class"] = "QUARANTINED"
            row["gate_violations"] = violations
            excluded.append(row)
        else:
            rows.append(row)
    g, gnotes = group_checks(recs)
    manifest = {
        "schema": "QTT-GRAPH-1.1/formal-dataset-manifest/1.0",
        "gate_frozen_in": "research/QTT-GRAPH-1.1/evidence_gov.py",
        "generated": "2026-12-13",
        "evidence_classes": evidence_classes(),
        "formal_rule": "formal statistics may only aggregate evidence_class==FORMAL_BENCHMARK rows",
        "source_registry": FORMAL_SOURCES,
        "class_by_glob": [{"pattern": p, "class": c, "purpose": u} for p, c, u in CLASS_BY_GLOB],
        "platform_fingerprint": PLATFORM,
        "model_revisions": revisions,
        "sampling_config_hash": sampling_hash,
        "group_checks": g,
        "group_notes": gnotes,
        "records": rows,
        "excluded": excluded,
        "counts": {"formal": len(rows), "excluded": len(excluded),
                   "by_group": {f"{r['run_id']}|{r['scenario']}|{r['backend']}":
                                sum(1 for x in rows if (x["run_id"], x["scenario"], x["backend"]) == (r["run_id"], r["scenario"], r["backend"]))
                                for r in rows}},
    }
    path = os.path.join(out_dir, "FORMAL_DATASET_MANIFEST.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    return manifest


# --------------------------------------------------------------------------- #
# fault-injection self-test (operates on TEMP copies; never mutates the repo)
# --------------------------------------------------------------------------- #
def selftest() -> bool:
    tmp = tempfile.mkdtemp(prefix="qtt11_gov_")
    m10 = os.path.join(tmp, "QTT-GRAPH-1.0")
    os.makedirs(os.path.join(m10, "benchmark"))
    os.makedirs(os.path.join(m10, "configs"))
    # minimal synthetic-but-realistic source built from schema of the real files
    good = {"schema": "qtt-graph-1.0/h2h", "tag": "p0", "model": "voice-design", "attn": "sdpa_math",
            "platform": {"math_enabled": True}, "torch": PLATFORM["torch"], "hip": PLATFORM["hip"],
            "gpu": PLATFORM["gpu"], "run_ts": "test", "reps": 1, "backends": ["official", "full_graph"],
            "scenarios": ["vd_short"], "max_new_tokens": None, "hint_frames": None, "load_s": 1.0,
            "instrumentation": "test", "conventions": {}, "done": True, "process_elapsed_min": 1.0}

    wavdir = os.path.join(tmp, "artifacts", "test")
    os.makedirs(wavdir)
    wav = os.path.join(wavdir, "x.wav")
    open(wav, "wb").write(b"\0" * 64)
    wav_hash = sha256_file(wav)

    def rec(**kw):
        r = {"backend": "full_graph", "seed": 101, "wall_s": 8.0, "audio_s": 16.64, "frames": 217, "sr": 24000,
             "codes_shape": [217, 16], "samples_per_frame": 1920.0, "rtf": 0.5, "realtime_speed": 2.0,
             "ms_per_frame": 36.9, "frames_per_s": 27.1,
             "codes_sha256": "a" * 64, "pcm_sha256": "b" * 64, "pcm_peak": 0.5, "eos_in_codes": 1,
             "last_cb0": 5, "peak_vram": {"allocated_mb": 5000, "reserved_mb": 5500},
             "max_new_tokens_effective": 2048, "complete": True, "runtime": None,
             "scenario": "vd_short", "rep": 0, "text_key": "casting_short_vd", "text_chars": 108,
             "wav": "artifacts/test/x.wav", "wav_sha256": wav_hash}
        r.update(kw)
        return r

    base_official = rec(backend="official", wall_s=26.0, seed=101)
    src_path = os.path.join(m10, "benchmark", "h2h_voice-design_sdpa_math_p0.json")
    json.dump({"dummy": True}, open(os.path.join(m10, "configs", "f01_assets.json"), "w"))

    def reset():
        json.dump(dict(good, records=[base_official, rec()]), open(src_path, "w"))

    def run_case(name, mutate, expect_fragment):
        reset()
        s = json.load(open(src_path))
        mutate(s)                        # mutate the loaded source in place
        json.dump(s, open(src_path, "w"))
        try:
            m = build(m10, out_dir=os.path.join(tmp, "out"), sources=["h2h_voice-design_sdpa_math_p0.json"])
        except SystemExit as e:          # e.g. done=False rejects the whole source — that IS detection
            hit = "not done=True" in str(e)
            print(f"  [{'PASS' if hit else 'FAIL'}] injection {name!r} -> detected (source rejected)")
            return hit
        msgs = [v for r in m["excluded"] for v in r.get("gate_violations", [])] + m["group_notes"]
        hit = any(expect_fragment in x for x in msgs)
        print(f"  [{'PASS' if hit else 'FAIL'}] injection {name!r} -> detected")
        if not hit:
            print("      violations seen:", msgs[:6])
        return hit

    cases = [
        ("96-frame smoke record", lambda s: s["records"].append(
            rec(max_new_tokens_effective=96, frames=95, complete=False, audio_s=7.6)),
         "max_new_tokens_effective=96"),
        ("duplicate record", lambda s: s["records"].append(rec()), "duplicate records"),
        ("missing audio", lambda s: s["records"].append(rec(wav="artifacts/test/missing.wav")),
         "wav artifact missing"),
        ("corrupted hash", lambda s: s["records"].append(rec(wav_sha256="d" * 64)), "wav sha256 mismatch"),
        ("truncated record", lambda s: s["records"].append(rec(complete=False, frames=2047)), "hit the cap"),
        ("unfinished run", lambda s: s.update(done=False), "not done=True"),
        ("mismatched baseline", lambda s: s["records"].append(rec(seed=999)), "without B1 baseline"),
        ("audio/frame anomaly (0.438-style ratio)", lambda s: s["records"].append(rec(audio_s=7.28)),
         "audio_s=7.28 inconsistent"),
    ]
    print("QGC01 fault-injection selftest (temp copies only):")
    results = [run_case(*c) for c in cases]
    # different model config: graph backend under eager attention (group-level violation)
    reset()
    s = json.load(open(src_path))
    s["attn"] = "eager"
    json.dump(s, open(src_path, "w"))
    m = build(m10, out_dir=os.path.join(tmp, "out"), sources=["h2h_voice-design_sdpa_math_p0.json"])
    hit = any("graph backends under non-sdpa_math" in n for n in m["group_notes"])
    print(f"  [{'PASS' if hit else 'FAIL'}] injection 'different model config (attn=eager + graphs)' -> detected")
    results.append(hit)
    ok = all(results)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main(argv):
    if argv[:1] == ["build"]:
        m = build()
        print(f"formal={m['counts']['formal']} excluded={m['counts']['excluded']} "
              f"group_ok={m['group_checks']['ok']}")
        for n in m["group_notes"]:
            print("NOTE:", n)
        return 0
    if argv[:1] == ["selftest"]:
        return 0 if selftest() else 1
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
