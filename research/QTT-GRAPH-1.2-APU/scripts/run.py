"""Single-process APU study worker. Run from repository root."""

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
OLD = ROOT / "research/QTT-GRAPH-1.0"
D = Path(os.environ.get("QTT_DATA", Path.home() / "QTT-data12"))
sys.path[:0] = list(map(str, (ROOT / "src", OLD, OLD / "scripts")))
import bench_h2h as h
from bench_h2h import GraphRuntime, b0, loader, np, sf, torch
from torch.backends import cuda

clock = time.perf_counter
sync = torch.cuda.synchronize
names = dict(
    zip(
        ["F0", "F1", "F2", "F3", "F4", "F5"],
        ["lean_eager", "static_eager", "pred_graph", "talker_graph", "full_graph", "hybrid"],
    )
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def describe(x):
    return {"shape": list(x.shape), "dtype": str(x.dtype), "sha256": sha(x.tobytes())}


def text(s):
    return b0.spoken_text(b0.ASSETS["texts"][h.SCEN[s][1]]["display_text"])[0]


def setup(b):
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151")
    if b not in ("B0", "B2"):
        cuda.enable_flash_sdp(b == "B3")
        cuda.enable_mem_efficient_sdp(b == "B4")
        cuda.enable_math_sdp(b not in ("B3", "B4"))
        cuda.enable_cudnn_sdp(False)


def metadata(tag, model):
    files = [
        *OLD.glob("qtt/*.py"),
        OLD / "scripts/bench_h2h.py",
        OLD / "scripts/bench_b0.py",
        OLD / "configs/f01_assets.json",
        *Path("src/qwen3_tts_rocm").glob("*.py"),
        *Path(__file__).resolve().parent.glob("*.py"),
    ]
    path = ROOT / "models" / ("Qwen3-TTS-12Hz-1.7B-" + ("Base" if model == "base" else "VoiceDesign"))
    # Preserve exact bytes even on Windows checkouts with mixed line endings.
    snapshot = D / "source"
    snapshot.mkdir(exist_ok=True)
    for f in files:
        data = f.read_bytes()
        target = snapshot / sha(data)
        if not target.exists():
            target.write_bytes(data)
    return {
        "tag": tag,
        "utc": stamp(),
        "pid": os.getpid(),
        "commit": git("rev-parse", "HEAD"),
        "status": git("status", "--porcelain"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "sources": {str(p.resolve().relative_to(ROOT).as_posix()): sha(p.read_bytes()) for p in files},
        "weights": {
            p.relative_to(path).as_posix(): hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
            for p in path.rglob("*.safetensors")
        },
        "model": model,
        "generation": json.loads((path / "generation_config.json").read_bytes()),
        "records": [],
    }


class Study:
    def __init__(self, tag, kind, attn="B1"):
        self.tag, self.kind = tag, kind
        self.path = D / (tag + ".json")
        if self.path.exists():
            raise FileExistsError(self.path)
        self.scenes = [kind + "_short", kind + "_tech"]
        setup(attn)
        m = "base" if kind == "base" else "voice-design"
        self.data = metadata(tag, m)
        self.save()
        start = clock()
        self.tts = loader.load(m, attn_implementation="eager" if attn == "B2" else "sdpa")
        sync()
        self.data["load_s"] = clock() - start
        p = next(self.tts.model.talker.parameters())
        assert p.is_cuda and p.dtype == torch.bfloat16
        self.data["attn"] = self.tts.model.talker.config._attn_implementation
        if kind == "base":
            ref = D / "ref.wav"
            self.data["reference"] = sha(ref.read_bytes())
            start = clock()
            self.prompt = self.tts.create_voice_clone_prompt(
                ref_audio=str(ref), ref_text=text("vd_short")
            )
            sync()
            self.data["reference_encode_s"] = clock() - start
        self.save()
        print(tag, "load", self.data["load_s"], flush=True)

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str), encoding="utf8")
        tmp.replace(self.path)

    def one(self, s, b, role, rt=None, seed=None, limit=None, desc=None, params=None):
        tk = self.tts.model.talker
        st = self.tts.model.speech_tokenizer
        before = json.loads(json.dumps(rt.stats, default=str)) if rt else {}
        if rt:
            rt.install()
        orig, decode = tk.generate, st.decode
        box = {}

        def generate(*args, **kw):
            res = orig(*args, **kw)
            box.update(seq=res.sequences, l0=kw["inputs_embeds"].shape[1], cap=kw["max_new_tokens"])
            return res

        def observe(items, *args, **kw):
            box["codes"] = items[0]["audio_codes"]
            return decode(items, *args, **kw)

        tk.generate, st.decode = generate, observe
        kw = dict(text=text(s), language="auto", **(params or {}))
        if limit:
            kw["max_new_tokens"] = limit
        if self.kind == "vd":
            kw["instruct"] = desc or b0.ASSETS["voice_description_v4_0"]
            fn = self.tts.generate_voice_design
        else:
            kw["voice_clone_prompt"] = self.prompt
            fn = self.tts.generate_voice_clone
        config = {k: v for k, v in kw.items() if k != "voice_clone_prompt"}
        config.update(
            seed=seed, reference=self.data.get("reference"), generation=self.data["generation"]
        )
        utc = stamp()
        try:
            if seed is not None:
                torch.manual_seed(seed)
            sync()
            torch.cuda.reset_peak_memory_stats()
            start = clock()
            wavs, sr = fn(**kw)
            sync()
            wall = clock() - start
            peak = [
                f() / 2**20 for f in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)
            ]
        finally:
            tk.generate, st.decode = orig, decode
            if rt:
                rt.remove()
        rng = sha(torch.cuda.get_rng_state().numpy().tobytes())
        pcm = np.asarray(wavs[0])
        codes = box["codes"].detach().cpu().numpy()
        seq = box["seq"]
        eos = int(seq[0, -1])
        n = seq.shape[1] - 1
        assert n > 0 and n <= len(codes)
        raw = codes[-n:]
        stem = f"{self.tag}-{len(self.data['records']):02}-{s}-{b}"
        delta = h._rt_delta(rt, before) if rt else {}
        pool = sum(
            x["total_size"]
            for x in torch.cuda.memory_snapshot()
            if tuple(x.get("segment_pool_id", (0, 0))) != (0, 0)
        )
        row = {
            "id": stem,
            "utc": utc,
            "scenario": s,
            "backend": b,
            "role": role,
            "seed": seed,
            "wall_s": wall,
            "input_sha256": sha(json.dumps(config, sort_keys=True).encode()),
            "frames": n,
            "decoder_input": describe(codes),
            "tokens": describe(raw),
            "pcm": describe(pcm),
            "sr": sr,
            "audio_s": len(pcm) / sr,
            "ms_frame": wall * 1000 / n,
            "realtime": len(pcm) / sr / wall,
            "rtf": wall * sr / len(pcm),
            "last": eos,
            "natural": eos == tk.config.codec_eos_token_id,
            "cap": box["cap"],
            "l0": box["l0"],
            "kv": box["l0"] + n,
            "rng": rng,
            "runtime": delta,
            "allocated_MiB": peak[0],
            "reserved_MiB": peak[1],
            "process_pool_MiB": pool / 2**20,
        }
        if role != "SMOKE":
            np.savez(D / (stem + ".npz"), pcm=pcm, tokens=raw)
            sf.write(D / (stem + ".wav"), pcm, sr, subtype="FLOAT")
            row["wav_sha256"] = sha((D / (stem + ".wav")).read_bytes())
        if b == "B2" and s == "vd_short" and role == "DEBUG":
            sf.write(D / "ref.wav", pcm, sr, subtype="PCM_16")
        self.data["records"].append(row)
        self.save()
        print(
            stem,
            round(wall, 3),
            n,
            len(codes),
            eos,
            row["cap"],
            row["tokens"]["sha256"][:10],
            row["pcm"]["sha256"][:10],
            delta,
            flush=True,
        )
        return row


def run(tag, kind, mode):
    a = Study(tag, kind, mode if mode.startswith("B") else "B1")
    s = a.scenes[0]
    if mode.startswith("B"):
        a.one(s, mode, "SMOKE", seed=777, limit=48)
        for sc in a.scenes:
            a.one(sc, mode, "DEBUG", seed=h.SCEN[sc][2])
    elif mode == "ablation":
        for b in ["B1", *names]:
            rt = GraphRuntime(a.tts, names[b]) if b in names else None
            a.one(s, b, "SMOKE", rt, 777, 48)
            for sc in a.scenes:
                a.one(sc, b, "ABLATION", rt, h.SCEN[sc][2])
    elif mode == "long":
        for b in ["B1", "F2"]:
            rt = GraphRuntime(a.tts, names[b]) if b in names else None
            a.one("vd_long", b, "LONG", rt, 104, 4096)
    a.data["done"] = True
    a.save()


if __name__ == "__main__":
    run(*sys.argv[1:])
    h.hard_exit(0)
