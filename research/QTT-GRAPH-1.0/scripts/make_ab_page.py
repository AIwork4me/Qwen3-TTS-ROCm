#!/usr/bin/env python
"""make_ab_page.py — QTT-GRAPH-1.0 / R7 Level 4: local blind A/B listening page.

For every (model, scenario, seed) of the formal benchmark the reference is the official B1
WAV; every other backend's WAV of the same seed is a candidate pair. Audio is copied under
neutral names, the X/Y order is shuffled with a recorded seed, and the key is revealed only by
the page's button. Nothing here approves anything: until a person listens and submits, every
non-identical pair is PENDING_HUMAN_REVIEW (Tier B at best).

Usage: .venv/Scripts/python.exe research/QTT-GRAPH-1.0/scripts/make_ab_page.py
Output: artifacts/QTT-GRAPH-1.0/listening/ab.html, ab_audio/, ab_key.json
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
OUT = os.path.join(REPO, "artifacts", "QTT-GRAPH-1.0", "listening")
LABEL = {"official": "B1 official (sdpa + MATH)", "lean_eager": "control: lean loop, no graph",
         "pred_graph": "F2 predictor graph", "talker_graph": "F3 talker step graph",
         "full_graph": "F4 full graph", "hybrid": "F5 hybrid"}
SEED = 20261213

HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>QTT-GRAPH-1.0 A/B 盲听</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:900px;margin:24px auto;padding:0 16px;line-height:1.5;color:#222}
.pair{border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:14px 0}
.pair h3{margin:0 0 6px;font-size:15px}
audio{width:320px;vertical-align:middle;margin-right:24px}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
button,select{font-size:14px;padding:4px 10px}
.key{display:none;margin-top:16px;background:#f6f6f6;padding:10px;border-radius:8px;font-size:13px;white-space:pre-wrap}
.note{color:#666;font-size:13px}
</style></head><body>
<h1>QTT-GRAPH-1.0 — A/B 盲听页（本机）</h1>
<p class="note">每一对里 X / Y 是同一文本、同一 seed 的两次生成。请只凭听感作答；提交前不会显示哪个是哪个。
答案保存在本页（点“显示答案”才展开），导出结果为 JSON。</p>
<div class="row"><button id="reveal">显示答案</button><button id="export">导出我的作答 (JSON)</button>
<span class="note">进度自动保存在浏览器 localStorage。</span></div>
<div id="pairs"></div>
<div class="key" id="key"></div>
<script>
const DATA = __DATA__;
const KEY = __KEY__;
const store = JSON.parse(localStorage.getItem("qtt_ab") || "{}");
function save(){localStorage.setItem("qtt_ab", JSON.stringify(store));}
const el = document.getElementById("pairs");
DATA.forEach((p, i) => {
  const d = document.createElement("div"); d.className = "pair";
  d.innerHTML = `<h3>#${i + 1} ${p.title}</h3>
    <div class="row"><b>X</b><audio controls preload="none" src="${p.x}"></audio>
    <b>Y</b><audio controls preload="none" src="${p.y}"></audio></div>
    <div class="row">偏好：<label><input type="radio" name="c${i}" value="X"> X 更好</label>
    <label><input type="radio" name="c${i}" value="Y"> Y 更好</label>
    <label><input type="radio" name="c${i}" value="same"> 听不出差别</label>
    <label><input type="radio" name="c${i}" value="bad_both"> 两者都有问题</label>
    &nbsp; 备注 <input size="42" id="n${i}" placeholder="例如：X 有金属感 / 漏字"></div>`;
  el.appendChild(d);
  const v = store[p.id] || {};
  d.querySelectorAll(`input[name=c${i}]`).forEach(r => { r.checked = r.value === v.choice; r.onchange = () => { store[p.id] = {...(store[p.id]||{}), choice: r.value}; save(); }; });
  const n = d.querySelector(`#n${i}`); n.value = v.note || ""; n.onchange = () => { store[p.id] = {...(store[p.id]||{}), note: n.value}; save(); };
});
document.getElementById("reveal").onclick = () => {
  const k = document.getElementById("key"); k.style.display = "block";
  k.textContent = DATA.map((p, i) => `#${i + 1} ${p.title}\\n   X = ${KEY[p.id].x}\\n   Y = ${KEY[p.id].y}\\n   PCM 是否逐位相同: ${KEY[p.id].identical ? "是（哈希一致）" : "否"}`).join("\\n");
};
document.getElementById("export").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify({submitted_at: new Date().toISOString(), answers: store}, null, 1)], {type: "application/json"}));
  a.download = "qtt_ab_answers.json"; a.click();
};
</script></body></html>
"""


def main() -> int:
    files = sorted(f for f in os.listdir(os.path.join(MISSION, "benchmark"))
                   if f.startswith("h2h_") and f.endswith(".json") and "summary" not in f)
    recs = []
    for f in files:
        d = json.load(open(os.path.join(MISSION, "benchmark", f), encoding="utf-8"))
        for r in d["records"]:
            r["_model"], r["_attn"], r["_tag"] = d["model"], d["attn"], d["tag"]
            recs.append(r)
    refs = {(r["_model"], r["scenario"], r["seed"]): r for r in recs if r["backend"] == "official" and r["_attn"] == "sdpa_math"}
    audio_dir = os.path.join(OUT, "ab_audio")
    shutil.rmtree(audio_dir, ignore_errors=True)
    os.makedirs(audio_dir, exist_ok=True)
    rnd = random.Random(SEED)
    pairs, key = [], {}
    for r in sorted(recs, key=lambda r: (r["_model"], r["scenario"], r["seed"], r["backend"])):
        if r["backend"] == "official":
            continue
        ref = refs.get((r["_model"], r["scenario"], r["seed"]))
        if ref is None:
            continue
        pid = f"{r['_model']}-{r['scenario']}-seed{r['seed']}-{r['backend']}"
        names = {}
        for tag, src in (("A", ref["wav"]), ("B", r["wav"])):
            dst = os.path.join(audio_dir, f"{pid}_{tag}.wav")
            if not os.path.exists(os.path.join(REPO, src)):
                break
            shutil.copyfile(os.path.join(REPO, src), dst)
            names[tag] = os.path.relpath(dst, OUT).replace("\\", "/")
        if len(names) != 2:
            continue
        swap = rnd.random() < 0.5
        x, y = (names["B"], names["A"]) if swap else (names["A"], names["B"])
        identical = ref["pcm_sha256"] == r["pcm_sha256"] and ref["codes_sha256"] == r["codes_sha256"]
        key[pid] = {"x": LABEL.get("official" if not swap else r["backend"], r["backend"]),
                    "y": LABEL.get(r["backend"] if not swap else "official", r["backend"]), "identical": identical,
                    "x_wav": ref["wav"] if not swap else r["wav"], "y_wav": r["wav"] if not swap else ref["wav"]}
        pairs.append({"id": pid, "title": f"{r['_model']} / {r['scenario']} / seed {r['seed']} / {r['text_chars']} 字", "x": x, "y": y})
    if not pairs:
        print("no pairs (run bench_h2h.py first)")
        return 1
    page = HTML.replace("__DATA__", json.dumps(pairs, ensure_ascii=False)).replace("__KEY__", json.dumps(key, ensure_ascii=False))
    open(os.path.join(OUT, "ab.html"), "w", encoding="utf-8").write(page)
    json.dump({"shuffle_seed": SEED, "status": "PENDING_HUMAN_REVIEW", "pairs": key}, open(os.path.join(OUT, "ab_key.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"written {os.path.join(OUT, 'ab.html')} with {len(pairs)} pairs "
          f"({sum(1 for v in key.values() if v['identical'])} bit-identical)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
