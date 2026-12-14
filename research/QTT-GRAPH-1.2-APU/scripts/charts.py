"""Editable bilingual teaching figures from archived observations. No GPU required."""

import csv
import gzip
import json
from html import escape
from statistics import median

import numpy as np
from playwright.sync_api import sync_playwright
from rebuild import A, B, read, sha, table, write

E = A / "evidence"
U = A / "education"
D = U / "data"
F = U / "figures"
old = A.parent / "QTT-GRAPH-1.1-S"
historical = read(old / "benchmark/final01_reconstruction.json")
old_abl = read(old / "evidence/qts01_ablation_voice-design.json")["summary"]
formal = read(B / "narrow_summary.json")
abl = read(B / "ablation_summary.json")
short = {r["backend"]: r for r in abl if r["scenario"] == "vd_short"}
proof = read(D / "proof.json")
long = read(E / "vdlong.json")["records"]
profiles = {b: read(E / ("prof" + b + ".json")) for b in ("B1", "F1", "F2", "F4")}
profiles_rows = []
spans = []
for b, p in profiles.items():
    events = p["events"]
    outer = {"B1": "talker_frame", "F2": "talker_frame", "F1": "static_frame", "F4": "full_replay"}[b]
    rows = [e for e in events if e["label"] == outer]
    keys = read(E / (b + "-operators.json"))
    t = json.loads(gzip.decompress((U / "traces" / (b + ".trace.json.gz")).read_bytes()))
    t0 = min(row["ts"] for row in t)
    spans.extend(
        {
            "backend": b,
            "label": e["name"],
            "start_ms": (e["ts"] - t0) / 1000,
            "duration_ms": e["dur"] / 1000,
        }
        for e in t
        if e["name"].startswith("APU/")
    )
    profiles_rows.append(
        {
            "backend": b,
            "scope": outer,
            "aten": sum(v["count"] for k, v in keys.items() if k.startswith("aten::")),
            "item": keys.get("aten::item", {}).get("count", 0),
            "mm": keys.get("aten::mm", {}).get("count", 0),
            "sdpa": keys.get("aten::scaled_dot_product_attention", {}).get("count", 0),
            "mean_host_ms": sum(e["host_ms"] for e in rows) / len(rows),
            "mean_stream_ms": sum(e["stream_ms"] for e in rows) / len(rows),
        }
    )
table(D / "trace_spans.csv", spans)
table(D / "profile.csv", profiles_rows)
fraction = sum(e["host_ms"] for e in profiles["B1"]["events"] if e["label"] == "predictor") / sum(
    e["host_ms"] for e in profiles["B1"]["events"] if e["label"] == "talker_frame"
)
xtx = {}
for f in (A.parent / "QTT-GRAPH-1.0/benchmark").glob("h2h_*_sdpa_math_q?.json"):
    for row in read(f)["records"]:
        if row["backend"] == "full_graph" and not row["runtime"]["captured_this_run_ms"]:
            xtx.setdefault(row["scenario"], []).append(row["peak_vram"]["allocated_mb"])
cross = []
for s, r in formal["scenes"].items():
    o = historical["C8_per_scenario"][s]
    cross.extend(
        [
            {
                "scenario": s,
                "gpu": "7900 XTX",
                "graph": "F4",
                "B1": o["median_B1_s"],
                "G": o["median_F4_s"],
                "speedup": o["median_paired_speedup"],
                "realtime": o["realtime_speed_median"],
                "n": o["n_warm"],
                "allocated_MiB": median(xtx[s]),
                "exact": o["all_warm_pairs_bit_exact"],
            },
            {
                "scenario": s,
                "gpu": "8060S",
                "graph": r["backend"],
                "B1": r["B1"],
                "G": r["G"],
                "speedup": r["speedup"],
                "realtime": r["realtime"],
                "n": r["warm"],
                "allocated_MiB": r["allocated_MiB"],
                "exact": r["exact"] == r["n"],
            },
        ]
    )
if cross:
    table(D / "cross.csv", cross)
ladder = []
for b, name in zip(
    ("B1", "F0", "F1", "F2", "F3", "F4", "F5"),
    ["official", "lean_eager", "static_eager", "pred_graph", "talker_graph", "full_graph", "hybrid"],
):
    r = short[b]
    o = old_abl["vd_short/" + name]
    ladder.append(
        {
            "backend": b,
            "apu_ms": r["ms_frame"],
            "apu_speed": r["speedup"],
            "xtx_ms": o["ms_per_frame_median"],
            "xtx_speed": o["speedup_vs_B1_same_seed_median"],
        }
    )
table(D / "ladder.csv", ladder)
c = short["F2"]["prime_capture_ms"]
gain = short["B1"]["ms_frame"] - short["F2"]["ms_frame"]
nstar = c / gain
curve = [{"frames": i, "estimated_ms": i * gain - c} for i in range(21)]
table(D / "capture_model.csv", curve)
wave = list(csv.DictReader((D / "waveform.csv").open()))
labels = [
    ("推理一帧，模型要做什么？", "VoiceDesign Short  /  B1 · seed 101 · PROFILE", "B1.trace · profB1"),
    (
        "同一组计算，三种提交方式",
        "原理示意  /  短线表示提交分组，方块表示前向",
        "qtt/core.py · profB1/F2/F4",
    ),
    (
        "一次重放占用多少主机时间？",
        "CPU Trace 重建  /  第 3 帧 · seed 101 · 原始桶",
        "traces/*.gz · trace_spans.csv",
    ),
    (
        "先看逐位一致，再看倍率",
        "VoiceDesign Short  /  8060S 单对 · 7900 XTX 两对",
        "ladder.csv · ablation_raw",
    ),
    ("两个数组，逐字节核验", "VoiceDesign Short  /  B1 vs F2 · seed 101", "proof.json · matrix.csv"),
    (
        "首次捕获需要多少帧回本？",
        "F2  /  单次捕获与短句均摊成本 · 线性估算",
        "capture_model.csv · ablation_raw",
    ),
    ("长文本保留动态缓存", "VoiceDesign Long  /  B1 vs F2 · seed 104", "vdlong.json · width.json"),
    ("两种架构，各自配对验证", "VD Short  /  F4 · 各机 B1 配对中位数", "cross.csv · narrow_summary"),
]
manifest = []
for portrait in (False, True):
    W, H = (1080, 1920) if portrait else (1920, 1080)
    for light in (False, True):
        bg, ink, dim, line, a, bad, blue = (
            ("#F5F7F4", "#0D2431", "#415964", "#D5DFDF", "#006E58", "#B13D18", "#2953AE")
            if light
            else ("#091520", "#F1F6FC", "#AAC0D2", "#243B4D", "#53E3BC", "#FF9468", "#85AFFF")
        )
        for idx, (title, scope, src) in enumerate(labels, 1):
            if idx == 8 and not cross:
                continue
            out = [
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><title>{title}</title>'
            ]

            def rect(x, y, w, h, color, r=0, opacity=1, out=out):
                out.append(
                    f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{color}" opacity="{opacity}"/>'
                )

            def txt(x, y, t, size=38, color=ink, weight=500, anchor="start", mono=False, out=out):
                family = "Consolas, Microsoft YaHei" if mono else "Segoe UI, Microsoft YaHei"
                out.append(
                    f'<text x="{x}" y="{y}" fill="{color}" font-family="{family}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(t))}</text>'
                )

            m = 70 if portrait else 96
            L = W - 2 * m

            def at(f, portrait=portrait):
                return (420 + f * 1200) if portrait else (295 + f * 550)

            def rule(f, m=m, L=L, line=line, rect=rect, at=at):
                rect(m, at(f), L, 2, line)

            def note(t, m=m, H=H, portrait=portrait, ink=ink, txt=txt):
                txt(m, H - 142, t, 32 if portrait else 36, ink, 600)

            rect(0, 0, W, H, bg)
            rect(m, 65, 38, 8, a)
            txt(m + 57, 80, "QWEN3-TTS    /    HIP GRAPH", 29, a, 700)
            txt(W - m, 80, f"0{idx}   /   08", 29, dim, 600, "end", True)
            txt(m, 190 if portrait else 164, title, 59 if portrait else 68, ink, 750)
            txt(m, 268 if portrait else 222, scope, 33 if portrait else 32, dim)
            rect(m, H - 105, L, 2, line)
            txt(
                m,
                H - 48,
                "B1  ·  官方 SDPA MATH" + ("  ·  gfx1151" if idx not in (4, 8) else ""),
                26,
                dim,
                650,
            )
            txt(W - m, H - 48, src, 24, dim, 500, "end", True)
            if idx == 1:
                txt(m, at(0.04), "80 ms 音频   /   1,920 samples", 48, ink, 700)
                txt(m, at(0.21), "Talker 先取第 1 组，Predictor 依次补齐其余 15 组", 35, dim)
                for i in range(16):
                    cols = 8 if portrait else 16
                    w = L / cols
                    y = at(0.33) + (i // cols) * 115
                    rect(m + i % cols * w, y, w - 9, 84, blue if i == 0 else a, 8)
                    txt(m + i % cols * w + w / 2 - 5, y + 55, f"{i:02}", 36, bg, 700, "middle", True)
                txt(m, at(0.64), f"{profiles_rows[0]['aten']:,} 次 ATen 调用", 54, ink, 700)
                txt(
                    m,
                    at(0.82),
                    f"其中有 {profiles_rows[0]['sdpa']} 次 SDPA   /   {profiles_rows[0]['mm']} 次 mm",
                    37,
                    dim,
                )
                note(f"Predictor 占前向 Host 时间的 {fraction:.1%}，统计 16 帧。")
            elif idx == 2:
                for j, (name, host, dev) in enumerate(
                    [
                        ("B1", "逐步调用 Predictor，再执行 Talker", "15 步自回归   →   Talker 动态 KV"),
                        ("F2", "更新固定输入，重放 Predictor 图", "图内 15 步   →   Talker 动态 KV"),
                        ("F4", "重放包含两段前向的整帧图", "静态 KV   +   设备端 4D Mask"),
                    ]
                ):
                    y = at(j * 0.35)
                    txt(m, y, name, 52, a if j == 1 else bad if j == 2 else blue, 700)
                    x = m + (145 if portrait else 210)
                    txt(x, y, "CPU    " + host, 34 if portrait else 42, ink, 600)
                    txt(x, y + (103 if portrait else 67), "GPU    " + dev, 33 if portrait else 38, dim)
                    if j < 2:
                        rule(j * 0.35 + (0.28 if portrait else 0.23))
                    width = 390 if not portrait else L - 150
                    start = W - m - width
                    yy = y + (189 if portrait else 14)
                    cell = width / 16
                    for n in range(16):
                        rect(start + n * cell, yy, cell - 5, 40, blue if n == 15 else a, 4)
                    count = 1 if j == 2 else 2 if j == 1 else 16
                    for n in range(count):
                        sx = start + n * cell * (15 if j == 1 else 1)
                        w = cell * (16 if j == 2 else 15 if j == 1 and n == 0 else 1)
                        rect(sx, yy - 22, w - 5, 9, dim, 2)
                note("捕获后复用提交序列，图内仍执行多个 Kernel。")
            elif idx == 3:
                scale = L / 185
                for i in range(0, 181, 30):
                    rect(m + i * scale, at(0.04), 2, at(0.91) - at(0.04), line)
                    txt(m + i * scale, at(0.01), str(i), 28, dim, 500, "middle", True)
                for j, backend in enumerate(("B1", "F2", "F4")):
                    y = at(0.16 + 0.3 * j)
                    t = [r for r in spans if r["backend"] == backend]
                    top = t[0]
                    label = {
                        "B1": "官方整帧前向",
                        "F2": "含 Predictor 重放的前向",
                        "F4": "原始桶，仅重放调用",
                    }[backend]
                    txt(m, y, f"{backend}    {label}", 35, ink, 650)
                    txt(W - m, y, f"{top['duration_ms']:.2f} ms", 35, a, 700, "end", True)
                    for r in t:
                        color = blue if r == top else a if r["label"] != "APU/pred_step" else bg
                        rect(
                            m + r["start_ms"] * scale,
                            y + 22,
                            r["duration_ms"] * scale,
                            48 if color != bg else 22,
                            color,
                        )
                note("F4 仅统计重放，不能与 B1 整帧换算降幅。")
            elif idx == 4:
                x1 = m + 96
                x2 = m + L * 0.535
                full = L * (0.225 if portrait else 0.27)
                txt(x1, at(0), "8060S  /  ms / 帧", 33, dim)
                txt(x2, at(0), "配对倍率   APU / XTX", 32, dim)
                for j, r in enumerate(ladder):
                    y = at(0.135 + j * 0.126)
                    txt(m, y, r["backend"], 40, ink, 700)
                    rect(x1, y - 30, full * r["apu_ms"] / 155, 31, blue if r["apu_speed"] else bad, 4)
                    txt(x1 + full + 12, y, f"{r['apu_ms']:.1f}", 32, dim, 600, "start", True)
                    if r["apu_speed"]:
                        rect(x2, y - 35, full * r["apu_speed"] / 3.2, 15, a, 3)
                    rect(x2, y - 14, full * r["xtx_speed"] / 3.2, 15, blue, 3)
                    tag = f"{r['apu_speed']:.2f}" if r["apu_speed"] else "FAIL"
                    txt(
                        W - m,
                        y,
                        f"{tag} / {r['xtx_speed']:.2f}",
                        31 if portrait else 37,
                        a if r["apu_speed"] else bad,
                        700,
                        "end",
                        True,
                    )
                note("原始桶，橙色为分叉输出，仅保留耗时，不计算无损倍率。")
            elif idx == 5:
                p = proof["B1"]
                txt(
                    m,
                    at(0.01),
                    f"{p['frames']} 帧    /    {p['pcm']['shape'][0]:,} 样本    /    24 kHz",
                    42,
                    ink,
                    700,
                )
                for j, key in enumerate(("B1", "F2")):
                    y = at(0.13 + j * 0.19)
                    txt(m, y + 36, key, 36, dim, 600)
                    mat = np.load(D / (key + ".npz"))["tokens"][:64]
                    for t, row in enumerate(mat):
                        for i, n in enumerate(row):
                            rect(
                                m + 84 + t * (L - 84) / 64,
                                y + i * (5 if portrait else 3.6),
                                (L - 84) / 64 - 1,
                                4.5 if portrait else 3.25,
                                a,
                                0,
                                0.12 + 0.88 * n / 2048,
                            )
                txt(m, at(0.51), "Token 矩阵前 64 帧   /   全量差异为 0", 34, ink)
                for key, col in (("b1", blue), ("f2", a)):
                    for i, r in enumerate(wave):
                        high = float(r[key + "_max"])
                        low = float(r[key + "_min"])
                        rect(
                            m + i * L / 512,
                            at(0.69) - high * 83,
                            L / 512,
                            (high - low) * 83,
                            col,
                            0,
                            0.6,
                        )
                rect(m, at(0.86), L, 3, a)
                txt(m, at(0.97), "波形重合   /   PCM 差值恒为 0   /   Max |Δ| = 0", 32, ink, 600)
                note("PCM SHA256   " + p["pcm"]["sha256"][:24] + "…")
            elif idx == 6:
                txt(m, at(0.02), f"{c:.1f} ms 捕获    /    每帧节省 {gain:.1f} ms", 42, ink, 650)
                txt(m, at(0.18), f"理论平衡点   {nstar:.2f} 帧", 46, a, 700)
                zero = at(0.72)
                rng = at(0.72) - at(0.3)
                rect(m, zero, L, 3, dim)
                for r in curve:
                    v = r["estimated_ms"] / (gain * 20 - c) * rng
                    x = m + L * r["frames"] / 21
                    rect(x, zero - max(0, v), L / 21 * 0.72, abs(v), a if v > 0 else bad, 3)
                    if r["frames"] % 5 == 0:
                        txt(x, at(0.91), r["frames"], 29, dim)
                txt(W - m, at(1), "横轴为帧数，柱高为累计净节省时间", 29, dim, 500, "end")
                note("假设每帧节省固定，忽略首请求中其他初始化。")
            elif idx == 7:
                x, y = long
                txt(m, at(0.01), f"{x['frames']:,} 帧    /    {x['audio_s']:.2f} s 音频", 52, ink, 700)
                for j, r in enumerate(long):
                    z = at(0.22 + j * 0.28)
                    txt(m, z, r["backend"], 42, ink, 700)
                    rect(
                        m + 108,
                        z - 40,
                        (L - 370) * r["wall_s"] / x["wall_s"],
                        48,
                        blue if j == 0 else a,
                        5,
                    )
                    txt(W - m, z, f"{r['wall_s']:.2f} s", 43, ink, 600, "end", True)
                txt(
                    m,
                    at(0.75),
                    f"{x['wall_s'] / y['wall_s']:.4f}×    /    Token 与 PCM 逐位一致",
                    42,
                    a,
                    700,
                )
                txt(m, at(0.95), f"有效 KV {x['kv']}   ·   上限 {x['cap']}   ·   单对含捕获", 34, dim)
                note("原始 F4 短句分叉。修正版限 1024，长文用 F2。")
            elif idx == 8:
                for j, r in enumerate([r for r in cross if r["scenario"] == "vd_short"]):
                    z = at(0.04 + j * 0.52)
                    txt(
                        m,
                        z,
                        r["gpu"] + ("   /   F4 修正桶" if r["gpu"] == "8060S" else "   /   F4"),
                        46,
                        ink,
                        700,
                    )
                    txt(W - m, z, f"{r['speedup']:.4f}×", 53, a, 750, "end")
                    for i, k in enumerate(("B1", "G")):
                        yy = z + (92 if portrait else 70) + i * (79 if portrait else 62)
                        txt(m, yy, "B1" if not i else r["graph"], 35, dim)
                        rect(
                            m + 95,
                            yy - 30,
                            (L - 310)
                            * r[k]
                            / max(v["B1"] for v in cross if v["scenario"] == "vd_short"),
                            32,
                            blue if not i else a,
                            4,
                        )
                        txt(W - m, yy, f"{r[k]:.3f} s", 36, ink, 600, "end", True)
                    txt(
                        m,
                        z + (280 if portrait else 201),
                        f"{r['realtime']:.3f}× 实时   /   {r['allocated_MiB']:.0f} MiB   /   {r['n']} 对一致",
                        31,
                        dim,
                    )
                note("两机软硬件与分桶不同。结果限于实测样本。")
            out.append("</svg>")
            key = f"{idx:02}-{'phone' if portrait else 'wide'}-{'light' if light else 'dark'}"
            file = F / (key + ".svg")
            file.write_text("\n".join(out), encoding="utf8", newline="\n")
            manifest.append(
                {
                    "id": idx,
                    "title": title,
                    "scope": scope,
                    "baseline": "Official B1 SDPA MATH, not default B0",
                    "platform": "gfx1151 + gfx1100" if idx in (4, 8) else "gfx1151",
                    "source": src,
                    "stem": key,
                    "width": W,
                    "height": H,
                }
            )
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=__import__("os").getenv("CHROMIUM"), args=["--disable-gpu"]
    )
    page = browser.new_page(device_scale_factor=1.5)
    for fig in manifest:
        f = F / (fig["stem"] + ".svg")
        page.set_viewport_size({"width": fig["width"], "height": fig["height"]})
        page.goto(f.as_uri())
        issues = page.evaluate("""() => {
            const a=[...document.querySelectorAll("text")].map(x=>[x.textContent,x.getBoundingClientRect()]);
            return a.filter(([t,r],i)=>r.left<0||r.right>innerWidth||a.slice(i+1).some(([s,b])=>r.left<b.right && b.left<r.right && r.top<b.bottom && b.top<r.bottom)).map(x=>x[0])
        }""")
        if issues:
            print(fig["stem"], issues)
        page.screenshot(path=str(f.with_suffix(".png")))
        fig.update(svg_sha256=sha(f), png_sha256=sha(f.with_suffix(".png")))
    browser.close()
write(U / "FIGURE_MANIFEST.json", manifest)
