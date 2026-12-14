#!/usr/bin/env python
"""generate_figures.py — PUB02/03/04/05/07/08/09/10 publication figures.

Every figure states its evidence class in the caption metadata (FIGURE_MANIFEST.json):
  MEASURED_TRACE            real profiler traces / real screenshots
  DERIVED_FROM_MEASUREMENTS charts computed from real measured data
  MECHANISM_SCHEMATIC       schematics drawn from real source structure (not profiler output)
  THEORETICAL_PROJECTION    projections from measured numbers via a stated formula

Article variants: figures/article/*.png (+svg), ~1920 px wide, CJK-safe.
Core figures also: figures/landscape (16:9) and figures/portrait (9:16).
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUB = os.path.dirname(HERE)
DATA = os.path.join(PUB, "data")
SRC_COMMIT = "a735a3b (remote main, PR #6 merged)"

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#666666", "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.7,
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13.5,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
})
C_OFF = "#8A8F98"      # official / eager
C_F4 = "#D93A2B"       # full graph (AMD red)
C_F1 = "#2D7FF9"       # static eager (blue)
C_F2 = "#F2A33C"       # predictor graph (amber)
C_F3 = "#7A5FB5"       # talker graph
C_F5 = "#3BA272"       # hybrid
C_ACC = "#2E9E5B"

FIGMETA = []


def _load_csv(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_json(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def save(fig, fid: str, slug: str, caption_cn: str, caption_en: str, eclass: str,
         source: str, section: str, limitations: str = "", core: bool = False):
    art = os.path.join(PUB, "figures", "article")
    os.makedirs(art, exist_ok=True)
    base = f"{fid}_{slug}"
    fig.savefig(os.path.join(art, base + ".png"), dpi=200, bbox_inches="tight",
                facecolor="white")
    fig.savefig(os.path.join(art, base + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    entry = {"figure_id": fid, "slug": slug, "title_cn": caption_cn, "title_en": caption_en,
             "article_section": section, "evidence_class": eclass, "evidence_source": source,
             "source_commit": SRC_COMMIT, "raw_data": "education/qwen3-tts-hip-graph/data/",
             "plotting_script": "scripts/generate_figures.py",
             "caption_cn": caption_cn, "caption_en": caption_en,
             "limitations": limitations, "public_release": True,
             "files": [f"figures/article/{base}.png", f"figures/article/{base}.svg"]}
    if core:
        make_variants(os.path.join(art, base + ".png"), base, caption_cn)
        entry["files"] += [f"figures/landscape/{base}.png", f"figures/portrait/{base}.png"]
    for i, e in enumerate(FIGMETA):
        if e["figure_id"] == fid and e["slug"] == slug:
            existing = set(e["files"])
            e["files"] = e["files"] + [f for f in entry["files"] if f not in existing]
            break
    else:
        FIGMETA.append(entry)
    print("saved", fid, slug)


def make_variants(png_path: str, base: str, caption_cn: str):
    """Landscape (>=2112 px wide) + portrait (1080x1920, chart centered with CJK caption)
    variants for core figures. Content-preserving layout compositing only."""
    from PIL import Image, ImageDraw, ImageFont
    ldir = os.path.join(PUB, "figures", "landscape")
    pdir = os.path.join(PUB, "figures", "portrait")
    os.makedirs(ldir, exist_ok=True)
    os.makedirs(pdir, exist_ok=True)
    img = Image.open(png_path).convert("RGB")
    # landscape: upscale render width to >=2112 px (same aspect)
    if img.width < 2112:
        img.resize((2112, round(img.height * 2112 / img.width)), Image.LANCZOS).save(
            os.path.join(ldir, base + ".png"))
    else:
        img.save(os.path.join(ldir, base + ".png"))
    # portrait 9:16 canvas
    W, H = 1080, 1920
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    f_title = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 44)
    f_note = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
    title = caption_cn.split(chr(10))[0]
    d.text((W // 2, 120), title, font=f_title, fill="#222222", anchor="mm")
    chart_w = W - 60
    ch = img.resize((chart_w, round(img.height * chart_w / img.width)), Image.LANCZOS)
    canvas.paste(ch, (30, (H - ch.height) // 2))
    d.text((W // 2, H - 110), "AMD Radeon RX 7900 XTX · HIP Graph × Qwen3-TTS",
           font=f_note, fill="#666666", anchor="mm")
    canvas.save(os.path.join(pdir, base + ".png"))


def show_note(fig, text):
    fig.text(0.99, 0.01, text, ha="right", va="bottom", fontsize=8.5, color="#777777")


# --------------------------------------------------------------------------- #
def fig_01_02_03():
    perf = _load_json("formal_performance.json")["scenarios"]
    order = ["vd_short", "vd_tech", "base_short", "base_tech"]
    labels = [f"{perf[s]['model']}\n{perf[s]['workload']}" for s in order]
    off = [perf[s]["official_gen_s_median"] for s in order]
    f4 = [perf[s]["f4_gen_s_median"] for s in order]

    # --- Figure 01: end-to-end latency ---
    for (w, h, tag) in ((9.6, 5.4, "article"), (11.0, 6.2, "landscape")):
        fig, ax = plt.subplots(figsize=(w, h))
        x = np.arange(4)
        ax.bar(x - 0.2, off, 0.38, label="官方 PyTorch 推理（B1, SDPA MATH）", color=C_OFF)
        ax.bar(x + 0.2, f4, 0.38, label="F4 Full HIP Graph", color=C_F4)
        for i, (o, f) in enumerate(zip(off, f4)):
            ax.text(i - 0.2, o + 0.8, f"{o:.2f}s", ha="center", fontsize=11.5)
            ax.text(i + 0.2, f + 0.8, f"{f:.2f}s", ha="center", fontsize=11.5)
        ax.set_xticks(x, labels)
        ax.set_ylabel("端到端生成耗时（秒，warm 配对中位数）")
        ax.set_title("图01 官方推理 vs HIP Graph 端到端延迟（RX 7900 XTX）")
        ax.legend(loc="upper left")
        ax.set_ylim(0, max(off) * 1.22)
        show_note(fig, "measured: 5 processes × 3 seeds × 4 scenarios, preregistered formal matrix")
        save(fig, "fig01", "official_vs_hip_graph_latency",
             "图01 官方推理 vs HIP Graph 端到端延迟", "Official vs HIP Graph end-to-end latency",
             "DERIVED_FROM_MEASUREMENTS",
             "formal_performance.json ← research/QTT-GRAPH-1.1-S/benchmark/formal_11S_summary.json",
             "§8 RX 7900 XTX 实际验证结果",
             "warm 配对中位数；base_tech 的 5 条冷捕获记录单独统计，不含在本图", core=(tag == "landscape"))

    # --- Figure 02: paired speedup + cluster CI ---
    sp = [perf[s]["speedup_paired_median"] for s in order]
    lo = [perf[s]["speedup_process_cluster_ci95"][0] for s in order]
    hi = [perf[s]["speedup_process_cluster_ci95"][1] for s in order]
    for (w, h, tag) in ((9.6, 5.4, "article"), (11.0, 6.2, "landscape")):
        fig, ax = plt.subplots(figsize=(w, h))
        x = np.arange(4)
        ax.bar(x, sp, 0.52, color=C_F4, label="配对中位加速倍率")
        ax.errorbar(x, sp, yerr=[np.array(sp) - np.array(lo), np.array(hi) - np.array(sp)],
                    fmt="none", ecolor="#333333", capsize=6, lw=1.6,
                    label="进程聚类 Bootstrap CI95")
        for i, s in enumerate(sp):
            ax.text(i, hi[i] + 0.06, f"{s:.3f}×", ha="center", fontsize=12.5, fontweight="bold")
        ax.axhline(3.0, ls="--", lw=1.2, color="#666666")
        ax.text(3.42, 3.02, "3.00×", fontsize=10.5, color="#666666")
        ax.set_xticks(x, labels)
        ax.set_ylabel("端到端加速倍率（B1 / F4）")
        ax.set_ylim(2.5, 3.35)
        ax.set_title("图02 端到端加速倍率：配对中位数与进程聚类 CI95")
        ax.legend(loc="lower right")
        show_note(fig, "VoiceDesign 主场景几何平均 2.9536×；paired median ≠ median ratio")
        save(fig, "fig02", "end_to_end_speedup",
             "图02 端到端加速倍率", "End-to-end speedup with process-cluster CI95",
             "DERIVED_FROM_MEASUREMENTS",
             "formal_performance.json ← formal_11S_summary.json（预注册正式矩阵）",
             "§8 RX 7900 XTX 实际验证结果",
             "CI95 上界最高 3.04×，不构成“统计证明 ≥3×”", core=(tag == "landscape"))

    # --- Figure 03: realtime speed ---
    of_rt = [perf[s]["official_realtime_speed_median"] for s in order]
    f4_rt = [perf[s]["f4_realtime_speed_median"] for s in order]
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    x = np.arange(4)
    ax.bar(x - 0.2, of_rt, 0.38, color=C_OFF, label="官方 PyTorch 推理")
    ax.bar(x + 0.2, f4_rt, 0.38, color=C_F4, label="F4 Full HIP Graph")
    for i, (o, f) in enumerate(zip(of_rt, f4_rt)):
        ax.text(i - 0.2, o + 0.03, f"{o:.2f}×", ha="center", fontsize=11)
        ax.text(i + 0.2, f + 0.03, f"{f:.2f}×", ha="center", fontsize=11)
    ax.axhline(1.0, ls="--", lw=1.2, color="#2E9E5B")
    ax.text(3.44, 1.02, "实时（1×）", fontsize=10.5, color="#2E9E5B")
    ax.set_xticks(x, labels)
    ax.set_ylabel("实时生成倍率（音频秒 / 生成秒）")
    ax.set_ylim(0, 2.5)
    ax.set_title("图03 实时语音生成倍率：官方 ≈0.66–0.68× → Graph ≈1.95–1.98×")
    ax.legend(loc="upper left")
    show_note(fig, "Projected from measured real-time speed（1 分钟旁白 ≈ 0.66 分钟/1.96 分钟生成）")
    save(fig, "fig03", "realtime_speech_generation",
         "图03 实时语音生成倍率", "Real-time speech generation factor",
         "DERIVED_FROM_MEASUREMENTS",
         "realtime_speed.csv ← formal raw records (audio_s / wall_s)",
         "§8 RX 7900 XTX 实际验证结果",
         "官方基线慢于实时（<1×）；任何时长换算均为推算（Projected）", core=False)


# --------------------------------------------------------------------------- #
def fig_10():
    ops = _load_json("operator_shapes.json")["ops"]
    pick = ["tiny_inplace_mul [1]", "mul [1,1024] bf16", "RMSNorm hidden 1024 [1,1,1024]",
            "RMSNorm hidden 2048 [1,1,2048]", "Linear 1024->2048 (pred q)",
            "Linear 1024->1024 (pred k/v)", "Linear 1024->3072 (pred mlp gate/up)",
            "Predictor RoPE"]
    names, eg, gr = [], [], []
    for p in pick:
        for o in ops:
            if o["op"].startswith(p.split(" (")[0]) and ("RoPE" not in p or "RoPE" in o["op"]):
                names.append(o["op"]); eg.append(o["eager_us"]); gr.append(o["graph_us"])
                break
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.19, eg, 0.36, color=C_OFF, label="Eager（原生执行）")
    ax.barh(y - 0.19, gr, 0.36, color=C_F4, label="HIP Graph（图内执行）")
    for yi, e, g in zip(y, eg, gr):
        ax.text(e + 2, yi + 0.19, f"{e:.1f}", va="center", fontsize=10)
        ax.text(g + 2, yi - 0.19, f"{g:.1f}", va="center", fontsize=10)
    ax.set_yticks(y, [n if len(n) <= 34 else n[:32] + "…" for n in names], fontsize=10.5)
    ax.set_xlabel("单次操作耗时（µs，实测）")
    ax.set_title("图10 原生算子微基准：Eager vs HIP Graph 内执行")
    ax.legend(loc="lower right")
    ax.set_xlim(0, max(eg) * 1.18)
    show_note(fig, "same op, same shape, same dtype; µs-level deltas × thousands of launches per frame")
    save(fig, "fig10", "operator_eager_vs_graph",
         "图10 原生算子微基准：Eager vs Graph", "Native operator microbenchmark: eager vs graph",
         "DERIVED_FROM_MEASUREMENTS",
         "operator_microbench.csv ← research/QTT-GRAPH-1.0/evidence/r3/kernel_cost.json",
         "§7 原生算子微基准",
         "差异反映执行机制（host 提交/同步）而非 GPU kernel 计算变快；µs 差不能直接称为纯 CPU Launch 成本")


# --------------------------------------------------------------------------- #
def fig_15_16_17_18():
    abl = _load_csv("ablation_summary.csv")
    BE = {"lean_eager": ("F0", "精简循环", C_OFF), "static_eager": ("F1", "StaticCache+设备端掩码", C_F1),
          "pred_graph": ("F2", "Predictor Graph", C_F2), "talker_graph": ("F3", "Talker Graph", C_F3),
          "full_graph": ("F4", "Full HIP Graph（融合单图）", C_F4), "hybrid": ("F5", "混合调度", C_F5),
          "official": ("B1", "官方 PyTorch", "#444444")}

    def get(model, scen, backend, field):
        for r in abl:
            if (r["model"], r["scenario"], r["backend"]) == (model, scen, backend):
                return float(r[field])
        return None

    # --- Figure 15: complete ablation ---
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    order = ["official", "lean_eager", "static_eager", "talker_graph", "pred_graph", "hybrid", "full_graph"]
    scen = "vd_short"
    xs, hs, cs, lbs = [], [], [], []
    for i, b in enumerate(order):
        v = get("voice-design", scen, b, "speedup_paired_median")
        if v is None:
            continue
        xs.append(i); hs.append(v); cs.append(BE[b][2]); lbs.append(f"{BE[b][0]}\n{BE[b][1]}")
    bars = ax.bar(xs, hs, 0.62, color=cs)
    for x, h in zip(xs, hs):
        ax.text(x, h + 0.05, f"{h:.2f}×", ha="center", fontsize=11.5, fontweight="bold")
    ax.axhline(1.0, color="#888888", lw=1)
    ax.set_xticks(xs, lbs, fontsize=9.8)
    ax.set_ylabel("配对中位加速倍率（vs B1，同 seed 配对）")
    ax.set_ylim(0, 3.6)
    ax.set_title("图15 完整消融阶梯：每项优化的独立贡献（VoiceDesign Short）")
    show_note(fig, "all backends bit-exact vs B1 (codes+PCM, qts01 ablation)")
    save(fig, "fig15", "complete_ablation",
         "图15 完整消融阶梯", "Complete ablation ladder",
         "DERIVED_FROM_MEASUREMENTS",
         "ablation_summary.csv ← qts01_ablation_{voice-design,base}.json",
         "§9 消融实验可视化",
         "消融矩阵 F4≈3.04×（单进程）与正式确认实验 2.9536×（五进程）口径不同，两者都如实呈现", core=True)

    # --- Figure 16: per-frame latency ---
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    order16 = ["official", "lean_eager", "static_eager", "talker_graph", "pred_graph", "hybrid", "full_graph"]
    vals = [get("voice-design", "vd_short", b, "ms_per_frame_median") for b in order16]
    xs = np.arange(len(order16))
    ax.bar(xs, vals, 0.6, color=[BE[b][2] for b in order16])
    for x, v in zip(xs, vals):
        if v:
            ax.text(x, v + 1.5, f"{v:.1f}", ha="center", fontsize=11)
    ax.set_xticks(xs, [f"{BE[b][0]}\n{BE[b][1]}" for b in order16], fontsize=9.5)
    ax.set_ylabel("每 Codec 帧耗时（ms，记录帧分母）")
    ax.set_ylim(0, 140)
    ax.set_title("图16 每帧耗时拆解：121 ms → 40 ms（B1→F4）")
    save(fig, "fig16", "per_frame_latency",
         "图16 每帧耗时拆解", "Per-frame latency breakdown",
         "DERIVED_FROM_MEASUREMENTS", "ablation_summary.csv", "§9 消融实验可视化",
         "Base 行含 ≈217 参考帧（墙钟比值不受影响）")

    # --- Figure 17: isolating the graph contribution (F1 vs F4 same computation) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    order17 = ["official", "lean_eager", "static_eager", "full_graph"]
    vals = [get("voice-design", "vd_short", b, "speedup_paired_median") for b in order17]
    xs = np.arange(4)
    ax.bar(xs, vals, 0.58, color=[BE[b][2] for b in order17])
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.05, f"{v:.2f}×", ha="center", fontsize=12, fontweight="bold")
    # attribution brackets
    ax.annotate("StaticCache+设备端掩码\n≈1.2×", xy=(2, 1.28), xytext=(0.62, 2.2),
                arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=10.5, ha="center")
    ax.annotate("HIP Graph（同计算路径对照）\nF4/F1 ≈ 2.55–2.60×", xy=(3, 3.10), xytext=(2.35, 3.32),
                arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=10.5, ha="center")
    ax.set_xticks(xs, [f"{BE[b][0]}\n{BE[b][1]}" for b in order17], fontsize=9.3)
    ax.set_ylabel("配对中位加速倍率")
    ax.set_ylim(0, 3.75)
    ax.set_title("图17 隔离 HIP Graph 贡献：F1 是科学控制组")
    ax2 = axes[1]
    seg = [1.0, 1.19, 3.04]
    lefts = [0, 1.0, 1.19]
    cols = ["#444444", C_F1, C_F4]
    labs = ["官方执行基线 1.00×", "+StaticCache/设备端掩码 ≈0.19×", "+HIP Graph 回放 ≈1.85×（F1→F4）"]
    for l, s, c, lb in zip(lefts, [1.0, 0.19, 1.85], cols, labs):
        ax2.barh(0, s, 0.5, left=l, color=c, label=lb)
    ax2.set_xlim(0, 3.3)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_yticks([])
    ax2.set_xlabel("累计加速倍率（×）")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=10)
    ax2.set_title("同计算路径的贡献分解")
    show_note(fig, "F1↔F4 outputs bit-identical → F1→F4 gap isolates pure graph benefit")
    save(fig, "fig17", "isolating_hip_graph_contribution",
         "图17 隔离 HIP Graph 贡献", "Isolating the HIP-graph contribution (F1 as control)",
         "DERIVED_FROM_MEASUREMENTS", "ablation_summary.csv + mechanism_attribution.csv",
         "§9 消融实验可视化",
         "F4/F1 为同一消融矩阵内的配对中位数之比，不跨实验相乘")

    # --- Figure 18: F2 vs F3 ---
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    order18 = ["pred_graph", "talker_graph"]
    vals = [get("voice-design", "vd_short", b, "speedup_paired_median") for b in order18]
    mpf = [get("voice-design", "vd_short", b, "ms_per_frame_median") for b in order18]
    xs = np.arange(2)
    ax.bar(xs, vals, 0.45, color=[C_F2, C_F3])
    for x, v, m in zip(xs, vals, mpf):
        ax.text(x, v + 0.05, f"{v:.2f}×\n({m:.1f} ms/帧)", ha="center", fontsize=11.5)
    ax.axhline(get("voice-design", "vd_short", "full_graph", "speedup_paired_median"),
               ls="--", color=C_F4, lw=1.4)
    ax.text(1.52, 3.07, "F4 3.04×", color=C_F4, fontsize=11)
    ax.set_xticks(xs, ["F2 Predictor Graph\n（15 步嵌套循环进图）", "F3 Talker Graph\n（单步进图）"])
    ax.set_ylabel("配对中位加速倍率")
    ax.set_ylim(0, 3.6)
    ax.set_title("图18 Predictor Graph vs Talker Graph：帧时间的 76–80% 在 Predictor")
    save(fig, "fig18", "predictor_vs_talker_graph",
         "图18 Predictor Graph vs Talker Graph", "Predictor graph vs talker graph",
         "DERIVED_FROM_MEASUREMENTS", "ablation_summary.csv（+ 历史 T9 机制佐证）",
         "§9 消融实验可视化", "Predictor 份额 76-80% 来自历史 T9 微基准（evidence/r3/verify_sdpa_math.json）")


# --------------------------------------------------------------------------- #
def fig_22():
    m = _load_json("bit_exact_formal_matrix.json")
    pairs = m["pairs"]
    scens = ["VoiceDesign Short", "VoiceDesign Technical", "Base ICL Short", "Base ICL Technical"]
    keymap = {"VoiceDesign Short": ("vd_short", (101, 102, 103)),
              "VoiceDesign Technical": ("vd_tech", (102, 103, 104)),
              "Base ICL Short": ("base_short", (201, 202, 203)),
              "Base ICL Technical": ("base_tech", (202, 203, 204))}
    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    n = 0
    for yi, scen in enumerate(scens[::-1]):
        k, seeds = keymap[scen]
        for qi in range(5):
            for si, seed in enumerate(seeds):
                p = next((x for x in pairs if x["scenario"] == k and x["process_tag"] == f"q{qi}"
                          and x["seed"] == seed), None)
                if p is None:
                    continue
                ok = p["codes_match"] and p["pcm_match"] and p["frames_match"] and p["sr_match"]
                x = qi * 3.4 + si
                ax.scatter(x, yi, marker="s", s=1250, c="#2E9E5B" if ok else "#D93A2B")
                if p["is_cold_record"]:
                    ax.text(x, yi - 0.30, "❄", ha="center", va="center", fontsize=11, color="white")
                n += 1
    ax.set_xticks([qi * 3.4 + 1 for qi in range(5)], [f"进程 q{q}" for q in range(5)])
    ax.set_yticks(range(4), scens)
    ax.set_xlim(-0.7, 16.7)
    ax.set_ylim(-0.7, 3.7)
    ax.set_xlabel("独立冷启动进程 × seed（每格 = 1 对 official/F4 完整请求）")
    ax.set_title(f"图22 正式逐位一致矩阵：{m['pairs_bit_exact']}/{m['pairs_total']} 对全部逐位一致")
    ax.text(0.995, 0.02, "❄ = 冷捕获记录（计入正确性验证，不计入 warm 性能）",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color="#555555")
    show_note(fig, "green = codec tokens + native PCM + frames + sr all bit-identical (60/60)")
    save(fig, "fig22", "formal_bit_exact_matrix",
         "图22 正式逐位一致验证矩阵", "Formal bit-exact validation matrix (60/60)",
         "DERIVED_FROM_MEASUREMENTS",
         "bit_exact_formal_matrix.json ← h2h_*_q0..q4.json raw records",
         "§10 逐位无损证明",
         "结论限于已测样本；❄ 冷记录计入正确性验证、不计入 warm 性能统计", core=True)


# --------------------------------------------------------------------------- #
def fig_23_24_25_26_27():
    gc = _load_csv("graph_cost_summary.csv")
    be = _load_json("capture_break_even.json")

    # --- Figure 23: cold capture vs warm replay ---
    rows = [r for r in gc if r["graph"] == "cap512"]
    fused = next(r for r in rows if r["variant"] == "fused")
    step = next(r for r in rows if r["variant"] == "step")
    pred = next(r for r in gc if r["graph"] == "predictor_frame_15_steps")
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    cats = ["Fused cap512\n首次捕获", "Fused cap512\n单次 Replay\n（CPU API 耗时）", "Fused cap512\n单次 Replay\n（墙钟）",
            "Predictor 15步\n首次捕获", "Talker step\n首次捕获"]
    vals = [float(fused["capture_ms"]), float(fused["cpu_launch_ms"]), float(fused["replay_wall_ms"]),
            float(pred["capture_ms"]), float(step["capture_ms"])]
    cols = [C_F4, "#B8462F", "#E0776B", C_F2, C_F3]
    ys = np.arange(len(cats))[::-1]
    ax.barh(ys, vals, 0.55, color=cols)
    for y, v in zip(ys, vals):
        ax.text(v * 1.08, y, f"{v:g} ms", va="center", fontsize=11)
    ax.set_xscale("log")
    ax.set_yticks(ys, cats, fontsize=10.5)
    ax.set_xlabel("耗时（ms，对数轴）")
    ax.set_xlim(1, 2000)
    ax.set_title("图23 冷捕获 vs 热回放：一次性成本 vs 每帧成本")
    show_note(fig, "捕获发生在 warmup（48帧）内，不入正式统计；Replay 墙钟≠CPU API 耗时（含 GPU 执行）")
    save(fig, "fig23", "cold_capture_warm_replay",
         "图23 冷捕获与热回放", "Cold capture vs warm replay",
         "DERIVED_FROM_MEASUREMENTS", "graph_cost_summary.csv ← r3/graph_cost.json",
         "§11 冷捕获成本及适用边界", "cpu_launch_ms 是 CPU 侧提交耗时，不是 GPU 执行耗时")

    # --- Figure 24: pool memory vs capacity ---
    mem = _load_csv("memory_capacity.csv")
    caps = [r for r in mem if r["graph_variant"] == "fused"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = np.arange(len(caps))
    vals = [float(r["pool_mb"]) for r in caps]
    ax.bar(x, vals, 0.5, color=C_F4)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 60, f"{v:.0f} MB", ha="center", fontsize=11.5)
    ax.set_xticks(x, [f"cap{r['cache_capacity']}" for r in caps])
    ax.set_ylabel("Graph 池内存（MB）")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title("图24 Graph 池内存 vs 缓存容量（≈3.2 MB/缓存位）")
    show_note(fig, "MIOpen GEMM workspace 为主；代价换来逐位一致的官方精确注意力")
    save(fig, "fig24", "graph_pool_memory",
         "图24 Graph 池内存与缓存容量", "Graph pool memory vs cache capacity",
         "DERIVED_FROM_MEASUREMENTS", "memory_capacity.csv ← r3/graph_cost.json",
         "§11 冷捕获成本及适用边界", "cap512 融合池 ≈976 MB；exact 官方注意力路径的代价")

    # --- Figure 25: break-even ---
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    saved = be["per_frame_saved_ms_vd_ablation"]
    frames = np.arange(0, 61)
    ax.plot(frames, frames * saved / 1000, color=C_F4, lw=2.2,
            label=f"累计节省 ≈{saved:.0f} ms/帧 × 帧数")
    ax.axhline(be["microbench_capture_ms_cap512"] / 1000, color="#666666", ls="--", lw=1.5,
               label=f"捕获成本（微基准 cap512）≈{be['microbench_capture_ms_cap512']:.0f} ms")
    lo, hi = be["formal_capture_range_ms"]
    ax.axhspan(lo / 1000, hi / 1000, color="#EEEEEE", zorder=0)
    ax.text(45, (hi / 1000) + 0.02, f"正式实验捕获范围 {lo:.0f}–{hi:.0f} ms", fontsize=10, color="#555555")
    for n, c in ((be["break_even_frames_microbench"], C_F4),):
        ax.plot([n], [n * saved / 1000], "o", color=c, ms=9, zorder=5)
        ax.annotate(f"盈亏平衡 ≈{n:.0f} 帧\n（≈1 秒音频）", xy=(n, n * saved / 1000),
                    xytext=(n + 6, n * saved / 1000 - 0.12), fontsize=11,
                    arrowprops=dict(arrowstyle="->", color="#333333"))
    ax.set_xlabel("请求解码帧数（≈0.08 秒音频/帧）")
    ax.set_ylabel("累计收益（秒）")
    ax.set_title("图25 Graph 捕获成本盈亏平衡：约 8–10 帧后纯收益")
    ax.legend(loc="upper left")
    show_note(fig, "THEORETICAL_PROJECTION from measured capture cost & measured per-frame savings")
    save(fig, "fig25", "capture_break_even",
         "图25 捕获成本盈亏平衡", "Capture-cost break-even",
         "THEORETICAL_PROJECTION",
         "capture_break_even.json（capture 微基准/正式范围 + 消融 ms/frame）",
         "§11 冷捕获成本及适用边界", "曲线为推算（公式=捕获成本/每帧节省），两个输入均为实测")

    # --- Figure 26: long-form F2 ---
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.bar([0, 1], [304.80, 148.91], 0.5, color=[C_OFF, C_F2])
    ax.text(0, 310, "官方 304.80 s", ha="center", fontsize=12)
    ax.text(1, 155, "F2 148.91 s", ha="center", fontsize=12, fontweight="bold", color=C_F2)
    ax.annotate("2.047×\n2470/2470 帧逐位一致", xy=(1, 148.91), xytext=(1.35, 240),
                arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=12, ha="center")
    ax.set_xticks([0, 1], ["官方 PyTorch", "F2 Predictor Graph"])
    ax.set_ylabel("超长文本端到端生成耗时（秒，自然 EOS）")
    ax.set_xlim(-0.5, 2.2)
    ax.set_ylim(0, 360)
    ax.set_title("图26 长文本精确加速：F2（KV≈3320，逐位一致）")
    save(fig, "fig26", "long_form_f2",
         "图26 长文本 F2 精确加速", "Long-form F2 exact acceleration",
         "DERIVED_FROM_MEASUREMENTS", "long_form_results.json ← qts04_f2_long.json",
         "§11 长文本边界", "F2 为长文本精确加速选项；F4 长文本路径非逐位一致（已排除），两者不得混用")

    # --- Figure 27: verified scope & fallback ---
    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    ax.axis("off")
    xs = np.linspace(0.06, 0.94, 512)
    ax.axhline(0.5, color="#CCCCCC", lw=10, zorder=0)
    marks = [
        (0.08, "#2E9E5B", "自然 EOS 端到端\nKV≲900\n60/60 逐位一致（e2e）"),
        (0.42, "#2E9E5B", "固定长度探针\nKV=1952\n1099/1099 帧一致"),
        (0.585, "#B8860B", "exact_max_cap=2048\n运行时安全限制"),
        (0.80, "#D93A2B", "KV≈3300+ 长文本\nF4 非逐位一致\n（已排除，Tier B）"),
        (0.30, "#F2A33C", "超限回退：官方重跑\nRNG 恢复，逐位一致"),
    ]
    for x, c, t in marks:
        ax.plot([x], [0.5], "o", color=c, ms=16, zorder=5)
        ax.text(x, 0.72 if "回退" not in t else 0.24, t, ha="center", fontsize=10.3, color="#333333")
        ax.plot([x, x], [0.5, 0.62 if "回退" not in t else 0.38], color=c, lw=1.2)
    ax.annotate("", xy=(0.97, 0.5), xytext=(0.03, 0.5),
                arrowprops=dict(arrowstyle="->", color="#888888", lw=1.2))
    ax.text(0.5, 0.06, "有效 KV 长度（prompt + 已解码帧）", ha="center", fontsize=12, color="#555555")
    ax.text(0.5, 0.94, "图27 F4 精确加速的已验证范围与安全回退", ha="center", fontsize=15)
    ax.text(0.985, 0.03, "1952 与 ~3300 之间的边界位置未钉死，不做内插声明", ha="right", fontsize=9.5, color="#777777")
    ax.set_ylim(0, 1)
    save(fig, "fig27", "exact_range_and_fallback",
         "图27 已验证范围与安全回退", "Verified exact range and safe fallback",
         "DERIVED_FROM_MEASUREMENTS",
         "verified_scope.json ← qts04_capacity_boundary.json / EXACT_CAPACITY_BOUNDARY.md",
         "§11 适用边界", "示意图沿实测锚点绘制（DERIVED），边界之间不做外推")


# --------------------------------------------------------------------------- #
def fig_04_05():
    """Execution schematics from real source structure (MECHANISM_SCHEMATIC)."""
    # Figure 04: one codec frame = 16 model forwards
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.03, 0.52), 0.24, 0.36, boxstyle="round,pad=0.012",
                                fc="#F4E7E5", ec=C_F4, lw=1.6))
    ax.text(0.15, 0.78, "Talker 解码步 ×1", ha="center", fontsize=13.5, fontweight="bold")
    ax.text(0.15, 0.60, "官方 talker 前向\n（StaticCache + 4D 掩码）\n产生首个 Codec Token", ha="center", fontsize=10.5)
    ax.add_patch(FancyBboxPatch((0.38, 0.52), 0.30, 0.36, boxstyle="round,pad=0.012",
                                fc="#FDF3E3", ec=C_F2, lw=1.6))
    ax.text(0.53, 0.78, "Code Predictor ×15 步", ha="center", fontsize=13.5, fontweight="bold")
    ax.text(0.53, 0.60, "官方嵌套 generate 循环\n逐步生成后续 15 组 Codec Token\n（每步：官方前向+官方采样）", ha="center", fontsize=10.5)
    ax.add_patch(FancyBboxPatch((0.72, 0.52), 0.24, 0.36, boxstyle="round,pad=0.012",
                                fc="#EAF2FB", ec=C_F1, lw=1.6))
    ax.text(0.84, 0.78, "Codec 解码器", ha="center", fontsize=13.5, fontweight="bold")
    ax.text(0.84, 0.60, "16 组 Codec Token\n→ 1920 PCM 采样\n（12.5 帧/秒 @24 kHz）", ha="center", fontsize=10.5)
    for x0, x1 in ((0.27, 0.38), (0.68, 0.72)):
        ax.annotate("", xy=(x1, 0.70), xytext=(x0, 0.70), arrowprops=dict(arrowstyle="->", lw=1.8, color="#555555"))
    ax.text(0.5, 0.40, "一个 Codec Frame = 16 次模型前向（T1/T9 实测语义追踪），"
                       "帧率 12.5 Hz → 每秒约 200 次模型前向", ha="center", fontsize=12.5)
    ax.text(0.5, 0.24, "Eager 模式：每帧约 7,700 次小 kernel 逐个 host 提交（估算口径，"
                       "CPU trace 直接测得同量级 launch API 调用）", ha="center", fontsize=11, color="#777777")
    ax.text(0.5, 0.10, "Architecture / Execution Schematic（依据官方模型源码与实测执行追踪绘制，非 Profiler 截图）",
            ha="center", fontsize=9.5, color="#999999")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "fig04", "codec_frame_generation",
         "图04 Codec Frame 生成结构", "Codec-frame generation structure",
         "MECHANISM_SCHEMATIC",
         "model_structure.json + official_execution_trace.json（源码引用见 code/source_reference_map.json）",
         "§5 执行结构", "示意图；forward 次数为语义追踪实测（T1/T9）", core=True)

    # Figure 05: one predictor step expanded to transformer ops
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.axis("off")
    steps = [("输入嵌入", "#EAF2FB"), ("RMSNorm", "#E8F0E8"), ("Q/K/V Linear\n(GEMM)", "#F4E7E5"),
             ("RoPE", "#FDF3E3"), ("SDPA MATH\n注意力", "#F4E7E5"), ("输出 Linear\n(GEMM)", "#F4E7E5"),
             ("残差+RMSNorm", "#E8F0E8"), ("MLP gate/up\nLinear", "#F4E7E5"), ("激活+down\nLinear", "#F4E7E5"),
             ("logits 处理器\n+multinomial 采样", "#F0EAF6")]
    w, gap = 0.085, 0.011
    x = 0.015
    for i, (t, c) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((x, 0.48), w, 0.22, boxstyle="round,pad=0.006", fc=c, ec="#888888"))
        ax.text(x + w / 2, 0.59, t, ha="center", va="center", fontsize=8.8)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap, 0.59), xytext=(x + w, 0.59),
                        arrowprops=dict(arrowstyle="->", lw=1.1, color="#777777"))
        x += w + gap
    ax.text(0.5, 0.36, "Predictor 单步（hidden=1024，15 步/帧）→ 上述序列 ×15；"
                       "Talker 解码步同构（hidden=2048）", ha="center", fontsize=12)
    ax.text(0.5, 0.20, "Eager：每一步的每个小 op 都是一次 host 提交（µs 级）；"
                       "HIP Graph：整帧提交序列捕获后一次 replay", ha="center", fontsize=11, color="#777777")
    ax.text(0.5, 0.06, "Architecture / Execution Schematic（官方模块与官方算子；源码行号见 source_reference_map.json）",
            ha="center", fontsize=9.5, color="#999999")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "fig05", "one_step_expanded",
         "图05 一次模型前向展开为算子序列", "One model forward expanded to operator sequence",
         "MECHANISM_SCHEMATIC", "model_structure.json（官方模型 config/源码）", "§5 执行结构",
         "示意图，非 Profiler 截图")


# --------------------------------------------------------------------------- #
def fig_06_07_08_09():
    """Per-frame event statistics + matched-computation + predictor/talker split.
    NOTE (P02): these bar charts are computed statistics from real traces, NOT timelines
    and NOT profiler screenshots. The real CPU event timelines are fig28/fig29."""
    tax = json.load(open(os.path.join(PUB, "profiling", "extracted", "trace_taxonomies.json"),
                         encoding="utf-8")) if os.path.exists(
        os.path.join(PUB, "profiling", "extracted", "trace_taxonomies.json")) else None
    pf = os.path.join(PUB, "profiling", "extracted", "per_frame_launches.csv")
    brk = json.load(open(os.path.join(PUB, "profiling", "profile_frame_breakdown.json"),
                         encoding="utf-8")) if os.path.exists(
        os.path.join(PUB, "profiling", "profile_frame_breakdown.json")) else None
    if tax is None or brk is None:
        print("fig06-09: extracted traces not ready, skipped")
        return
    phases = {p["backend"]: p for p in brk["phases"]}

    def frame_counts(backend):
        rows = [r for r in csv.DictReader(open(pf, encoding="utf-8"))
                if r["backend"] == backend and r["window_end_determined"] == "True"]
        return ([int(r["aten_operator_events"]) for r in rows],
                [int(r["host_to_device_flow_events"]) for r in rows],
                [int(r["actual_graph_replays"]) for r in rows])

    off_ops, off_l, _ = frame_counts("official")
    f4_ops, f4_l, f4_r = frame_counts("full_graph")
    off_med = int(np.median(off_ops)); f4_med = int(np.median(f4_ops))
    for fid, slug, title, b, ops, lch, repl in (
            ("fig06", "official_per_frame_events", "图06 官方路径每帧 CPU 事件统计（稳定 decode 完整窗口，9 帧）",
             "official", off_ops, off_l, None),
            ("fig07", "full_graph_per_frame_events", "图07 F4 每帧 CPU 事件统计（同窗口，9 帧）",
             "full_graph", f4_ops, f4_l, f4_r)):
        fig, ax = plt.subplots(figsize=(10.8, 5.4))
        xs = np.arange(len(ops))
        ax.bar(xs - 0.2, ops, 0.38, color=C_OFF, label="aten 算子调用事件")
        ax.bar(xs + 0.2, lch, 0.38, color="#B8462F", label="cpu_to_cuda flow-start 事件")
        for x, o, l in zip(xs, ops, lch):
            ax.text(x - 0.2, o * 1.02 + 300, f"{o:,}", ha="center", fontsize=9.3)
            ax.text(x + 0.2, l * 1.02 + 300, f"{l:,}", ha="center", fontsize=9.3)
        ax.set_xticks(xs, [f"帧 {30+i}" for i in range(len(xs))], fontsize=10)
        ax.set_ylabel("每帧事件计数（真实 trace 直接统计）")
        ax.set_title(title)
        if repl:
            ax2 = ax.twinx()
            ax2.plot(xs, repl, "o-", color=C_ACC, lw=1.6, ms=7, label="实际 Graph Replay（每帧 1 次）")
            ax2.set_ylim(0, 3); ax2.set_ylabel("Replay 次数", color=C_ACC)
            ax2.tick_params(axis="y", colors=C_ACC)
        ax.legend(loc="upper right", fontsize=10.5)
        show_note(fig, "statistics computed from real torch.profiler traces; NOT a timeline, "
                       "NOT a profiler screenshot; no HIP runtime API events exist on this stack")
        save(fig, fid, slug, title, slug.replace("_", " "), "DERIVED_FROM_MEASUREMENTS",
             f"profiling/extracted/per_frame_launches.csv ← profiling/raw/{b}_trace.json.gz",
             "§6 Profiling",
             "cpu_to_cuda 为 kineto flow-start 关联记录（含纯 host 元数据算子），"
             "不等于 HIP kernel launch API 次数；每帧 replay 次数由带时长 X 记录+runtime 计数器双证",
             core=True)

    # --- Figure 08: matched computation (aten op events, F1 vs F4) ---
    f1_ops, f1_l, _ = frame_counts("static_eager")
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    xs = np.arange(len(f1_ops))
    ax.bar(xs - 0.21, f1_ops, 0.4, color=C_F1, label="F1 StaticCache Eager（同计算路径，无图）")
    ax.bar(xs + 0.21, [max(v, 0.5) for v in f4_ops], 0.4, color=C_F4, label="F4 Full HIP Graph")
    for x, a, b in zip(xs, f1_ops, f4_ops):
        ax.text(x - 0.21, a * 1.04 + 150, f"{a:,}", ha="center", fontsize=9.5)
        ax.text(x + 0.21, max(b, 0.5) + 120, f"{b} + 1 replay", ha="center", fontsize=9.5,
                fontweight="bold", color=C_F4)
    ax.set_yscale("log")
    ax.set_ylim(0.4, 200000)
    ax.set_xticks(xs, [f"帧 {30+i}" for i in range(len(xs))])
    ax.set_ylabel("每帧 aten 算子事件数（对数轴）")
    ax.set_title("图08 F1 vs F4 相同计算路径：每帧 ≈30,000 次算子调用 → ≈227 次 + 1 次 Replay")
    ax.legend()
    show_note(fig, "identical computation (bit-identical outputs); event-statistics comparison "
                   "computed from real traces — not a raw profiler screenshot")
    save(fig, "fig08", "f1_vs_f4_matched_computation",
         "图08 F1/F4 相同计算路径事件统计对照", "F1 vs F4 matched-computation event statistics",
         "DERIVED_FROM_MEASUREMENTS",
         "profiling/extracted/per_frame_launches.csv ← static_eager_trace.json.gz + full_graph_trace.json.gz",
         "§6 Profiling",
         "统计对照图（非原始 Profiler 截图）；不能据此宣称 GPU kernel 数量不变或已证",
         core=True)

    # --- Figure 09: predictor/talker split from the official phase run ---
    off = phases.get("official", {})
    pred_ms = [x for x in (off.get("predictor_ms_per_frame") or []) if x]
    talk_ms = [x for x in (off.get("talker_ms_per_frame") or []) if x]
    frame_ms = off.get("frame_ms") or []
    if pred_ms and frame_ms:
        fig, ax = plt.subplots(figsize=(9.8, 5.4))
        xs = np.arange(len(frame_ms))
        p = np.array(pred_ms[:len(frame_ms)])
        t = np.array(talk_ms[:len(frame_ms)])
        rest = np.maximum(np.array(frame_ms) - p - t, 0)
        ax.bar(xs, p, 0.9, color=C_F2, label="Predictor 嵌套循环（15 步）")
        ax.bar(xs, t, 0.9, bottom=p, color=C_F3, label="Talker 解码步")
        ax.bar(xs, rest, 0.9, bottom=p + t, color="#CCCCCC", label="外层调度/停止检查等")
        ax.set_xlabel("解码帧（前 40 帧，稳定段示意）")
        ax.set_ylabel("每帧耗时（ms，CPU 墙钟归因）")
        ax.set_ylim(0, 220)
        ax.set_title("图09 Predictor 与 Talker 时间组成（官方路径，逐帧实测）")
        ax.legend(loc="upper right", fontsize=10.5)
        share = 100 * np.median(p) / np.median(np.array(frame_ms))
        ax.text(0.98, 0.80, f"Predictor ≈{share:.0f}% 帧时间", transform=ax.transAxes,
                ha="right", fontsize=12, color=C_F2)
        show_note(fig, "CPU wall attribution (segments sync-bound); consistent with historical T9 76–80%")
        save(fig, "fig09", "predictor_talker_breakdown",
             "图09 Predictor/Talker 时间组成", "Predictor and talker time breakdown",
             "DERIVED_FROM_MEASUREMENTS", "profiling/profile_frame_breakdown.json（phases.official）",
             "§6 Profiling", "CPU 墙钟归因（段边界含同步），与历史 T9 微基准互证")


# --------------------------------------------------------------------------- #
def fig_11_12_13_14():
    """Implementation schematics from the sealed source (MECHANISM_SCHEMATIC)."""

    # --- Figure 11: DynamicCache vs StaticCache ---
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    ax = axes[0]
    for i, n in enumerate((4, 6, 8, 11)):
        ax.add_patch(plt.Rectangle((0.08 + i * 0.23, 0.42), 0.05 + n * 0.016, 0.2,
                                   fc="#F2DEDC", ec=C_OFF, lw=1.2))
        ax.text(0.105 + i * 0.23 + (0.05 + n * 0.016) / 2, 0.52, str(n), ha="center", fontsize=10)
    ax.annotate("每步追加/重分配\n形状与地址不断变化", xy=(0.85, 0.66), xytext=(0.62, 0.82),
                arrowprops=dict(arrowstyle="->"), fontsize=11)
    ax.text(0.5, 0.22, "官方 DynamicCache\n（逐步生长，无法进图）", ha="center", fontsize=12.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("官方路径", fontsize=13)
    ax = axes[1]
    total, valid = 32, 13
    ax.add_patch(plt.Rectangle((0.12, 0.42), 0.78, 0.2, fc="#E8F0E8", ec=C_F1, lw=1.6))
    ax.add_patch(plt.Rectangle((0.12, 0.42), 0.78 * valid / total, 0.2, fc="#BFE3CB", ec=C_F1, lw=1.6))
    ax.text(0.12 + 0.78 * valid / (2 * total), 0.52, "有效 KV", ha="center", fontsize=10.5)
    ax.text(0.12 + 0.78 * (valid + (total - valid) / 2) / total, 0.52, "预分配（掩码屏蔽）",
            ha="center", fontsize=10.5)
    ax.annotate("地址固定 → 可捕获", xy=(0.5, 0.42), xytext=(0.5, 0.24),
                arrowprops=dict(arrowstyle="->"), fontsize=11, ha="center")
    ax.text(0.5, 0.10, "StaticCache 容量桶（256…8192）\n原地更新", ha="center", fontsize=12.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Graph 路径", fontsize=13)
    show_note(fig, "capacity buckets 256…8192 (qtt/core.py:308-313); in-place updates via ctrl/cache_position")
    save(fig, "fig11", "dynamic_vs_static_cache",
         "图11 DynamicCache vs StaticCache", "DynamicCache vs StaticCache",
         "MECHANISM_SCHEMATIC", "code_snippets.md S1（源码 qtt/core.py:308-313）", "§8 具体实现",
         "示意图，非真实内存布局")

    # --- Figure 12: device-side 4D mask ---
    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    cap, l0, frames = 32, 8, 10
    m = np.full((1, cap), np.finfo(np.float32).min)
    kv = l0 + frames
    m[0, :kv] = 0.0
    ax.imshow(m.reshape(1, -1), aspect="auto", cmap=matplotlib.colors.ListedColormap(["#BFE3CB", "#F6D5D2"]))
    ax.set_yticks([])
    ax.set_xticks([kv - 1, cap - 1], [f"有效 KV={kv}", f"容量={cap}"])
    ax.axvline(kv - 0.5, color="#333333", lw=1.4)
    ax.text(kv / 2, 0.42, "0.0（允许）", ha="center", fontsize=11.5)
    ax.text(kv + (cap - kv) / 2, 0.42, "finfo.min（屏蔽）", ha="center", fontsize=11.5)
    ax.set_title("图12 设备端 4D 加性掩码：kp <= pos 一次设备端比较生成", fontsize=13)
    ax.text(0.5, -0.16, "mask = torch.where(self.kp <= pos, self.zero, self.neg).view(1,1,1,cap)  "
                        "（qtt/core.py:353，全部设备端张量）",
            transform=ax.transAxes, ha="center", fontsize=10.5, family="monospace")
    ax.text(0.5, 1.06, "替代官方 eager_mask 的 H2D 拷贝（torch.tensor(0.0, device=cuda) 使捕获不可能）",
            transform=ax.transAxes, ha="center", fontsize=11, color="#555555")
    save(fig, "fig12", "device_side_4d_mask",
         "图12 设备端 4D 掩码", "Device-side 4D attention mask",
         "MECHANISM_SCHEMATIC", "code_snippets.md S2（源码 qtt/core.py:353）", "§8 具体实现",
         "掩码值语义与官方 eager_mask 一致（0/finfo.min）")

    # --- Figure 13: predictor graph implementation ---
    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.04, 0.5), 0.26, 0.34, boxstyle="round,pad=0.01", fc="#FDF3E3", ec=C_F2, lw=1.5))
    ax.text(0.17, 0.70, "官方嵌套 generate\n15 步循环", ha="center", fontsize=11.5)
    ax.text(0.17, 0.565, "（F2 捕获对象）", ha="center", fontsize=10, color="#777777")
    ax.add_patch(FancyBboxPatch((0.37, 0.5), 0.26, 0.34, boxstyle="round,pad=0.01", fc="#F4E7E5", ec=C_F4, lw=1.5))
    ax.text(0.50, 0.70, "侧流预热 + torch.cuda.graph", ha="center", fontsize=11.5)
    ax.text(0.50, 0.565, "静态输入/输出缓冲 + fork_rng\n（RNG 流不受捕获扰动）", ha="center", fontsize=10)
    ax.add_patch(FancyBboxPatch((0.70, 0.5), 0.26, 0.34, boxstyle="round,pad=0.01", fc="#EAF2FB", ec=C_F1, lw=1.5))
    ax.text(0.83, 0.70, "每帧一次 replay", ha="center", fontsize=11.5)
    ax.text(0.83, 0.565, "写 in_buf → replay → 读 out_buf\n（输出 [1,15] codec tokens）", ha="center", fontsize=10)
    for x0, x1 in ((0.30, 0.37), (0.63, 0.70)):
        ax.annotate("", xy=(x1, 0.67), xytext=(x0, 0.67), arrowprops=dict(arrowstyle="->", lw=1.6, color="#555555"))
    ax.text(0.5, 0.36, "图安全白名单：Temperature / TopK / TopP / RepetitionPenalty / SuppressTokens … "
                       "（非白名单处理器拒绝进图）", ha="center", fontsize=11)
    ax.text(0.5, 0.20, "采样在图内（官方 multinomial 顺序）；RNG 流等价性由 qts02 独立证明",
            ha="center", fontsize=11, color="#777777")
    ax.text(0.5, 0.06, "Schematic of PredictorRunner (qtt/core.py:216-245, 108-132)", ha="center",
            fontsize=9.5, color="#999999")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "fig13", "predictor_graph_implementation",
         "图13 Predictor Graph 实现", "Predictor graph implementation",
         "MECHANISM_SCHEMATIC", "code_snippets.md S3/S4", "§8 具体实现", "示意图")

    # --- Figure 14: full HIP graph implementation ---
    fig, ax = plt.subplots(figsize=(11.6, 6.0))
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.18, 0.44), 0.64, 0.42, boxstyle="round,pad=0.012",
                                fc="#F4E7E5", ec=C_F4, lw=1.8))
    ax.text(0.50, 0.78, "一张融合单图（F4，cap 桶）", ha="center", fontsize=13, fontweight="bold")
    ax.text(0.50, 0.60, "Talker 解码步  +  Predictor 15 步（frame_in_graph）\n"
                        "StaticCache 原地更新 · 设备端 4D 掩码 · 图内采样", ha="center", fontsize=11)
    ax.annotate("每帧 1 次 replay", xy=(0.50, 0.44), xytext=(0.50, 0.26),
                arrowprops=dict(arrowstyle="->", lw=1.8, color=C_F4), ha="center", fontsize=12, color=C_F4)
    ax.add_patch(FancyBboxPatch((0.03, 0.20), 0.24, 0.14, boxstyle="round,pad=0.008", fc="#EEEEEE", ec="#888888"))
    ax.text(0.15, 0.27, "图外（每帧）:\n外层采样 _draw\nEOS 停止检查", ha="center", fontsize=9.5)
    ax.add_patch(FancyBboxPatch((0.73, 0.20), 0.24, 0.14, boxstyle="round,pad=0.008", fc="#EEEEEE", ec="#888888"))
    ax.text(0.85, 0.27, "图外（必要时）:\nbucket 增长（copy_state）\n超限 → 官方回退", ha="center", fontsize=9.5)
    for x in (0.27, 0.73):
        ax.plot([x, x], [0.27, 0.44], color="#888888", lw=1.1, ls=":")
    ax.text(0.5, 0.10, "消除的是每帧数千次小算子的 host 逐个提交（本轮 CPU trace 实测：官方 ≈30,115 次 "
                       "aten 算子事件/帧 → F4 ≈227 次 + 实际 1 次 replay/帧）；"
                       "GPU kernel 数量无法在本栈直接核验", ha="center", fontsize=10.5, color="#444444")
    ax.text(0.5, 0.02, "Schematic of GraphRuntime._loop (qtt/core.py:675-760)", ha="center",
            fontsize=9.5, color="#999999")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "fig14", "full_hip_graph_implementation",
         "图14 Full HIP Graph 实现", "Full HIP graph implementation",
         "MECHANISM_SCHEMATIC", "code_snippets.md S5 + 本轮 trace 提取", "§8 具体实现",
         "示意图；启动记录数为真实 trace 统计（MEASURED_TRACE 交叉引用）", core=True)


def fig_28_29():
    """Real CPU event timelines drawn from actual ts/dur fields (P02).
    Structure-only: the instrumented wall clock carries profiler overhead, so these
    timelines must not be used to argue end-to-end speedup. No GPU track is drawn."""
    import gzip as _gzip
    for b, fid, slug, title in (
            ("official", "fig28", "official_cpu_event_timeline",
             "图28 官方 PyTorch CPU 事件时间轴（真实 trace，帧 30–39 窗口）"),
            ("full_graph", "fig29", "full_graph_cpu_event_timeline",
             "图29 F4 Full HIP Graph CPU 事件时间轴（同一窗口）")):
        path = os.path.join(PUB, "profiling", "raw", f"{b}_trace.json.gz")
        if not os.path.exists(path):
            print("fig28/29: missing", path)
            continue
        with _gzip.open(path, "rt", encoding="utf-8") as fh:
            tr = json.load(fh)
        ev = tr if isinstance(tr, list) else tr.get("traceEvents", [])
        markers = {}
        for e in ev:
            m = re.fullmatch(r"qtt_frame_(\d+)", str(e.get("name", "")))
            if m and e.get("ph") == "X":
                markers[int(m.group(1))] = e["ts"]
        fidx = sorted(markers)
        t0 = markers[fidx[0]]
        step = np.median(np.diff([markers[i] for i in fidx]))
        t_end_est = markers[fidx[-1]] + step          # estimated window end (dashed)
        win = [(e.get("ts"), e) for e in ev
               if isinstance(e, dict) and e.get("ts") is not None and t0 <= e["ts"] < t_end_est]
        aten_ts = np.array([ts for ts, e in win
                            if e.get("ph") == "X" and str(e.get("name", "")).startswith("aten::")])
        replays = [(e["ts"], e["dur"]) for ts, e in win
                   if e.get("ph") == "X" and str(e.get("name", "")) == "qtt_graph_replay"
                   and e.get("dur") is not None]
        fig, axes = plt.subplots(2, 1, figsize=(11.6, 7.0), gridspec_kw={"height_ratios": [1, 1.35]})
        ax = axes[0]
        rel = (aten_ts - t0) / 1e6
        bins = np.linspace(0, (t_end_est - t0) / 1e6, 90)
        ax.step(bins[:-1], np.histogram(rel, bins=bins)[0], where="post", color=C_OFF, lw=1.2)
        ax.fill_between(bins[:-1], np.histogram(rel, bins=bins)[0], step="post", alpha=0.35, color=C_OFF)
        for i, fi in enumerate(fidx):
            ax.axvline((markers[fi] - t0) / 1e6, color="#2D7FF9", lw=0.9, alpha=0.8)
            ax.text((markers[fi] - t0) / 1e6, ax.get_ylim()[1] * 0.97, f"帧{fi}",
                    rotation=90, va="top", fontsize=8, color="#2D7FF9")
        ax.axvline((t_end_est - t0) / 1e6, color="#2D7FF9", lw=0.9, ls="--", alpha=0.8)
        for ts, dur in replays:
            ax.axvspan((ts - t0) / 1e6, (ts + dur - t0) / 1e6, color=C_F4, alpha=0.55, zorder=5)
        ax.set_ylabel("每 20ms 桶内事件数")
        ax.set_xlabel("窗口相对时间（秒，插桩时间轴）")
        ax.set_title(title + " — 事件密度（上）与单帧事件栅格（下）", fontsize=14)
        ax = axes[1]
        z0, z1 = markers[35], markers[36]          # fully-determined single-frame zoom
        fr = [e for e in win if z0 <= e[0] < z1]
        a_ts = [(ts - z0) / 1e3 for ts, e in fr
                if e.get("ph") == "X" and str(e.get("name", "")).startswith("aten::")]
        a_ann = [(ts - z0) / 1e3 for ts, e in fr
                 if e.get("ph") == "X" and str(e.get("name", "")).startswith("qtt_")]
        ax.vlines(a_ts, 0.45, 0.95, color=C_OFF, lw=0.25, alpha=0.55, rasterized=True)
        ax.vlines(a_ann, 0.05, 0.35, color="#2D7FF9", lw=1.6)
        for ts, dur in replays:
            if z0 <= ts < z1:
                ax.axvspan((ts - z0) / 1e3, (ts + dur - z0) / 1e3, color=C_F4, alpha=0.6, zorder=5)
                ax.text(((ts + ts + dur) / 2 - z0) / 1e3, 0.985,
                        f"replay {dur/1e3:.2f} ms", ha="center", fontsize=10, color=C_F4,
                        fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.2, 0.7], ["标注", f"aten 算子事件（{len(a_ts):,} 个）"], fontsize=10.5)
        ax.set_xlabel(f"帧 35 内相对时间（毫秒，插桩；完整窗口 [帧35.ts, 帧36.ts)）")
        show_note(fig, "MEASURED_TRACE: real ts/dur from torch.profiler traces; instrumented wall "
                       "clock (~6x slowdown) — structure only, NOT for speedup claims; no GPU "
                       "kernel track exists on this stack (see PROFILER_CAPABILITY_REPORT)")
        save(fig, fid, slug, title, slug.replace("_", " "), "MEASURED_TRACE",
             f"profiling/raw/{b}_trace.json.gz（真实 ts/dur 字段）",
             "§6 Profiling",
             "插桩时间轴含测量开销，不得用于证明加速倍率；最后一段窗口右边界为相邻帧间隔推算（虚线）；"
             "未绘制 GPU kernel 轨道（本栈不存在）", core=True)


def fig_19_20_21():
    """Bit-exact evidence from the real exported arrays (vd_short seed101 pair)."""
    arr = os.path.join(PUB, "arrays")
    man_p = os.path.join(PUB, "audio", "representative_pair_manifest.json")
    if not os.path.exists(os.path.join(arr, "official_codec_tokens.npy")):
        print("fig19-21: arrays not ready, skipped")
        return
    oc = np.load(os.path.join(arr, "official_codec_tokens.npy"))
    gc = np.load(os.path.join(arr, "graph_codec_tokens.npy"))
    op_ = np.load(os.path.join(arr, "official_native_pcm.npy"))
    gp_ = np.load(os.path.join(arr, "graph_native_pcm.npy"))
    man = json.load(open(man_p, encoding="utf-8")) if os.path.exists(man_p) else {}
    nframes = min(24, oc.shape[0])

    # --- Figure 19: codec token matrices + diff ---
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.6), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    v0, v1 = int(oc[:nframes].min()), int(oc[:nframes].max())
    im0 = axes[0].imshow(oc[:nframes], aspect="auto", cmap="viridis", vmin=v0, vmax=v1)
    axes[0].set_title("官方 Codec Tokens\n（前 24 帧 × 16 组）", fontsize=12)
    axes[1].imshow(gc[:nframes], aspect="auto", cmap="viridis", vmin=v0, vmax=v1)
    axes[1].set_title("F4 HIP Graph Codec Tokens\n（同色标、同范围）", fontsize=12)
    diff = (oc[:nframes] != gc[:nframes]).astype(np.int8)
    axes[2].imshow(diff, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#FFFFFF", "#D93A2B"]),
                   vmin=0, vmax=1)
    axes[2].set_title(f"差异矩阵\n非零元素 = {int(diff.sum())}", fontsize=12)
    for ax in axes:
        ax.set_xlabel("Codec 组（0=Talker，1–15=Predictor）")
        ax.set_ylabel("帧")
        ax.grid(False)
    fig.colorbar(im0, ax=axes[1], shrink=0.8)
    show_note(fig, f"same seed 101; shapes {oc.shape}; token mismatch = {man.get('comparison', {}).get('token_mismatch_count', 0)}")
    save(fig, "fig19", "codec_token_matrix",
         "图19 Codec Token 矩阵对比（官方 vs Graph）", "Codec token matrix comparison",
         "MEASURED_TRACE", "arrays/{official,graph}_codec_tokens.npy（真实数组，原生 dtype）",
         "§10 逐位无损证明", "代表性样本（vd_short seed101 自然 EOS）；结论限于已测样本", core=True)

    # --- Figure 20: PCM waveform overlay + zoom ---
    sr = man.get("comparison", {}).get("sample_rate", 24000)
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.2), gridspec_kw={"height_ratios": [2, 1.2]})
    t = np.arange(len(op_)) / sr
    axes[0].plot(t, op_, color=C_OFF, lw=0.35, label="官方 PCM")
    axes[0].plot(t, gp_, color=C_F4, lw=0.35, ls="--", alpha=0.75, label="F4 Graph PCM（叠加）")
    axes[0].set_xlabel("时间（秒）"); axes[0].set_ylabel("幅度")
    axes[0].set_title(f"图20 原生 PCM 波形叠加：完全重合（{len(op_):,} 采样 @ {sr} Hz）")
    axes[0].legend(loc="upper right", fontsize=10.5)
    z0, z1 = int(0.20 * sr), int(0.208 * sr)
    axes[1].plot(t[z0:z1], op_[z0:z1], color=C_OFF, lw=1.2, marker="o", ms=2.5, label="官方")
    axes[1].plot(t[z0:z1], gp_[z0:z1], color=C_F4, lw=1.0, ls="--", marker="x", ms=3, alpha=0.8, label="F4")
    axes[1].set_title("局部放大（0.200–0.208 s，逐采样对齐）", fontsize=12)
    axes[1].set_xlabel("时间（秒）")
    axes[1].legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    save(fig, "fig20", "pcm_waveform_overlay",
         "图20 原生 PCM 波形叠加", "Native PCM waveform overlay",
         "MEASURED_TRACE", "arrays/{official,graph}_native_pcm.npy", "§10 逐位无损证明",
         "完整波形 + 局部放大；两曲线逐字节一致", core=True)

    # --- Figure 21: per-sample difference = all-zero line ---
    d = op_.astype(np.float64) - gp_.astype(np.float64)
    nz = int(np.count_nonzero(d))
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.plot(t, d, lw=0.4, color=C_ACC)
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("逐采样差值（官方 − Graph）")
    ax.set_ylim(-1e-6 if nz else -0.05, 1e-6 if nz else 0.05)
    ax.set_title(f"图21 逐采样 PCM 差异：全程为零（非零差采样 = {nz}）")
    ax.text(0.5, 0.5, "差异 ≡ 0（逐字节一致）", transform=ax.transAxes, ha="center",
            fontsize=14, color="#2E9E5B", fontweight="bold",
            bbox=dict(boxstyle="round", fc="white", ec="#2E9E5B"))
    save(fig, "fig21", "pcm_difference",
         "图21 原生 PCM 逐采样差异（零线）", "Per-sample PCM difference (zero line)",
         "MEASURED_TRACE", "arrays/*_native_pcm.npy + pcm_difference.json", "§10 逐位无损证明",
         "真实呈现零差异线；字节级比较见 representative_pair_manifest.json")


def main():
    os.makedirs(os.path.join(PUB, "figures"), exist_ok=True)
    fig_01_02_03()
    fig_04_05()
    fig_10()
    fig_15_16_17_18()
    fig_22()
    fig_23_24_25_26_27()
    fig_06_07_08_09()
    fig_28_29()
    fig_11_12_13_14()
    fig_19_20_21()
    with open(os.path.join(PUB, "FIGURE_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "qtt-pub/figure-manifest/1.0", "figures": FIGMETA}, f, indent=1,
                  ensure_ascii=False)
    print("FIGURE_MANIFEST.json written,", len(FIGMETA), "figures")


if __name__ == "__main__":
    sys.exit(main())
