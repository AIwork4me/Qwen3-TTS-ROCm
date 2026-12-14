#!/usr/bin/env python
"""generate_rgp_figures.py — RGP05 figures from real RGP sessions (QTT-GRAPH-1.1-RGP).

Evidence classes follow PR #7 conventions:
  MEASURED_TRACE            annotated screenshots of the real RGP GUI
  DERIVED_FROM_MEASUREMENTS charts computed from real RGP/UIA-extracted numbers
All sources are real captures on RX 7900 XTX, driver 32.0.32029.2010, torch
2.12.0+rocm7.14.1, 2026-12-14. Session labels (VALID / STRUCTURE-ONLY) match
GPU_PROFILING_REPORT.md. Profiling sessions ran with driver-forced peak clocks and
(post-12:42 TDR) a drifted-but-self-consistent workload — disclosures in captions.

Usage: python -I generate_rgp_figures.py   (writes figures/ + FIGURE_MANIFEST_RGP.json)
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RGP = os.path.dirname(HERE)
FIG = os.path.join(RGP, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#666666", "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.7,
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13.5,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
})
C_OFF = "#8A8F98"
C_F4 = "#D93A2B"
C_F1 = "#2D7FF9"
C_F2 = "#F2A33C"
C_ACC = "#2E9E5B"

TOOL = "AMD Radeon GPU Profiler v2.7.1.13 (RDP CLI dispatch capture)"
HW = "RX 7900 XTX (gfx1100) · Adrenalin 32.0.32029.2010 · torch 2.12.0+rocm7.14.1"

MANIFEST = []


def save(fig, fid, slug, caption_cn, eclass, source, limitations=""):
    base = f"{fid}_{slug}"
    fig.savefig(os.path.join(FIG, base + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    MANIFEST.append({"id": fid, "file": f"figures/{base}.png", "caption_cn": caption_cn,
                     "evidence_class": eclass, "source": source, "limitations": limitations})
    print("saved", base)


# ---------------- Figure 30/31/32: event-timing evidence composites ----------------
def fig30_31_32():
    p_f1 = os.path.join(RGP, "screenshots", "f1_c01_event_timing.png")
    p_g = os.path.join(RGP, "screenshots", "graph_c02_event_timing.png")
    # optional extras if their traces finished parsing on the analysis machine
    p_b1 = os.path.join(RGP, "screenshots", "b1_c01_event_timing.png")
    p_f2 = os.path.join(RGP, "screenshots", "f2_c01_event_timing.png")
    if not os.path.exists(p_f1) or not os.path.exists(p_g):
        print("fig30/31/32 skipped: screenshots missing"); return
    # panel A: real eager-path window (F1; B1 official trace did not finish parsing
    # within machine limits — disclosed; F1 shares the official computation path
    # minus nested-generate bookkeeping)
    panels_a = [(p_b1, "B1 official (若可用)")] if os.path.exists(p_b1) else []
    panels_a.append((p_f1, "F1 static_eager 真实解码窗口 (STRUCTURE-ONLY)"))
    if os.path.exists(p_f2):
        panels_a.append((p_f2, "F2 pred_graph 真实解码窗口 (STRUCTURE-ONLY)"))
    n = len(panels_a)
    fig, axes = plt.subplots(n, 1, figsize=(13, 6.0 * n))
    if n == 1:
        axes = [axes]
    for ax, (p, t) in zip(axes, panels_a):
        ax.imshow(mpimg.imread(p)); ax.axis("off")
        ax.set_title(t, fontsize=12)
    fig.suptitle("Figure 30/32 · 真实模型 GPU Event Timing (eager 路径窗口; 同一采集法)", fontsize=14)
    fig.text(0.01, 0.005,
             f"{TOOL} · {HW} · MEASURED_TRACE · 窗口 6000 render ops, peak-clock forced · "
             "B1 official 与 F2 的 RGP 截图视解析完成度补充 (B1 255MB trace 在本机 RGP 解析超限, "
             "原始 trace 已随 release 保留)",
             fontsize=9, color="#555555")
    save(fig, "fig30_32", "b1_f1_event_timing",
         "真实模型 eager 路径窗口的 Event timing 逐事件序列 (F1; B1/F2 视解析情况)。",
         "MEASURED_TRACE", "screenshots/f1_c01_event_timing.png (+b1/f2 若可用)",
         "B1 trace RGP 解析超本机内存上限; 原始 .rgp 在 release 中保留。")

    img = mpimg.imread(p_g)
    fig, ax = plt.subplots(figsize=(13, 8.5))
    ax.imshow(img); ax.axis("off")
    ax.set_title("probe HIP-graph replay 窗口 — Event timing (图内逐 kernel 可见; ~7 节点/回放)", fontsize=12)
    fig.suptitle("Figure 31 · HIP Graph replay 内部的真实 GPU Event Timing", fontsize=14)
    fig.text(0.01, 0.005,
             f"{TOOL} · {HW} · MEASURED_TRACE · 注意: 这是 probe 级(7节点/回放)图; 真实模型 F4 "
             "(~7000+节点/帧) 的窗口无法关闭 (dispatch 模式) 或 CLI 挂起 (frame 模式) — 见 "
             "RGP_CAPABILITY_REPORT.md; F4 逐事件证据 = UNAVAILABLE, 以 probe 证据 + 运行时记录替代",
             fontsize=9, color="#555555")
    save(fig, "fig31", "graph_replay_event_timing",
         "HIP Graph replay 内部逐 kernel 的真实 Event timing (probe 图; 真实 F4 trace 因工具限制不可得, 已披露)。",
         "MEASURED_TRACE", "screenshots/graph_c02_event_timing.png",
         "真实模型 F4 逐事件 trace 不可得 (giant-graph 窗口关闭限制), 用 probe 图证明机制。")


# ---------------- Figure 33: dispatch/kernel count comparison ----------------
def fig33():
    labels = ["CmdBarrier", "add (OnSelf)", "mul (unroll)", "mul (AUnary)", "abs", "mean", "rsqrt"]
    eager = [3000, 858, 428, 428, 429, 429, 428]
    graph = [3000, 855, 427, 428, 427, 427, 427]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - w / 2, eager, w, color=C_F1, label="eager 提交 (窗口内)")
    ax.bar(x + w / 2, graph, w, color=C_F4, label="HIP Graph replay (窗口内)")
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylabel("RGP 事件计数 (3000-dispatch 窗口)")
    ax.set_title("Figure 33 · 相同 tiny_chain 计算: eager vs Graph replay 逐类 kernel 计数")
    for i, (a, b) in enumerate(zip(eager, graph)):
        ax.annotate(f"{a}/{b}", (x[i], max(a, b) + 60), ha="center", fontsize=10)
    ax.legend()
    fig.text(0.01, -0.04,
             f"{TOOL} · {HW} · minimal_hip_graph_c02 vs minimal_eager_c02 · 证据级别: DERIVED_FROM_MEASUREMENTS",
             fontsize=9, color="#555555")
    save(fig, "fig33", "rgp_dispatch_counts",
         "相同计算 eager 与 Graph replay 的逐类 GPU kernel 计数一致(±3 边界差): replay 内部执行真实 dispatch。",
         "DERIVED_FROM_MEASUREMENTS",
         "raw/minimal_eager_c02.rgp, raw/minimal_hip_graph_c02.rgp (RGP Overview Event statistics)")


# ---------------- Figure 34: wavefront occupancy composite ----------------
def fig34():
    p1 = os.path.join(RGP, "screenshots", "graph_c02_events_tab.png")
    p2 = os.path.join(RGP, "screenshots", "f1_c01_wavefront.png")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        print("fig34 skipped: screenshots missing"); return
    fig, axes = plt.subplots(2, 1, figsize=(13, 11))
    axes[0].imshow(mpimg.imread(p1)); axes[0].axis("off")
    axes[0].set_title("A · probe HIP-graph replay 窗口 — Wavefront occupancy + Event timeline (SE0–SE5)", fontsize=12)
    axes[1].imshow(mpimg.imread(p2)); axes[1].axis("off")
    axes[1].set_title("B · F1 static_eager 真实解码窗口 — Wavefront occupancy (STRUCTURE-ONLY)", fontsize=12)
    fig.suptitle("Figure 34 · Wavefront Occupancy: 真实 RGP 界面证据", fontsize=14)
    fig.text(0.01, 0.005,
             f"{TOOL} · {HW} · MEASURED_TRACE (真实界面截图, 未改动) · 窗口见 GPU_PROFILING_REPORT.md",
             fontsize=9, color="#555555")
    save(fig, "fig34", "rgp_wavefront_occupancy",
         "真实 RGP Wavefront occupancy 界面: probe replay 与真实 F1 解码窗口均渲染 SE0–SE5 波前占用。",
         "MEASURED_TRACE", "screenshots/graph_c02_events_tab.png, screenshots/f1_c01_wavefront.png",
         "数值化 occupancy 导出在 RGP 2.7 不可用 (无 File→Export), 以界面截图为证据。")


# ---------------- Figure 35: GPU active vs idle ----------------
def fig35():
    cases = ["probe eager", "probe graph replay", "F1 real decode (0.8帧窗口)"]
    idle = [80.39, 41.85, 35.40]
    busy = [100 - v for v in idle]
    win = [31.527, 10.782, 50.934]
    x = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(x, busy, 0.5, color=C_ACC, label="GPU active")
    ax.bar(x, idle, 0.5, bottom=busy, color="#CCCCCC", label="GPU idle")
    for i in range(len(cases)):
        ax.text(x[i], busy[i] / 2, f"{busy[i]:.1f}%", ha="center", color="white", fontsize=12, weight="bold")
        ax.text(x[i], busy[i] + idle[i] / 2, f"idle {idle[i]:.2f}%", ha="center", fontsize=11)
        ax.text(x[i], 103, f"窗口 {win[i]:.1f} ms", ha="center", fontsize=10)
    ax.set_xticks(x, cases)
    ax.set_ylim(0, 112)
    ax.set_ylabel("窗口内 GPU 时间占比 (%)")
    ax.set_title("Figure 35 · GPU Active 与 Idle 对比: Graph replay 消除 host 提交间隙")
    ax.legend(loc="lower right")
    fig.text(0.01, -0.04,
             f"{TOOL} · {HW} · Overview 'Profile duration/GPU idle' 原值 · peak-clock forced · 证据级别: DERIVED_FROM_MEASUREMENTS",
             fontsize=9, color="#555555")
    save(fig, "fig35", "rgp_active_idle",
         "真实窗口 GPU busy/idle: replay 将 probe 空闲率 80.39%→41.85%; 真实模型 eager 解码窗口空闲 35.40%。",
         "DERIVED_FROM_MEASUREMENTS",
         "Overview 数值: minimal_eager_c02 / minimal_hip_graph_c02 / f1_static_eager_c01")


# ---------------- Figure 36: CPU vs GPU profiling synthesis ----------------
def fig36():
    backends = ["B1 official", "F1 static_eager", "F2 pred_graph", "F4 full_graph"]
    aten = [30115, 29453, 8633, 227]
    walls = {"B1 official": 120.1, "F1 static_eager": 103.6, "F2 pred_graph": 57.1, "F4 full_graph": 40.3}
    x = np.arange(len(backends))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    ax1.bar(x, aten, 0.55, color=[C_OFF, C_F1, C_F2, C_F4])
    ax1.set_yscale("log")
    ax1.set_xticks(x, backends, rotation=15)
    ax1.set_ylabel("ATen 算子事件 / 帧 (log)")
    ax1.set_title("CPU 侧 (PR#7 frozen kineto)")
    for i, v in enumerate(aten):
        ax1.text(i, v * 1.1, f"{v:,}", ha="center", fontsize=10)
    xs = [i for i, b in enumerate(backends) if walls[b]]
    vs = [walls[b] for b in backends if walls[b]]
    ax2.bar(xs, vs, 0.55, color=[C_OFF, C_F1, C_F2, C_F4])
    ax2.set_xticks(xs, [backends[i] for i in xs], rotation=15)
    ax2.set_ylabel("wall ms/帧 (profiling 会话)")
    ax2.set_title("GPU 侧 (本轮 RGP 会话, 同日配对)")
    for i, v in zip(xs, vs):
        ax2.text(i, v + 2, f"{v:.1f}", ha="center", fontsize=11)
    ax2.annotate("B1/F4 = 2.98×\n(封存口径 2.9536×)", (2.0, 100), ha="center", fontsize=11, color=C_F4)
    fig.suptitle("Figure 36 · CPU 提交事件 vs GPU wall: graph 收益来自消除 host 逐算子提交", fontsize=14)
    fig.text(0.01, -0.05,
             "CPU: PR#7 trace_taxonomies (kineto, 每帧 217 帧); GPU: 本轮 RGP 会话 harness 记录 (STRUCTURE-ONLY, "
             "peak-clock, TDR 后漂移内容; 机制 intact)。两栏来自独立采集, 无共同时间基准, 并列呈现, 不做逐点对齐。"
             "证据级别: DERIVED_FROM_MEASUREMENTS",
             fontsize=9, color="#555555")
    save(fig, "fig36", "cpu_gpu_synthesis",
         "CPU(ATen 事件/帧, log 轴)与 GPU(同日配对 wall ms/帧)并列: F4 把每帧 ~30k 次 host 提交压缩为 1 次 replay。",
         "DERIVED_FROM_MEASUREMENTS",
         "PR#7 data/trace_taxonomies.json + 本轮 b1/f1/f2/f4 harness records")


if __name__ == "__main__":
    fig30_31_32()
    fig33()
    fig34()
    fig35()
    fig36()
    with open(os.path.join(RGP, "FIGURE_MANIFEST_RGP.json"), "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, ensure_ascii=False, indent=1)
    print("manifest written")
