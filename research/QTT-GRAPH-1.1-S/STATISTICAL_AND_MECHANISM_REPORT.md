# STATISTICAL_AND_MECHANISM_REPORT.md — QTS06 (QTT-GRAPH-1.1-S)

## Part A — Statistics

### A.1 What was wrong and what was fixed (mission §9.1 items)

| # | Defect (v1 `summarize_h2h.py` / reporting chain) | Fix |
|---|---|---|
| 1 | Speedup = ratio of two independently-pooled medians | **Paired** median: every candidate record paired with the B1 record of the same (model, scenario, seed, **process tag**); ratio per pair, median over pairs (`speedup_paired_median`) |
| 2 | Bootstrap resampled the two groups independently (audio and wall also resampled independently for realtime CI) | Percentile bootstrap **over pairs**; realtime CI resamples the per-record ratio `audio/wall` with one joint index draw |
| 3 | Reference-hash index lacked the process dimension → same-seed cross-process overwrites | Index = (model, scenario, seed, **tag**); B2 (separate processes) pairs by seed with the nearest-median B1 and is flagged cross-process |
| 4 | Single-sample groups rendered degenerate CI `[x, x]` | CI = **null**; rendered "N/A (single sample)" |
| 5 | B2 rows labeled B1 | Root cause in `fill_report.py` (ZN lookup shadowed the attn branch) — fixed; labeling now keyed on (backend, attn) |
| 6 | Warmup capture events dropped (full_graph showed "0 runs, 0 ms" cold capture) | Warmup capture events surfaced per backend/process (`warmup_capture_ms`, cold-cost table) |
| 7 | 96-frame smoke runs matched the raw glob | Glob excludes summary outputs; any file with `max_new_tokens` set or capped records is quarantined with an explicit `excluded_files` list |
| 8 | 3.20× vs 3.26× ledger narration | Adjudicated in `reports/QTT-GRAPH-1.1/SCIENTIFIC_CORRECTION_REPORT.md` (3.20 = single-process p1; formal = 3.26); ledger immutable, correction record stands |

The 121-record historical dataset was recomputed under these conventions in
`benchmark/h2h_summary_v2.json` (prior session, adopted); this mission's fresh matrix uses
`scripts/summarize_formal_11S.py` with the same conventions plus a **process-cluster
bootstrap** (resampling the 5 process tags with replacement) because processes are the only
independent units — within-process seeds are repeated measures. With 5 processes the cluster
CI is itself uncertain; both CIs are reported and no inference beyond them is claimed.

### A.2 Formal results (see FORMAL_HEAD_TO_HEAD_REPORT.md for the full table)

Paired medians (brackets = **pair-bootstrap CI95**; process-cluster CI95 reported alongside in
the FINAL_REPORT table — two distinct, clearly-labelled estimators of the same paired median):
vd_short **2.958×** [2.9048, 3.0443], vd_tech **2.949×** [2.9043, 2.9989],
base_short **2.922×** [2.9008, 2.9357], base_tech **2.895×** [2.8435, 2.9204] (10 warm pairs,
warm-pair B1 median 61.839 s; 5 cold-excluded per prereg). Primary preregistered target
geomean(vd_short, vd_tech) =
**2.9536× — NOT MET** at point estimate (≥3.00×). Claim discipline: "约 2.95×/approximately
3×" with the table attached; **never** "statistically proven ≥3×". Historical mixed-process
dataset: 3.128/3.152/3.402/3.271 — reported as secondary with the composition caveat.

### A.3 Why fresh ≠ historical (measured, not speculated)

* Official B1 is ~5% faster in dedicated B1+F4 processes (vd_short 24.85 s fresh median vs
  25.97 s historical pooled median that included 6-backend memory-loaded processes).
* F4 is ~3% slower late in a ~2.5 h continuous-load session (8.26 s vs 7.97 s historical).
* A labelled **supplementary thermal-recovery run** (one vd process after ≥10 min idle, tag
  `r0`, `formal_vd_r0_thermal.log`, explicitly NOT part of the preregistered matrix)
  quantifies the recovery: see §B.6.
* Sporadic host jitter produced 4 outlier F4 walls (16.79/13.33/13.57/10.18 s vs typical
  8.0–8.8 s). Kept in the primary statistics (no post-hoc removal); the labelled
  sensitivity analysis without them stays below 3.00× (vd_short ≈ 2.97–3.00), so the
  conclusion is jitter-robust in the direction that matters (target not met).

## Part B — Mechanism attribution (mission §9.4)

### B.1 Per-frame anatomy of the official path

One codec frame = **16 model forwards** (15 code-predictor steps + 1 talker decode step;
`evidence/r3/verify_sdpa_math.json` T1/T9). Measured kernel/launch counts and costs
(`evidence/r3/kernel_cost.json`, `graph_cost.json`):

* ≈ **7,700 small kernel launches per frame** in eager (op-instance count: RMSNorm 150+56+206,
  GEMM linears 75/150/75/150 … per frame classes).
* Per-op host-submission cost ≈ **5–6 µs eager** (e.g. tiny_inplace_mul 5.2 µs, mul 6.4 µs)
  vs **3–4 µs graph-node floor** — i.e. roughly half the wall time of tiny ops is launch, not
  compute; RMSNorm(1024) 49.5 → 17.1 µs inside a graph (2.9×).
* Fused cap-512 step graph: **one replay per frame, cpu_launch_ms = 4.1 ms** (the single
  replay submission) vs ≈38 ms of eager host submission for the same ~7,700 launches — this
  is the host-overhead elimination the mission asks to isolate.

### B.2 What each mechanism contributes (ablation, all bit-exact — ABLATION_REPORT.md)

| Step | Gain | Evidence |
|---|---|---|
| B1 → F0 lean loop | ≈1.00× (nothing) | fresh ablation + historical CTRL-lean 1.006–1.079× |
| F0 → F1 StaticCache + device 4D mask | **1.17–1.21×** | fresh ablation, both models |
| F1 → F4 graph capture/replay (identical computation) | **2.55–2.60× more** | fresh ablation |
| F2 predictor graph only | 2.19–2.21× | predictor = 76–80% of official frame time (T9: graph replay 28.5 ms vs official nested generate 91.6 ms) |
| F3 talker graph only | ≈ F1 (1.17–1.19×) | the eager predictor loop dominates the remainder |
| F5 hybrid | ≈ F4 within noise (≤0.06×) | scheduling policy, not a new algorithm |

### B.3 Count taxonomy (mission's mandatory distinction)

* **Host Launch Count**: eager ≈ #kernels (~7,700/frame); F4 = 1 replay submission/frame
  (4.1 ms) + negligible buffer writes.
* **GPU Kernel Execution Count**: **unchanged** by graphing — HIP graphs replay the same
  kernels; they do not fuse computation (mission §4.3's explicit caveat, confirmed).
* **Graph Node Count**: not measurable on this stack — `CUDAGraph.debug_dump` fails on ROCm
  (`qts06_graph_nodes.json` records the FileNotFoundError with an absolute path; the R1
  attempt failed the same way). Documented proxy: node count ≈ kernel count per frame.
* **Graph Replay Count**: exactly 1 per decoded frame (replays == generated frames in every
  evidence file: 217/217, 549/549, 1099/1099, 2470/2470). Replay-count reduction ≠
  kernel-count reduction.

### B.4 Predictor vs talker split

Official frame ≈ 110–121 ms (B1): predictor nested generate ≈ 76–80% (T9 microbench 91.6 ms
official predictor alone at cap-512 scale), talker step ≈ 20–28%. Hence F2 (graph the
predictor) reaches ≈2.2×, F3 (graph the talker only) barely moves the total, and F4 (fuse
both into one graph) reaches ≈2.9–3.0×.

### B.5 Capture cost, amortisation, memory

* Capture (formal q0–q4 warmups): fused cap-512 step graph **335.8–421.1 ms** per process;
  cap-1024 bucket 285–354 ms (base_tech first record); predictor single graph 201–233 ms
  (historical). Never a single "337 ms" number (see SCIENTIFIC_CORRECTION_REPORT §4).
* Amortisation: at ~40 ms/frame saved, break-even ≈ **8–10 frames** — any request longer
  than ~1 s of audio profits; F5 avoids paying it for very short requests.
* Extra memory: graph pool for the fused cap-512 runner ≈ **976 MB** (dominated by MIOpen
  GEMM workspaces; `graph_cost.json`), runner-with-pool 1.84 GB at cap 512 / 3.47 GB cap
  1024 / 6.74 GB cap 2048 (T6) ≈ **3.2 MB per cached position** — the price of the exact
  (official-attention) graph, accepted because GQA alternatives are rejected.

### B.6 Thermal / sustained-load note (supplementary, labelled — result: NO recovery effect)

`formal_vd_r0_thermal.log` (tag `r0`, one full vd process after ≥10 min GPU idle, explicitly
**outside** the preregistered matrix): vd_short paired median **2.945×** (pairs 2.908/2.984/
2.945), vd_tech **2.954×** (3.009/2.954/2.910), all records bit-exact, B1 walls 23.5–25.4 s —
statistically indistinguishable from the q0–q4 session (2.958/2.949). **The sustained-load
hypothesis is rejected**: the fresh-vs-historical gap is the process-composition effect on the
official baseline (lean B1+F4 processes measure B1 faster), not thermal state. The 2.95×
primary is robust across load conditions; it cannot be upgraded by the supplementary run.

### B.7 Why no FlashAttention / custom kernels were needed

The bottleneck is host submission of thousands of tiny kernels, not kernel quality. B0
(official default fused SDPA) cannot execute on this platform at all (flash/mem-efficient
fail in eager, 0/45 — platform evidence r1/r2); and any attention-kernel replacement breaks
bit-exactness by definition (MATH SDPA reduction order is part of the official semantics).
HIP graphs deliver the launch-overhead elimination while keeping every official op — which
is precisely the mission's mechanism.
