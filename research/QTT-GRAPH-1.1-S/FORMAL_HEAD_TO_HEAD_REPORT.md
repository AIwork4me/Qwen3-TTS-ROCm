# FORMAL_HEAD_TO_HEAD_REPORT.md — QTS05 (QTT-GRAPH-1.1-S)

Preregistration: `configs/prereg_formal_11S.json`, SHA256 frozen in the ledger **before** any
formal run (`c200c2e12023e28c…`). Matrix: 5 cold-start processes per model (q0–q4) ×
{B1 official sdpa+MATH, F4 fused graph} × 3 preregistered seeds × 4 scenarios, natural EOS,
48-frame seed-777 warmup per backend per process (captures land there), interleaved
rep→scenario→backend. Statistics: `scripts/summarize_formal_11S.py` →
`benchmark/formal_11S_summary.json`.

## 1. Formal results (warm pairs; paired median B1 wall / F4 wall)

| Model | Workload | Official B1 s | F4 s | Speedup (paired median) | CI95 (pairs) | CI95 (process-cluster) | Real-time speed | Bit-exact |
|---|---|---|---:|---:|---|---|---:|---|
| VoiceDesign | Short (casting_short_vd, 101–103) | 24.850 | 8.260 | **2.958×** | [2.9048, 3.0443] | [2.9062, 3.0144] | 1.975× | **15/15** |
| VoiceDesign | Technical (new_text_a, 102–104) | 29.671 | 9.894 | **2.949×** | [2.9043, 2.9989] | [2.9129, 2.9989] | 1.980× | **15/15** |
| Base ICL | Short (new_text_a, 201–203) | 25.638 | 8.701 | **2.922×** | [2.9008, 2.9357] | [2.9187, 2.9355] | 1.972× | **15/15** |
| Base ICL | Technical (new_text_b, 202–204) | 62.423 | 21.422 | **2.895×** | [2.8435, 2.9204] | [2.7991, 2.9101] | 1.957× | **15/15 collected / 10 warm** |

* base_tech note: the first F4 record per process (seed 202) captures the cap-1024 bucket
  inside the formal record (the warmup only covers scenarios[0]'s cap-512 bucket). Per the
  preregistered admission rule those 5 records are **cold** and excluded from the warm
  statistics → 10 warm pairs (mission's ≥15 collected pairs satisfied: 15 collected;
  warm subset 10 — reported as a stated limitation, not hidden).
* B1-median denominator note (FINAL sealing): the Official B1 median here (62.423 s) is over
  all **15 admitted B1 records** (B1 records are never cold, so the cold F4 records' B1 twins
  stay in this denominator); `final01_reconstruction.json` / FINAL_REPORT.md report the
  **warm-pair median 61.839 s** (same 10-pair denominator as the F4 median). Both are
  traceable to the same raw records; tables must state which denominator they use.
* CI note (FINAL sealing): "CI95 (pairs)" = pair bootstrap over the paired ratios;
  "CI95 (process-cluster)" = bootstrap resampling the 5 process tags. Two distinct,
  clearly-labelled estimators of the same paired-median speedup — never interchangeable.
* **Primary performance target (preregistered): geomean(vd_short, vd_tech) = 2.9536× —
  NOT MET at the point estimate (target ≥ 3.00×).** Per-scenario CI95 upper bounds reach
  3.044 (vd_short) / 2.999 (vd_tech); process-cluster CIs similar. Under the prereg claim
  rule this is `target_not_reached`: the result may be described as ≈2.95×, and "about 3×"
  only with this table attached — never as "statistically proven ≥ 3×".
* **Primary correctness target: MET — all 60 collected F4 records bit-exact vs B1**
  (codes_sha256 + pcm_sha256 + frames + sr + EOS + complete), zero fallbacks, natural EOS
  everywhere, and the official baseline itself is deterministic across all 5 processes per
  model (same scenario+seed → identical hashes, 20/20 combos).

## 2. Cold/warm separation (mission §8.3)

* Cold capture cost (in warmup, per process, `talker_step_cap512_official`): vd 335.8–421.1 ms,
  base 335.3–343.9 ms. base_tech's additional cap-1024 capture 285–354 ms (first formal record,
  see §1 note). Break-even at ~40 ms/frame saved ≈ **8–10 frames** per bucket.
* Model load: ~3.9–4.0 s warm cache / minutes cold — never inside any speedup.
* ICL reference encoding 7.6–12.4 s once per base process, identical reuse for B1 and F4 —
  never attributed to the graph.

## 3. Why the fresh matrix reads lower than the historical 3.1–3.4×

The historical 121-record dataset (`reports/QTT-GRAPH-1.1/FORMAL_DATASET_MANIFEST.json`,
`h2h_summary_v2.md`: vd 3.128/3.152, base 3.402/3.271) pooled processes that hosted **six
backends** (F2/F3/F5 graphs + lean + official) — higher memory pressure slowed the
interleaved official records (B1 vd_short ≈ 26.0 s median). Today's dedicated B1+F4 processes
measure the official baseline **faster** (B1 ≈ 24.5–24.9 s) at slightly lower F4 walls
(8.0–8.8 s after ~2 h of continuous GPU load vs 7.9 s historical). Both effects push the
paired ratio down ~5%. Both datasets are reported; the fresh preregistered matrix is the
primary claim (2.95×), the historical dataset stands as the mixed-process secondary (3.1–3.4×).
A labelled supplementary thermal check (one idle-recovered vd process) quantifies the
sustained-load component — see `STATISTICAL_AND_MECHANISM_REPORT.md`.

## 4. Evidence admission audit

120 formal records collected; 115 admitted warm; 5 excluded (base_tech seed202 cold captures,
preregistered rule) — exclusion list machine-recorded in `formal_11S_summary.json`.
No smoke runs (no `max_new_tokens` overrides), no duplicates (unique process tags q0–q4),
all files `done=true`, all records `complete=true` (natural EOS), platform fingerprint and
sampling-config hash identical across all processes, prereg workload texts/seeds unchanged.

## 5. Per-process paired medians (independence)

| process | vd_short | vd_tech | base_short | base_tech |
|---|---|---|---|---|
| q0 | 2.958 | 2.981 | 2.922 | 2.989 |
| q1 | 2.869 | 2.949 | 2.919 | 2.898 |
| q2 | 2.999 | 2.564 | 2.936 | 2.907 |
| q3 | 3.044 | 2.999 | 2.920 | 2.898 |
| q4 | 2.964 | 2.945 | 2.929 | 2.654 |

Process-level scatter (2.56–3.04) reflects sporadic host jitter (four F4 records with
+1.7…+8.5 s stalls, e.g. 16.79 s vs typical 8.0 s — Windows background activity); the
paired-median statistics include them (no post-hoc outlier removal). A labelled sensitivity
analysis without the four jitter records gives vd_short ≈ 2.97–3.00×, vd_tech ≈ 2.97× —
below 3.00 regardless; the conclusion is jitter-robust.
