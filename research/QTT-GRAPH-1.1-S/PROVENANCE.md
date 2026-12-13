# PROVENANCE.md — FINAL00 evidence-to-code provenance audit (QTT-GRAPH-1.1-S-FINAL)

Question: do PR #6's formal experiments correspond to a recoverable, auditable source state —
especially given that two Codex sessions shared one working tree? Answer: **yes, with two
explicitly bounded uncertainties**, both covered by empirical invariance evidence and, for the
final HEAD, by a fresh reproduction run.

## 1. Experiment timeline (file mtimes + chain logs; see §5 caveat on `run_ts`)

| Window (2026-12-13, local) | Experiment | Evidence file (mtime) |
|---|---|---|
| 21:46–21:55 | ablation vd / base | `qts01_ablation_*.json` |
| ~21:35 | capture-order matrix | `qts03_capture_order.json` |
| ~21:52 | RNG stream continuity | `qts02_rng_stream.json` |
| 22:03–22:23 | formal vd q0→q4 (5 cold processes) | `h2h_voice-design_sdpa_math_q[0-4].json` |
| 22:23–22:56 | formal base q0→q4 | `h2h_base_sdpa_math_q[0-4].json` |
| ~22:57 | strict L2 gate rerun | `qts03_l2_gate.json` |
| ~23:09 | F2 long-form probe | `qts04_f2_long.json` |
| ~23:19 | capacity boundary C1–C3 | `qts04_capacity_boundary.json` |
| 23:27–23:31 | supplementary thermal r0 | `h2h_voice-design_sdpa_math_r0.json` |
| 2026-12-14 ~07:2x | final-HEAD reproduction (FINAL00) | `final00_provenance_repro.json` |

## 2. Source-version matrix (git history of the experiment-relevant files)

| File | Last change before the formal matrix | Changes during 22:03–23:31 | Final HEAD state |
|---|---|---|---|
| `qtt/core.py` | `53f7640` 22:32 — **contains exactly the F1 (`static_eager`) edits, byte-identical** to the working tree the formal processes imported (the concurrent session committed this session's uncommitted F1 work verbatim; diff vs `31cbd9c` = F1 only) | `2c78593` 23:25 — QGC15: `fused_sdpa_usable` probe now uses a **private RNG generator** (startup-only; called solely from `ensure_runnable_attention` before any seeding/timing) | F1 + QGC15 |
| `qtt/select.py` | `31cbd9c` 21:32 (stable throughout) | none | same |
| `qtt/attention.py` | `05c22bc` 16:46 (stable; GQA rejected/unreachable) | none | same |
| `scripts/bench_h2h.py` | working tree with the `eager_frames` delta (committed later in `ec112e8`) | none | same |

**Bounded uncertainty #1 (which core.py revision each late process imported):** the QGC15 edit
landed in the working tree at an unrecorded moment inside 22:32–23:25 (its commit is 23:25:32).
Therefore: formal matrix (22:03–22:56), L2 gate and F2-long (≤23:09) ran with **F1 core.py** or
**F1+QGC15** (edit-time unknown); boundary probe (23:19) likewise; r0 (23:27) definitively
F1+QGC15; the final HEAD is F1+QGC15. The delta is confined to a startup probe that (a) runs
before any per-request seeding and outside every timed region and (b) cannot change generation
outputs — proven empirically by §4.

## 3. Fingerprints (recorded in every raw file)

Platform: torch 2.12.0+rocm7.14.1 · HIP 7.14.60850 · gpu "AMD Radeon RX 7900 XTX" — identical
in all 11 h2h files. Sampling: checkpoint defaults, `sampling_config_hash 96bfa050…`
(FORMAL_DATASET_MANIFEST). Models: local snapshots `1fb7c3d2a45e5da3…` (VoiceDesign) /
`45feed57dfb63675…` (Base) (QUALITY_GATE_REPORT). Preregistration SHA256 `c200c2e12023e28c…`
frozen in the ledger before any run; `configs/prereg_formal_11S.json` still hashes to it.

## 4. Empirical output-invariance across the source window

All 10 formal processes (whichever core.py revision each imported) plus r0 produce
**identical B1 hashes per (scenario, seed)** across processes, and all 60 F4 records are
bit-exact against their same-process B1 twins (`final01_reconstruction.json` C2). If the QGC15
delta had any output effect, cross-process identity would have broken at the process boundary
where the revision changed. It did not.

**Final-HEAD reproduction (FINAL00 supplementary run, 2026-12-14):** fresh process at branch
HEAD `e565ee3` (source sha256-16 recorded in the evidence): official run of vd_short seed 101
== matrix B1 records (codes/PCM/frames/sr/EOS), F4 run == matrix F4 records, official == F4.
`verdict: true`. The delivered source reproduces the formal evidence byte-for-byte.

## 5. `run_ts` metadata anomaly (recorded honestly; does not affect measurements)

Every `h2h_*.json` from BOTH sessions (historical p0/p1/solo/long/eager AND this mission's
q0–q4/r0 — 19 files) carries `run_ts` values whose seconds field always equals the minutes
field (e.g. 22:03:03, 22:07:07 …), and consecutive values contradict file mtimes by 12–25 s —
so `run_ts` is **not a reliable wall-clock source**; its generating mechanism was not
recoverable (no rewriter found in-repo, no shadow `time.py`, interactive `strftime` behaves
correctly). Consequence: the authoritative execution timeline in §1 is built from file mtimes,
chain logs and live session observation — all mutually consistent — and `run_ts` is treated as
unreliable metadata only. The measurement payloads (wall times, hashes, counters) were
corroborated live during the session and re-derived independently in FINAL01.

## 6. Local commits vs the remote REST-API tree

Remote branch `research/qtt-graph-1.1-bit-exact-native-pytorch` @ `09159ab` (parent `7d26f05`
= remote main). Blob-level comparison: **264/264 files identical to local commit `8945be0`**
(the stable HEAD throughout the publish window 23:38:05–~23:44). Local HEAD `e565ee3` differs
in exactly 2 files (`MISSION_STATE.json`, `EXPERIMENT_LEDGER.jsonl` — the post-publish
bookkeeping commit). The FINAL02/FINAL04 revisions below are republished so the remote branch
ends byte-identical to the final local commit.

## 7. Verdict

Experiments ↔ source correspondence is established: (i) all formal matrix processes ran
working-tree source that is byte-captured by git commit `53f7640` (F1) with the sole possible
delta being the output-neutral startup probe (QGC15) for processes after its unknown edit time;
(ii) the final HEAD reproduces the evidence outputs exactly; (iii) the remote tree equals the
published local snapshot. No substantive source difference between experiment-time and
delivered code beyond QGC15 (startup probe, proven output- and timing-neutral), hence no
further real-machine reruns were required beyond the §4 reproduction run.
