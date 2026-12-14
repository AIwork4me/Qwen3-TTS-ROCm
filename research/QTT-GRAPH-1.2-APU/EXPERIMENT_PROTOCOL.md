# APU 1.2 • preregistration
Base cf1dfb2 (PR6 open). Windows gfx1151, local BF16, F01 text + dictionary + V4.0.
Use PR6 bench_h2h.SCEN seeds plus 0,1,2 for formal, plus 0 for ablation, 104 long.
Generation defaults untouched except long max_new_tokens 4096. Recover engineering
reference using B2 vd_short 101 PCM16, freeze WAV and text, encode once/process for both arms.
B0/B1/B2/B3/B4 are independent diagnostics (default/math/eager/flash/efficient).
Force math throughout B1 and F0–5 including tokenizer. One complete pair per ablation cell
per scenario, B1 first then F0..5, warm 48 steps seed 777 and classify captures separately.
Gate F4 per model on exact natural short and technical, zero fallback, else test eligible F2.
Formal five sequential processes per model, alternate pair order by process + scene + rep.
Prime required buckets with 777 before timing. Separate cold if any new capture.
Wall = synchronized public generation incl codec, no profiler. Model load and ICL outside.
Compare shape, dtype, bytes of generated codes and native PCM, sample rate, terminal EOS,
frames and no fallback. Exclude failures from speed claims, retain failures. No score retries.
Report median paired ratio, ratio of medians, p95, per-pair realtime and process-cluster
percentile bootstrap 4000 seed 1 (resample whole processes). VD geometric mean of scene
paired medians. Long is separate single B1/F2 pair. No CI for n=1.
T1–9 / forced lengths, RNG, fallback and instrumented traces never enter formal results.

## Pre-formal lineage update
PR 6 was merged during diagnostics. cf1dfb2f6d16b2d4ffeb875fe140bf9d532a9949
and main a735a3b694c43640d3587aa1ac55ee4674da2cce share Git tree
f94b68fc36b4a6f0657ec281f9042a307d58064c. Pre-main diagnostic commits are retained
in the local pre-main.bundle. Rebased the unpublished series before formal, no file
differences. Both models failed F4 in both ablation cells; F2 passed all four.
Use F2. Per the sealed taxonomy, also report secondary pair resampling (4000, seed 0)
apart from primary process-cluster resampling (4000, seed 1), NumPy default_rng.

## Supplemental width probe, outside confirmation
After the stock cap512 failure, the pre-planned growth stream 301 was exact with
384 → 512. Test (256,384,512,1024), initial_frames=1, separately on every
ablation reference and synthetic valid lengths 201–1024. This is a diagnostic.
No change to the original F1/F3/F4/F5 rows, F2 confirmation, defaults or auto gate.

## Secondary confirmation, frozen after pilot and before new processes
All four width-aware F4 pilots matched their B1 references. Keep initial F4 failures
and F2 primary matrix unchanged. Independently compare B1 with F4 at initial_frames=1,
buckets=(256,384,512,1024), exact_max_cap=1024. Repeat the original 5×2×3 design,
ordering, seeds and rules. Warm both full workloads and required buckets. Abort that
model after a process exhibiting any mismatch, retain failed pairs. Tag narrow-*,
analyze separately. This tests an implementation change, with no ranking or score target.
