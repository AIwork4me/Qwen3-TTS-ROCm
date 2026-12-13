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
