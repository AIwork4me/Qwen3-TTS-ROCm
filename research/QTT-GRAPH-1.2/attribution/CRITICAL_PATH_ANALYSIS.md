# CRITICAL_PATH_ANALYSIS — QTT-GRAPH-1.2 / R3-06

Data: `attribution/CRITICAL_PATH.json`, `attribution/GPU_TIME_BREAKDOWN.csv`, `benchmarks/timeline/*_t2.json`.

## Per-frame critical path (steady state, measured)

| mode | frame wall | GPU-observed span | host interval | inter-frame gap | who is on the critical path |
|---|---|---|---|---|---|
| B1 | 99.8 ms | 96.67 ms | 98.9 ms | 2.15 ms | **the host** — it must submit 8,205 dispatches; the GPU finishes each kernel (5.06 µs) faster than the host can enqueue the next (≈7.1 µs) |
| F2 | 54.4 ms | 51.76 ms | 53.5 ms | 1.67 ms | mixed — the predictor frame is one launch, the talker step is still host-driven |
| F4 | 45.0 ms | 40.93 ms | 44.6 ms | 3.40 ms | **the GPU** — one launch per frame, the host is ahead |

## The identity that closes the accounting

```
wall(B1) - wall(F4) = [span(B1) - span(F4)] x 227 + [gap(B1) - gap(F4)] x 227 + residual
  12.673 s          =      12.653 s            +        (-0.283 s)        +  0.303 s
```

Span is the GPU-observed per-frame interval, which already contains the kernel execution, so the kernel term
cannot be added again. Kernel execution is identical in both modes (41.541 ms/frame measured on the replay).

## Why the inter-frame gap is *negative*

F4 has a slightly larger inter-frame gap (3.40 ms vs 2.15 ms) because the per-frame D2H token readback and the
sampling work now happen while the GPU is idle with nothing queued, whereas in B1 they overlap with the tail of
the frame's dispatch stream. This is a real, small, correctly-signed effect and is why the two components must
not be merged into one "idle" number.

## Sync-frequency ablation (does cross-frame overlap matter?)

| configuration | wall (median of steady reps) | speed-up |
|---|---|---|
| F4 baseline | 10.210 s | 2.218× |
| F4 + `torch.cuda.synchronize()` after **every** replay | 10.286 s | 2.202× |
| F4 + synchronise every 10 replays | 10.155 s | 2.230× |

Forcing a host/GPU rendezvous per frame changes nothing — the loop already serialises on the D2H token read.
The saving is therefore **inside** the frame, not across frames.

## Residual critical-path effects not measured

* prefill (one forward over the prompt) — inside the process wall, outside the per-frame marks;
* speech-tokenizer decode (one call per generation, GPU vocoder) — measured only as part of the residual;
* Python/GC noise and clock drift between the compared runs.
