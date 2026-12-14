# R3-07 — HIP Graph Optimization Transferability

**Experiment:** `QTT-GRAPH-1.2-R3` · **Measured basis:** R3-04 (benchmark), R3-05 (graph structure), R3-06 (attribution)
**Scope of the claims:** everything in §1–§3 is measured on this host for this model. §4–§7 are transferability
*inferences* from those measurements and are labelled as such. Nothing here is a measured result on another model.

---

## 1. The measured mechanism, in one ratio

| Quantity | Value | Source |
|---|---|---|
| GPU kernel nodes per generated frame | **8,205** kernels + 103 memcpy = 8,308 nodes | `kernel_sequence/graph_nodes_f4.json` (hipGraphGetNodes) |
| Kernel execution time per frame | **41.5 ms** | median duration of one graph replay (event pair) |
| ⇒ GPU work per kernel dispatch | **≈ 5.06 µs** | 41.5 ms / 8,205 |
| B1 wall per frame | **99.8 ms** | R3-04 steady state |
| ⇒ host-submission stall per kernel in B1 | **≈ 7.1 µs** | (99.8 − 41.5) ms / 8,205 |
| F4 wall per frame | **45.0 ms** | R3-04 steady state |

The whole acceleration is explained by the ratio of these two numbers: when the host needs ~7 µs to
submit a kernel that runs for ~5 µs, the GPU cannot be kept busy by a single-threaded submission path, and
the achievable speed-up is bounded by

```
              t_gpu_per_kernel + t_host_stall_per_kernel       5.06 + 7.1
  speed-up ≤  ------------------------------------------  =  -------------  =  2.40x
                       t_gpu_per_kernel                        5.06
```

Measured: **2.22×** (steady state). The 7 % gap to the bound is the residual per-frame host work that the graph
does not remove (token sampling, the D2H token readback, allocator bookkeeping).

## 2. What is a property of the HIP runtime, and what is a property of this model

| Mechanism | Class | Evidence |
|---|---|---|
| Removing per-dispatch host submission from the critical path | **generic HIP runtime property** | 8,205 dispatches per frame collapse into 1 graph launch; the GPU span drops from 96.7 ms to 40.9 ms per frame with identical kernels |
| Keeping the GPU's queue non-empty across a whole frame | **generic** | inter-frame gap 3.4 ms (F4) vs intra-frame stall 55 ms (B1) |
| Bit-exactness under replay | **generic** (graph re-executes the captured kernel sequence with the same memory) | 60/60 benchmark generations + 13/13 reference runs identical |
| Fixed-shape execution (bucket-sized static cache + device-built mask) | **model/implementation-specific** | F1 (no graph, same static shapes) already gains 1.15× |
| Predictor frame captured as one graph | **model-specific structure** | 16 nested decode steps per frame in `code_predictor`; capturing them alone (F2) gives 1.83× |
| Fused predictor + talker in ONE graph | **model-specific structure** | F4 = F2 + talker step in the same graph → 2.22× |
| No data-dependent control flow inside the captured region | **requirement** of HIP graphs | the token draw/stop test stays outside the graph by construction |

## 3. Where the win actually comes from (measured, see R3-06)

| Mode | GPU span / frame | Inter-frame gap | Wall / frame | Speed-up |
|---|---|---|---|---|
| B1 | 96.70 ms | 2.15 ms | 99.8 ms | 1.00× |
| F2 | 51.78 ms | 1.67 ms | 54.4 ms | 1.83× |
| F4 | **40.92 ms** | **3.39 ms** | **45.0 ms** | **2.22×** |

Kernel time does not change (41.5 ms in every mode, measured independently). What changes is how much of
each frame the GPU spends waiting for the host: **≈55 ms/frame in B1, ≈0 ms in F4**.

## 4. Break-even analysis (measured costs)

| Quantity | F2 (predictor graph) | F4 (fused graph) |
|---|---|---|
| One-time capture / instantiation cost | 209.4 / 199.5 / 199.9 ms | 528.7 / 544.4 / 528.2 ms |
| Steady-state saving vs its reference | 32.2 ms/frame (vs F1) | 54.8 ms/frame (vs B1) |
| **Break-even** | **≈ 6.4 frames** | **≈ 9.7 frames** |
| Break-even in audio time (12.5 Hz) | 0.51 s | 0.78 s |
| Observed first-generation penalty | +1.52 s | +1.56 s |

So a graph is worth capturing for any request longer than **about 10 frames (0.8 s of audio)**; Qwen3-TTS
requests in this study are 227 frames, i.e. 23× the break-even point, and even a 1-second utterance would
pay back within its own generation.

The first-generation penalty is larger than the capture cost because the capture's warm-up iterations and
the first-call kernel selection (MIOpen plans, hipRTC) also land there.

## 5. Transferability inference — the dispatch-density rule

Define `d = t_gpu_per_kernel / (t_gpu_per_kernel + t_host_stall_per_kernel)`. Under the measured numbers of this
host (host stall ≈ 7.1 µs per dispatch, which includes Python, the ATen dispatcher, HIP launch and the
allocator), the *ceiling* for graph acceleration of a host-bound workload is:

| GPU time per kernel | ceiling speed-up | expected class of workload |
|---|---|---|
| 1 µs | 8.1× | elementwise/normalisation chains, tiny GEMMs (this workload is at 5 µs) |
| 5 µs | 2.4× | **Qwen3-TTS F4 (measured 2.22×)** |
| 20 µs | 1.36× | small transformer layers, DiT blocks with small batches |
| 100 µs | 1.07× | large GEMM-dominated layers |
| 1 ms | 1.01× | prefill / large-batch compute — **not worth capturing** |

This rule is an *inference*, but it is calibrated on a measured pair (5.06 µs → 2.22×) and it makes a
falsifiable prediction for other workloads: the benefit collapses as kernels get longer, independent of the
model family.

## 6. Application to the workloads named in the mission

| Workload | Expected benefit | Reason | Status of the claim |
|---|---|---|---|
| **Qwen3-TTS** (this work) | **2.22×** measured | 8,205 dispatches/frame, 5 µs each | **measured** |
| Qwen-Image DiT | moderate to high | DiT blocks are GEMM+attention heavy but the batch is small and the per-step dispatch count is large (hundreds of kernels); the per-kernel GPU time is typically 20–200 µs → ceiling 1.05–1.35× | **inference** (not measured here) |
| YuE2 / autoregressive audio codecs | high | same structure as this model: a codec-token loop with many small kernels per frame and a nested sub-model | **inference** |
| LLM autoregressive decoding (vLLM/SGLang) | high, and already exploited | decode is the canonical small-kernel/high-dispatch regime; vLLM and SGLang already use CUDA/HIP graphs for decode batches — the win is exactly the one measured here | **inference from this measurement + public practice** |
| Prefill / long-context batch inference | low | kernels are large; the host is not the bottleneck | **inference** |
| Training | low–none | data-dependent shapes, dynamic control flow, capture-hostile | **inference** |

## 7. Conditions that must hold (and that this pack verified)

1. **Capture-safe execution**: no host synchronisation, no D2H readback, no allocation inside the captured
   region. This model satisfies it only after the static-cache/static-mask restructuring (F1) — i.e. the
   graph is the *second* optimisation, the static-shape restructuring is the first (1.15× by itself).
2. **Fixed shapes**: the cache bucket fixes K/V width; any request that needs a different bucket needs a new
   capture (measured: one capture per bucket, 0.53 s at bucket 512).
3. **Memory**: one fused graph costs +242 MB of allocated VRAM in this workload (4,598 → 4,840 MB peak), plus
   one MIOpen workspace per cached position in the exact-attention path (documented in the implementation
   notes). On a 24 GB card this is comfortable; on a 8–12 GB card the bucket choice becomes the binding
   constraint.
4. **Correctness discipline**: the graph replays the exact captured sequence, so any fallback must restore the
   RNG state (implemented and recorded in the runtime's `fallbacks` statistics) — otherwise a fallback changes
   the output.
5. **Platform**: the capture path used here is HIP on Windows/ROCm 7.14 with PyTorch 2.12. The mechanism is a
   HIP runtime property, but the *numbers* (7.1 µs host stall) are platform-specific; a Linux ROCm stack with a
   lower launch overhead would show a smaller ceiling.

## 8. What would make HIP graphs a bad idea

* kernels already long enough that the host is never the bottleneck (prefill, large batches);
* workloads with data-dependent shapes or control flow that would need a capture per shape;
* memory-constrained deployments where +0.24 GB of graph state or a larger static cache is unacceptable;
* very short generations (< 10 frames), where the capture cost dominates;
* applications that cannot tolerate the capture-time synchronisation stall (0.5 s here, once per bucket).

## 9. Verdict

| Gate | Verdict |
|---|---|
| G07 (transferability) | **COMPLETE as an analysis** — mechanisms separated into generic vs model-specific, break-even measured, a calibrated quantitative rule given |
| Other-model claims | **NONE measured** — all non-Qwen3-TTS entries are inferences and are labelled as such |
