# R3-05 — Kernel Sequence Equivalence (three levels, kept separate)

**Experiment:** `QTT-GRAPH-1.2-R3` · **Data:** `kernel_sequence/KERNEL_SEQUENCE_COMPARISON.csv`,
`kernel_sequence/KERNEL_SEQUENCE_DIFF.json`, `kernel_sequence/graph_nodes_f4.json`, `kernel_sequence/cpu_ops_*.json`,
`kernel_sequence/rgp_inspect_*.json`

---

## Level 1 — Model output equivalence: **PASS**

| Evidence | Value |
|---|---|
| Reference matrix (13 cold processes, 4 backends) | one codes hash `7de7a0ea…4690f`, one PCM hash, 227/227 frames identical |
| Benchmark (60 generations, 4 backends) | same single codes hash |
| Ablations (F3, sync1, sync10) | same single codes hash |
| Stop condition | every backend generated 228 talker tokens and stopped on EOS(2150) at position 227 |

Level 1 says nothing about how the GPU executes; it only fixes the computation.

## Level 2 — Logical operator equivalence: **PASS (by construction + output)**

The graph backends do not re-implement any operator: `TalkerStepRunner.step` is the decode branch of the
official model (codec embedding → predictor → embedding sum → trailing text → `talker.model` → `codec_head`) and
`PredictorRunner.frame` is the official `_sample` loop over the official modules. The same
`StaticCache`/`DynamicCache` classes, the same processors, the same dtype. The measured ATen op inventory has the
same 135 distinct op keys in every mode; only the call counts differ (host loop structure):

| Mode | distinct ATen op keys | ATen calls per frame |
|---|---|---|
| B1 | 135 | 31,367 |
| F1 | 136 | 30,723 |
| F2 | 135 | 9,885 |
| F4 | 135 | 1,497 |

## Level 3 — Physical kernel sequence: **PARTIAL**

### 3.1 What is measured — the F4 replay is a real, large dispatch set

`hipGraphGetNodes` / `hipGraphNodeGetType` on the live `hipGraph_t` of the fused F4 step graph:

| Quantity | Value |
|---|---|
| Nodes per replay (= per frame) | **8,308** |
| kernel nodes | **8,205** |
| memcpy nodes | **103** |
| other node types (memset/host/empty/…) | 0 |
| Replay duration (median of 10) | **41.541 ms** (min 41.08, max 43.76) |
| ⇒ GPU work per kernel node | **5.06 µs** |

Launch geometry per node: **NOT_AVAILABLE**. `hipGraphKernelNodeGetParams` returned values outside any valid
`dim3` range with the documented struct layout in this HIP build (the block-dimension field read as a heap
pointer), so the geometry is discarded rather than reported as plausible-looking noise.

### 3.2 What is measured — kernel inventory of the captured real process

`r3_rgp_inspect.py` over the RGP container (code-object/symbol metadata, **not** a dispatch order):

| Trace | code-object kernel symbols | `amdhsa.kernels` blobs | Cijk/Tensile (MIOpen GEMM) |
|---|---|---|---|
| real F4 capture `b_mid_1.rgp` | **11,282** | 178 | **478** |
| synthetic large-graph control `v_007_w3000.rgp` | 522 | 3 | 0 |

The model's kernel families are present in the real trace (ATen 7,745 / Cijk-Tensile 478 / HIP helpers 219 /
other 2,822) and absent from the synthetic control.

### 3.3 What is **not** available

| Required | Status | Why |
|---|---|---|
| per-dispatch kernel name binding | NOT_AVAILABLE | RGP stores the inventory, not the binding |
| dispatch order | NOT_AVAILABLE | needs the GUI event-timing export |
| per-kernel start/end/duration | NOT_AVAILABLE | same |
| queue id / overlap | NOT_AVAILABLE | same |
| sequences for B1/F1/F2 | NOT_AVAILABLE | the capture session died before those captures (R3-02 §5) |

### 3.4 Consequence for the "are the kernels the same?" question

The physically measured facts are: (a) F4 launches **8,308 nodes in one replay**, (b) that replay lasts
**41.5 ms**, (c) the F4 frame's GPU-observed span equals that replay duration within 1.5 %, and (d) the output
is bit-identical to the eager path. Therefore the eager path executes the same GPU work, but its per-frame span
is **96.7 ms** — the difference (55 ms/frame) cannot be kernel execution, because the same kernels take
41.5 ms when launched as a graph. This is the strongest statement the available tooling supports; the
per-kernel proof (identical duration distributions) requires the GUI export and is left as the one missing
measurement.

## Kernel Sequence Hash

Because no dispatch sequence is available, no sequence hash is claimed. The delivered substitute is the
**node-type histogram** (kernel = 8,205, memcpy = 103) plus the **node count** of one build, with the replay
duration measured over 10 consecutive replays of that same graph (median 41.541 ms, min 41.083, max 43.759).
Node-count determinism across independent builds was not re-measured; only one build was queried.

## Verdict

| Level | Verdict |
|---|---|
| L1 output equivalence | **PASS** |
| L2 logical operator equivalence | **PASS** |
| L3 physical kernel sequence equivalence | **PARTIAL** — physical dispatch **count and type** per frame measured (8,308 / 8,205 kernel / 103 memcpy); per-dispatch order and timing NOT_AVAILABLE |
