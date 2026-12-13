# FINAL_REPORT.md — QTT-GRAPH-1.1-S

**Mission**: bit-exact ~3× acceleration of official PyTorch-native Qwen3-TTS inference on
Windows Native ROCm (RX 7900 XTX, gfx1100), mechanism = HIP Graph capture/replay only.
Date: 2026-12-13. Branch: `research/qtt-graph-1.1-bit-exact-native-pytorch`.
Baseline: PR #3 merge `7d26f05b` (research head `a3a5ffa6`), platform fingerprint re-verified
identical → all R1/QGC historical evidence admissible.

---

## A. 科研结论 (answers to mission §11-A)

**1. Qwen3-TTS PyTorch Native 推理能否实现约 3× 严格无损加速？**
能实现严格逐位无损加速；倍率在本轮最严格的预注册测量下为 **≈2.95×（主目标几何平均 2.9536×，未达 ≥3.00× 点估计）**。历史 121 记录混合进程数据集为 3.13×–3.40×（次要口径，其官方基线在 6 后端混载进程中偏慢）。正确性目标 100% 达成：正式矩阵 60/60 条 F4 记录 codec tokens 与原生 PCM 逐位一致、自然 EOS、零回退、官方基线跨 5 进程同 seed 哈希完全一致。结论表述纪律：可称 "approximately 3× / 约 3×"（须附本表），**不可**称 "statistically proven ≥3×"。

**2. F2、F3、F4、F5 的真实贡献？**
（全部逐位一致前提下，配对中位）F0 精简循环 ≈1.00×；**F1**（StaticCache+设备端 4D 掩码，无图，本轮新实现）1.17–1.21×；**F2** predictor 单图 2.19–2.21×（历史 2.25–2.40×），且长文本 2.047× 逐位一致；**F3** talker 单图 ≈1.17–1.19×（≈F1）；**F4** 融合单图 2.89–2.96×（本轮）/3.10–3.48×（历史口径）；**F5** 与 F4 性能等效（差 ≤0.06×），归类为调度策略而非新算法。

**3. HIP Graph 为什么有效？**
官方每帧 16 次模型前向、约 7700 个小 kernel，eager 下每 kernel host 提交约 5 µs；融合单图每帧只提交 1 次 replay（cpu_launch 4.1 ms vs 约 38 ms 的逐 kernel 提交）。图回放**不减少 GPU kernel 数量**（同一批 kernel 照常执行），消除的是 host 逐个提交的调度开销 — 这也是为什么 F1（相同计算、无图）只有 1.2× 而 F4 有约 2.9×：差额 2.55–2.60× 全部来自纯图收益。

**4. 是否保持官方 PyTorch 原生计算算子？**
是。图内捕获的就是官方模块的官方调用序列（含官方 SDPA MATH 注意力、官方 logits processors、官方 multinomial 采样顺序）；无任何自定义 kernel、无注意力替换（GQA 已拒绝）、无算子融合改写。F1↔F4 输出逐位一致直接证明计算未变、仅执行机制不同。

**5. 是否保持模型权重、BF16 精度与采样语义不变？**
是。模型快照与 SHA256 全程未动；BF16 未降；采样为 qwen-tts 0.1.1 checkpoint 默认（sampling_config_hash 96bfa050… 全程一致）；每请求 `torch.manual_seed(seed)`；RNG 流经图捕获/回退后与 eager 逐位一致（本轮新增无重置 seed 的流连续性证明）。

**6. 逐位无损证据覆盖哪些模型、输入和容量范围？**
模型：VoiceDesign 与 Base ICL（各 5 冷进程正式矩阵 + 消融）。输入：4 个预注册正式场景（seeds vd 101–104 / base 201–204）+ 消融 2×2 + 稳定性 100 请求（多 seed/描述/参数/A→B→A）。容量：端到端自然 EOS 逐位一致至 **kv≈900**（正式矩阵全覆盖）；固定长度探针扩展至 **kv=1952**（cap-2048 桶，1099/1099 帧一致）；增长路径 = 单桶路径（r5 L1，kv 878）；长 Voice Description（999/4000 字符）一致。超出 2048 一律显式回退官方（回退后仍逐位一致）。

**7. 长文本及回退是否保持逐位一致？**
回退：是 — 前置超限、中途增长超限、严格 L2 场景全部逐位一致（RNG 恢复 + 无重置 seed 流连续性 T3 证明）。长文本：**F4 图路径非逐位一致**（kv≈3300–3800，2470→2476 帧，归档 `REJECTED_FROM_BIT_EXACT_CLAIM`，Tier B）；**F2 predictor 图路径在同等长文本上逐位一致**（2470/2470 帧，304.80 s→148.91 s，2.047×）— 长文本精确加速选项，独立报告，不与 F4 混淆。

**8. 哪些方案经过验证必须排除？**
B0（官方默认 SDPA，平台无法运行 — 从不作对照）；B2（eager，0/10 一致，仅辅助参考）；GQA 广播注意力（非逐位一致 + 残留 K/V 状态污染，结构性拒绝）；超长文本 F4/F5（非逐位一致）；叠加 runtime（OPEN-1 偏离复现配置，结构性禁止）；greedy/beam/batch>1（未验证，一律官方路径）；fused rms_norm（1-ULP，历史已拒）。

## B. 最终正式性能表（本轮实测，预注册矩阵）

| Model | Workload | Official Time (B1) | F4 Time | Speedup | CI95 (paired) | Real-time Speed | Bit-exact |
|---|---|---:|---:|---:|---|---:|---|
| VoiceDesign | Short | 24.850 s | 8.260 s | **2.958×** | [2.9048, 3.0443] | 1.975× | **15/15** |
| VoiceDesign | Technical | 29.671 s | 9.894 s | **2.949×** | [2.9043, 2.9989] | 1.980× | **15/15** |
| Base ICL | Short | 25.638 s | 8.701 s | **2.922×** | [2.9008, 2.9357] | 1.972× | **15/15** |
| Base ICL | Technical | 62.423 s | 21.422 s | **2.895×** | [2.8435, 2.9204] | 1.957× | **15/15 收集 / 10 warm** |

补充热恢复进程 r0（标注性、非预注册）：vd_short 2.945×、vd_tech 2.954×（与主矩阵一致 → 无热效应，倍率稳健）。历史 121 记录混合进程口径：3.128/3.152/3.402/3.271（次要，附进程构成说明）。

**消融（vd，配对中位）**：F0 0.99–1.01× · F1 1.18–1.21× · F2 2.19–2.21× · F3 1.17–1.19× · F4 3.04–3.05×（消融进程）· F5 2.99–3.06×。base：F1 1.17–1.19×、F4 2.93–2.96×。长文本 F2：2.047×（逐位一致）。冷捕获 0.34–0.42 s/桶/进程（warmup 内，不入正式统计）；盈亏平衡 ≈8–10 帧；F4 图池 ≈976 MB（cap512，MIOpen 工作区为主，≈3.2 MB/缓存位）。

## C. Final Scientific Claim（中英文）

**中文**：在 Windows Native ROCm（AMD Radeon RX 7900 XTX, gfx1100, 24 GB）上，对 Qwen3-TTS
12Hz-1.7B（VoiceDesign 与 Base ICL 两种官方用法，官方权重、BF16、官方 PyTorch 算子与官方采样
语义完全不变），将以官方 SDPA-MATH 注意力执行的官方每帧计算序列整体捕获为 HIP Graph 并逐帧回放，
在预注册的 5 独立冷启动进程 × 3 种子 × 4 场景正式实验中，全部 60 条图路径记录的 codec tokens 与
原生 PCM 样本与可运行的官方 PyTorch 基线（SDPA MATH）**逐位一致**（自然 EOS、零回退、官方基线
跨进程同种子输出哈希一致），端到端生成加速的配对中位数为 **2.89×–2.96×（主场景几何平均 2.95×，
CI95 上界最高 3.04×）**，约 3×；历史混合进程数据集口径为 3.13×–3.40×。机制归因：StaticCache 与
设备端 4D 掩码贡献约 1.2×，其余 2.55× 来自 HIP Graph 回放对每帧约 7700 次小 kernel 的 host 提交
开销的消除（GPU kernel 数量不减少）。已验证逐位一致范围：端到端自然 EOS 至有效 KV≈900，固定长度
探针至 KV=1952，超出 2048 显式回退官方且回退后仍逐位一致；超长文本图路径（KV≈3300+）非逐位一致，
已被排除；GQA 注意力被拒绝。已知限制：结论限定于上述冻结平台指纹、模型快照、F01 输入资产、
checkpoint 默认采样、batch=1；图节点数在该 ROCm 栈上不可导出（debug_dump 失败，已记录）；倍率对
基线进程构成敏感（官方基线在轻进程中更快），本轮 2.95× 为最严格口径。

**English**: On Windows Native ROCm (AMD Radeon RX 7900 XTX, gfx1100, 24 GB), for Qwen3-TTS
12Hz-1.7B (both official usage modes — VoiceDesign and Base ICL — with official weights, BF16,
official PyTorch operators and official sampling semantics unchanged), capturing the official
per-frame computation (official SDPA-MATH attention) into a HIP Graph and replaying it once per
frame yields codec tokens and native PCM samples **bit-identical** to the runnable official
PyTorch baseline (SDPA MATH) in a preregistered formal experiment (5 independent cold-start
processes × 3 seeds × 4 scenarios): all 60 graph-path records bit-exact, natural EOS, zero
fallbacks, and the official baseline itself deterministic across processes per seed. End-to-end
paired-median speedup is **2.89×–2.96× (geometric mean of the primary scenarios 2.95×; best
CI95 upper bound 3.04×)** — approximately 3×; the historical mixed-process dataset reads
3.13×–3.40×. Mechanism: StaticCache + device-side 4D masking contribute ≈1.2×; the remaining
≈2.55× comes from HIP-Graph replay eliminating per-kernel host submission overhead (~7,700
small kernels per frame; the GPU kernel count is unchanged). Verified bit-exact range: natural-EOS
e2e to effective KV≈900, fixed-length probes to KV=1952, explicit bit-exact fallback beyond 2048;
the long-form graph path (KV≈3300+) is non-bit-exact and excluded; GQA attention rejected.
Known limitations: frozen platform fingerprint, model snapshots, F01 input assets, checkpoint-default
sampling, batch=1; graph node counts not exportable on this ROCm stack (debug_dump failure recorded);
the ratio is sensitive to baseline process composition (the official baseline measures faster in
lean processes) — 2.95× is the strictest reading.

## D. Research Delivery

- **GitHub PR**: Draft PR from `research/qtt-graph-1.1-bit-exact-native-pytorch` (URL recorded
  in MISSION_STATE after publication; git transport blocked → published via GitHub REST API,
  `scripts/push_via_api_11S.py`, dry-run first).
- **精确 Commit**: recorded in MISSION_STATE.json at publication time.
- **最终科研报告**: this file + ABLATION_REPORT / EXACT_CAPACITY_BOUNDARY /
  RNG_CACHE_FALLBACK_CORRECTNESS / FORMAL_HEAD_TO_HEAD_REPORT / STATISTICAL_AND_MECHANISM_REPORT
  / CORRECTIONS / EXPERIMENT_PROTOCOL / EXPERIMENT_LEDGER.jsonl / REPRODUCE.md / SHA256SUMS.
- **原始证据索引**: `evidence/` (qts01/qts02/qts03/qts04/qts06 JSON+logs),
  `benchmark/formal_11S_summary.json`, `research/QTT-GRAPH-1.0/benchmark/h2h_*_q[0-4]/r0.json`
  (raw formal records), plus adopted R1/QGC evidence under `research/QTT-GRAPH-1.0/evidence/`
  and `research/QTT-GRAPH-1.1/evidence/`.
- **未解问题及影响范围**: OPEN-1 root cause (stacked-runtimes deviation) unresolved but
  structurally guarded and all production-reachable orders counter-proven exact; OPEN-2 GQA
  root cause unresolved, path rejected/unreachable; F4 exact/divergent boundary somewhere in
  KV (1952, 3300); graph node counts unavailable on this stack. None blocks the claims above.
- **封存条件**: 满足 — 可复现（REPRODUCE.md 全部命令经实跑验证）、可审查（append-only 账本 +
  原始记录 + 预注册哈希）、统计可辩护（配对 + 过程聚类 CI、单样本 N/A、诚实报告 2.95× 未达 3.00）。
