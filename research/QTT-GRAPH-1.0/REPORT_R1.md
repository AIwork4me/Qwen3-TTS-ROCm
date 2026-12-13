# QTT-GRAPH-1.0-R1 最终报告 — 证据恢复、混合图加速与科学闭环

> **修订 2（2026-12-13，QTT-GRAPH-1.1 / QGC02）**：本报告已按 QGC01 资格门禁通过的 121 条正式记录重算并修订——
> B1/B2 标签错误、Base ICL 帧数口径（含参考音重建帧）、3.20×/3.26× 矛盾、337 ms 捕获成本泛化、盲听对数（44 对）。
> 逐项修订记录与最终口径见 `reports/QTT-GRAPH-1.1/SCIENTIFIC_CORRECTION_REPORT.md`；重算统计见
> `benchmark/h2h_summary_v2.json/.md`。修订前的原文保留在 git 历史。

> 目标：弄清 Qwen3-TTS 1.7B 在 **Windows Native ROCm + RX 7900 XTX（gfx1100，24 GB）** 上，在**不损失质量**的前提下能加速多少，
> 以及哪种优化最值得交付给 ROCm Visual Lab。
> 环境：torch `2.12.0+rocm7.14.1` / HIP `7.14.60850` / transformers `4.57.3` / qwen-tts `0.1.1` / Python 3.12.16，bf16，模型权重、精度、采样配置全程未改。
> 本文所有数字均来自本机实测；每条结论后括号内是证据文件（相对 `research/QTT-GRAPH-1.0/`）。

## 0. 实测结论速览

- **官方默认配置（B0，`attn_implementation="sdpa"`）在这台机器上根本跑不起来**：flash 与 mem-efficient 两个融合 SDPA 后端在 plain eager 下就失败（各 0/45 用例）。这是平台问题，不是测试脚本问题。能跑的官方基线只有 B1（关闭融合后端 → MATH）和 B2（transformers eager）。〔`evidence/r1/sdpa_eager_diag.json`、`evidence/r2/B0_default_sdpa_FAIL.log`〕
- **B0 平台失败 + 小算子调度是瓶颈**：官方路径每帧 16 次模型前向、约 7700 个小 kernel，eager 下每个 kernel 的 host 开销约 5 µs，B1 约 110 ms/帧，predictor 的嵌套 HF generate 占 76–80%。〔`evidence/r2/probe_sdpa_math.json`、`evidence/r3/kernel_cost.json`〕
- **图加速做到逐位一致**：把官方算子按官方 HF `_sample` 的顺序原样捕获进 HIP Graph（predictor 15 步单图、talker 解码步单图、二者融合单图），同 seed 下 **codec tokens 与 PCM 与官方完全相同**，且全新/复用 runtime、换请求后重置均保持一致。〔`evidence/r3/verify_sdpa_math.json`、`evidence/r3/frames_diag.json`、`evidence/r3/determinism_diag.json`〕
- **F4 融合单图：约 3.1× 加速**（vd 配对中位 3.128/3.152；中位数比 3.26/3.10；Base ICL 配对 3.402/3.271），冷启动每进程每桶捕获约 0.2–0.4 s（见 v2 捕获成本表），同 seed 逐位一致。〔`benchmark/h2h_summary_v2.md`〕
- **超长文本（197.6 s 音频，kv≈3300–3800）**：官方 306.96 s → 融合图 114.724 s（2.676×，1.7266× 实时；**单样本研究值，不设 CI、不作逐位无损宣传**），且**非逐位一致**（官方 2470 帧 vs 图 2476 帧：大 kv 下桶宽与精确长度的 MATH SDPA 归约顺序不同，ULP 差异累积）→ Tier B / 待人工听审。严格无损模式默认 exact_max_cap=2048（超过即显式回退官方路径）；逐位一致的长文本证据见 L1（511 帧，官方 62.6 s → 图 21.3 s）。
- **F2 仅 predictor 图：约 2.25× 加速**（vd 配对 2.248/2.264，54.3–54.5 ms/生成帧），显存占用与官方几乎相同——显存受限时的安全选项。
- **F5 混合：约 3.13× 加速**（vd 配对 3.127/3.154），按请求长度决定是否支付捕获成本。
- 同 seed 下各图后端的 codec tokens 与 PCM 与官方**逐位相同**——加速不来自音频变短。
- 没有可用的人声听审、也没有 ASR/说话人评估器：非精确方案（B2、GQA 注意力）**不被判为质量通过**。

## 13.1 性能表（真实音频，正式基准；修订 2 重算）

| 模型 | 场景 | 后端 | n | 生成时间 s（中位 [95% CI]）| 音频 s | 生成帧 | ms/生成帧 | 实时倍率 | 加速 vs B1（配对中位 [CI95]；中位数比）| 峰值显存 GB（分配/保留）| 质量 Tier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | base_short | B1 官方 (sdpa+MATH) | 4 | 29.994 [26.614, 32.174] | 17.6 | 220 | 133.68 | 0.5997× | —（参考） | 5.7 / 6.7 | Tier S（同 seed tokens+PCM 跨进程逐位一致，QGC01 核验）（bit-exact 参考） |
| base | base_short | B2 官方 (transformers eager) | 2 | 39.463 [39.219, 39.707] | 18.68 | 233 | 169.01 | 0.4733× | 0.796 [0.782, 0.8103]；0.76 | 5.7 / 6.7 | 非精确（不同注意力算子序列），PENDING_HUMAN_REVIEW（bit-exact 0/2） |
| base | base_short | F2 predictor 图 (H1) | 4 | 12.249 [11.582, 12.922] | 17.6 | 220 | 55.7 | 1.4364× | 2.399 [2.2562, 2.6481]；2.449 | 5.7 / 6.3 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 4/4） |
| base | base_short | F4 融合单图 (H3) | 4 | 8.63 [8.216, 9.043] | 17.6 | 220 | 39.23 | 2.0395× | 3.402 [3.2393, 3.728]；3.476 | 5.7 / 6.3 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 4/4） |
| base | base_short | F5 混合 (H4) | 4 | 8.825 [8.559, 9.051] | 17.6 | 220 | 40.05 | 1.9979× | 3.397 [3.1095, 3.5663]；3.399 | 5.7 / 6.3 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 4/4） |
| base | base_tech | B1 官方 (sdpa+MATH) | 4 | 68.28 [65.642, 71.126] | 41.96 | 524 | 130.21 | 0.6145× | —（参考） | 5.8 / 6.6 | Tier S（同 seed tokens+PCM 跨进程逐位一致，QGC01 核验）（bit-exact 参考） |
| base | base_tech | B2 官方 (transformers eager) | 2 | 82.399 [80.601, 84.197] | 41.56 | 519 | 158.6 | 0.5045× | 0.846 [0.8448, 0.8463]；0.829 | 5.8 / 6.6 | 非精确（不同注意力算子序列），PENDING_HUMAN_REVIEW（bit-exact 0/2） |
| base | base_tech | F2 predictor 图 (H1) | 4 | 29.25 [28.407, 30.414] | 41.96 | 524 | 55.77 | 1.4345× | 2.325 [2.3102, 2.359]；2.334 | 5.8 / 6.7 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 4/4） |
| base | base_tech | F4 融合单图 (H3) | 4 | 20.947 [20.361, 21.465] | 41.96 | 524 | 39.93 | 2.0035× | 3.271 [3.1843, 3.3349]；3.26 | 5.8 / 6.7 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 4/4） |
| base | base_tech | F5 混合 (H4) | 4 | 20.943 [20.346, 21.451] | 41.96 | 524 | 39.92 | 2.0039× | 3.271 [3.188, 3.3362]；3.26 | 5.8 / 6.7 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 4/4） |
| voice-design | vd_long | B1 官方 (sdpa+MATH) | 1 | 306.96 | 197.6 | 2470 | 124.28 | 0.6437× | —（参考） | 5.7 / 6.1 | Tier S（同 seed tokens+PCM 跨进程逐位一致，QGC01 核验）（bit-exact 参考） |
| voice-design | vd_long | F4 融合单图 (H3) | 1 | 114.724 | 198.08 | 2476 | 46.33 | 1.7266× | 2.676（单样本研究值）；2.676 | 6.0 / 7.1 | 非精确（Tier B 长文本边界），PENDING_HUMAN_REVIEW（bit-exact 0/1） |
| voice-design | vd_long | F5 混合 (H4) | 1 | 112.212 | 198.08 | 2476 | 45.32 | 1.7652× | 2.736（单样本研究值）；2.736 | 7.1 / 8.4 | 非精确（Tier B 长文本边界），PENDING_HUMAN_REVIEW（bit-exact 0/1） |
| voice-design | vd_short | B1 官方 (sdpa+MATH) | 8 | 25.971 [24.007, 26.568] | 16.08 | 201 | 121.27 | 0.6597× | —（参考） | 5.5 / 5.8 | Tier S（同 seed tokens+PCM 跨进程逐位一致，QGC01 核验）（bit-exact 参考） |
| voice-design | vd_short | B2 官方 (transformers eager) | 3 | 35.228 [31.374, 37.663] | 16.48 | 206 | 170.42 | 0.4694× | 0.738 [0.6494, 0.8468]；0.737 | 5.5 / 5.8 | 非精确（不同注意力算子序列），PENDING_HUMAN_REVIEW（bit-exact 0/3） |
| voice-design | vd_short | 对照：精简循环(无图) | 6 | 24.075 [23.4145, 25.9975] | 16.08 | 201 | 119.8 | 0.6678× | 1.011 [1.002, 1.1424]；1.079 | 5.1 / 5.6 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_short | F2 predictor 图 (H1) | 6 | 10.96 [10.745, 11.973] | 16.08 | 201 | 54.52 | 1.4673× | 2.248 [2.1847, 2.4489]；2.37 | 5.1 / 5.6 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_short | F3 talker 步图 (H2) | 6 | 21.197 [20.2775, 22.6125] | 16.08 | 201 | 103.75 | 0.7713× | 1.167 [1.1341, 1.319]；1.225 | 5.1 / 5.6 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_short | F4 融合单图 (H3) | 6 | 7.966 [7.748, 8.569] | 16.08 | 201 | 39.42 | 2.0299× | 3.128 [3.0534, 3.3575]；3.26 | 5.1 / 5.6 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_short | F5 混合 (H4) | 6 | 7.973 [7.7485, 8.8765] | 16.08 | 201 | 39.96 | 2.0018× | 3.127 [2.948, 3.3544]；3.257 | 5.2 / 5.6 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_tech | B1 官方 (sdpa+MATH) | 8 | 29.568 [28.437, 32.677] | 19.6 | 245 | 121.87 | 0.6565× | —（参考） | 5.7 / 6.1 | Tier S（同 seed tokens+PCM 跨进程逐位一致，QGC01 核验）（bit-exact 参考） |
| voice-design | vd_tech | B2 官方 (transformers eager) | 3 | 38.163 [37.256, 42.182] | 17.92 | 224 | 170.12 | 0.4703× | 0.782 [0.6742, 0.7862]；0.775 | 5.7 / 6.1 | 非精确（不同注意力算子序列），PENDING_HUMAN_REVIEW（bit-exact 0/3） |
| voice-design | vd_tech | 对照：精简循环(无图) | 6 | 29.392 [28.341, 29.6405] | 19.6 | 245 | 120.22 | 0.6654× | 1.007 [0.9982, 1.1413]；1.006 | 5.2 / 5.8 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_tech | F2 predictor 图 (H1) | 6 | 13.284 [13.017, 13.387] | 19.6 | 245 | 54.31 | 1.4729× | 2.264 [2.1909, 2.4692]；2.226 | 5.2 / 5.8 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_tech | F3 talker 步图 (H2) | 6 | 25.039 [24.456, 26.035] | 19.6 | 245 | 103.62 | 0.7724× | 1.154 [1.1456, 1.3445]；1.181 | 5.2 / 5.8 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_tech | F4 融合单图 (H3) | 6 | 9.536 [9.385, 9.7625] | 19.6 | 245 | 39.34 | 2.0337× | 3.152 [3.0229, 3.4061]；3.101 | 5.2 / 5.8 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |
| voice-design | vd_tech | F5 混合 (H4) | 6 | 9.515 [9.3775, 9.769] | 19.6 | 245 | 39.32 | 2.0347× | 3.154 [3.0234, 3.4106]；3.107 | 5.2 / 5.8 | Tier S（同 seed tokens+PCM 逐位一致）（bit-exact 6/6） |

表注（修订 2 口径）：
- **B0（官方默认 sdpa）= PLATFORM_FAILURE**，没有数据；不虚构。
- **B2（transformers eager）**是独立官方对照（0.74–0.85× B1，非逐位一致）；**B1（sdpa+MATH）是可运行正式基线**。
- **FB（最佳非图回退）= B1**。`lean_eager`（官方前向 + 精简采样循环，无图）仅作对照行，证明逐位一致不是图带来的巧合。
- **F1（仅 StaticCache、无图）未实现、未测量**，不列出。
- **帧数口径**：Base ICL 的记录帧数含参考音重建帧（≈217 帧）；本表 ms/帧一律按**生成帧**（音频换算）计（R1 原表用混合分母，低估约 2×；加速倍率不受影响）。
- 加速主口径 = **配对中位**（同 模型/场景/seed/进程 的 B1/候选配对），CI95 = 配对自助；分号后为中位数比（R1 口径）。**vd_long 为单样本研究值，无 CI，不作逐位无损宣传**。
- 捕获成本（每进程每桶约 0.2–0.4 s，逐事件列出）见 `benchmark/h2h_summary_v2.md`；完整统计与样本数见 `benchmark/h2h_summary_v2.json`。

## 13.2 最有效的三种方案

**1. F4 融合单图（推荐默认）**
- 原理：每帧一次 HIP Graph replay：官方 predictor 15 步 + 官方 talker 步（StaticCache + 设备端 4D 掩码）整体捕获，消除每帧 ~7700 次 kernel 启动
- 单项收益：图内每生成帧 39.3–39.4 ms vs B1 官方 121.3–133.7 ms（vd / Base，生成帧口径）
- 端到端收益：端到端约 3.1×（vd 配对中位 3.128/3.152；Base 3.402/3.271，见 13.1）
- 质量证据：同 seed tokens+PCM 逐位一致（Tier S 候选）
- 产品就绪：qtt.select backend='rocm_graph'；显存 +~1 GB（cap 512 桶）

**2. F2 predictor 单图**
- 原理：仅捕获嵌套 HF generate 的 15 步循环（占官方帧时间的 ~76–80%），talker 保持官方 eager
- 单项收益：predictor 图内 28.5 ms/帧 vs 官方 HF 91.6 ms（L1 固定轨迹口径）
- 端到端收益：端到端约 2.25×（vd 配对 2.248/2.264；Base 2.399/2.325）
- 质量证据：同 seed 逐位一致（Tier S 候选）
- 产品就绪：backend='hybrid'（短请求路径）或独立使用；显存几乎不增加

**3. F5 混合（hybrid）**
- 原理：按请求预期帧数决定：≥盈亏平衡帧数才捕获融合图，否则只 replay predictor 图；容量超限显式回退官方
- 单项收益：—
- 端到端收益：端到端约 3.13×（vd 配对 3.127/3.154），且短请求不付捕获成本
- 质量证据：两种模式切换后同 seed 仍逐位一致（S6）
- 产品就绪：backend='hybrid_graph'；自动模式的安全选择

**4. B3 参考音 prompt 复用（Base ICL）**
- 原理：create_voice_clone_prompt 每条参考音只编码一次，进程内所有请求复用（官方 API 允许）
- 单项收益：参考音编码 12.4 s/次 → 0（复用后）
- 端到端收益：首次请求省 ~几十秒量级，后续请求不变
- 质量证据：不改变逐位一致性（同一 prompt 对象）
- 产品就绪：已是 bench 的默认策略；产品侧同样适用



## 13.3 关键平台发现

### A. 确认的 Windows ROCm 平台限制（有实测证据）

| # | 发现 | 证据 |
|---|---|---|
| A1 | 融合 SDPA 后端不可用：flash `hipErrorInvalidValue`，mem-efficient `No available kernel`，plain eager 即失败（0/45）；MATH 45/45。因此官方 loader 默认的 sdpa 配置无法运行官方模型，speech tokenizer（内部也用 SDPA）同样受影响。 | `evidence/r1/sdpa_eager_diag.json`、`evidence/r2/B0_default_sdpa_FAIL.log` |
| A2 | 没有任何算子融合路径：`triton` 模块不存在、`has_triton()` 为 False、PATH 上无 C++/HIP 编译器 → Inductor 无法为 GPU 生成 kernel。 | `evidence/r1/toolchain_probe.json` |
| A3 | 瓶颈是 kernel 数量 × 启动间隔，不是算力：每帧约 5500（predictor）+ 2200（talker）个小 kernel；eager 约 5.1 µs/算子，图内约 3.0 µs/节点；权重带宽下 1.7B bf16 每帧理论只需几毫秒。 | `evidence/r3/kernel_cost.json` |
| A4 | 图池显存：官方注意力（MATH SDPA）在图内每次 GEMM 调用各占一个 MIOpen workspace，约 3.2 MB / 缓存位置（cap 512 → 0.98 GB，cap 4096 → 6.1 GB，含 predictor 图池）。 | `evidence/r3/verify_sdpa_math.json` T6/T9 |
| A5 | 在 HIP Graph 工作之后，进程退出时 ROCm 运行时的 DLL 卸载可能挂起数分钟；`os._exit` 也不够，需要 TerminateProcess（`qtt.hard_exit`）。 | `EXPERIMENT_LEDGER.jsonl` R2-PROBE-001、`qtt/__init__.py` |
| A6 | MIOpen find 模式偶发 `Invalid elapsed time detected in EvaluateInvokers` 警告，不致命。 | `evidence/r3/*.log` |

**MATH SDPA 的代价到底多大？** 图内每帧：注意力约 4.3 ms（kv≤512）到 10.2 ms（kv=4096），占融合帧 38.6 ms 的 11%→47.5 ms 的 22%；
而 RMSNorm 约 6.7 ms、RoPE 约 5.3 ms、各类 Linear 约 8.4 ms。常规桶（≤1024）下 MATH SDPA **不是**主要瓶颈，
所以 R9（图兼容的替代注意力）的触发条件不成立。〔`evidence/r3/kernel_cost.json`、T9〕

### B. 被证伪的“平台问题”——其实是测试脚本错误

| 上一会话结论 | 真实原因 | 复测结果 |
|---|---|---|
| G05 RoPE/Embedding 图内 FAIL_NOJSON | 测试脚本把 1024 宽张量 reshape 成 `[1,16,1,128]` | 真实模型上逐位一致（T2 465/465 步） |
| G07 完整 predictor 图 FAIL_NOJSON | 测试脚本投影维度写错 | 真实权重端到端逐位一致（T8） |
| G06 图内采样 FAIL | 检验用近确定分布（只有 2 种结果）且自由度算错 | `torch.multinomial` 正确；图内抽样与 eager 逐个相同 |
| G10 图 RNG FAIL | “重叠窗口”指标算在了 eager 参考自身上 | eager 随机流不被 capture 扰动，同 seed 可复现 |

〔`evidence/qg02/qg02_matrix_r1.json`〕

### C. 模型库兼容性问题（有局部、可撤销的解法）

| # | 问题 | 解法（不改安装目录） |
|---|---|---|
| C1 | transformers 4.57.3 `masking_utils.eager_mask` 在 capture 内执行 `torch.tensor(0.0, device=cuda)`（H2D）→ 无法捕获。这是上一会话 G08 失败的真正原因。 | 传入已在设备上算好的 4D 加性掩码；transformers 对 4D 掩码原样透传。**不需要展开层循环**，且分桶容量下仍逐位一致。 |
| C2 | `StaticCache` 的层是惰性分配的（首次 `update()` 才分配）。 | 绑定请求前调用 `cache.early_initialization(...)`。 |
| C3 | qwen-tts 顶层 `generate` 约定每步 `hidden_states=(层元组, codec_ids)`，其中 codec_ids 必须是 `[B,16]`、`hid[0][-1]` 必须是 3 维。 | 图步骤按官方形状返回。 |
| C4 | 官方默认 `max_new_tokens=2048`（不是 8192）；HF 的 `max_length` 把初始 token 也计入。 | hybrid 的帧数估计按 `max_length − 1`。 |

### D. 未验证或推测（不得当作结论）

- **gfx1151** 与 Linux ROCm：未测。gfx1100 的结果不能当作 gfx1151 的 PASS（复验步骤见 `DELIVERABLES_R1.md` 第 5 节）。
- **OPEN-1**：先捕获 predictor 单图、再捕获 talker 步图之后，predictor 单图的 replay 抽样与 eager 不同（双图组合不逐位一致）；算子级微测试无法复现。运行时用设计规避（predictor 单图只在步图之后惰性捕获）。〔`evidence/r3/twograph_diag.json`、`rng_order_diag.json`〕
- **超长文本偏离**（已定性、已设防）：kv≳2048 时桶宽缓存与精确长度的注意力归约顺序不同，图路径与官方在超长生成上分叉（vd_long：2470→2476 帧，音频 +0.48 s）；默认 `exact_max_cap=2048` 使更长的请求显式回退官方。〔`benchmark/h2h_*.json` vd_long、`qtt/core.py`〕
- **OPEN-2**：GQA 广播注意力（不展开 16 头 K/V）的融合图输出依赖上一请求残留在桶里的 K/V；隐藏行里没有 inf/NaN，孤立微测试对有限垃圾行精确免疫，根因未定位。该注意力**未合格、默认不启用**。〔`evidence/r3/state_diag.json`、`cache_inspect.json`、`mask_leak.json`〕
- 上游 faster-qwen3-tts（冻结提交 `b35fdc7d…`）未安装、未实测（依赖栈冲突）。
- transformers **eager** 注意力下的图运行时未验证（图运行时只对 sdpa+MATH 合格）。
- 超过 4096 的缓存容量、超过 8192 token 的 prompt：只验证了“容量超限 → 显式回退”，没有用真实超长请求演练。
- 人工听审未完成；CER/WER、说话人相似度没有评估器。

## 13.4 推荐的产品后端

**`auto` → `rocm_graph`（F4：每帧一张融合图），官方路径作为始终可用的回退。**

| 后端 | 用途 | 依据 |
|---|---|---|
| `rocm_graph` | 默认。已验证平台上最快的**逐位一致**后端。 | 13.1 表 |
| `hybrid_graph` | 显存吃紧或极短请求多的部署：超过盈亏平衡帧数才付捕获成本，否则只 replay predictor 图。 | T9 捕获成本、S6 模式切换逐位一致 |
| `official` | 一键回滚；也是未验证平台上 `auto` 的选择。 | — |

启用方式与回滚见 `DELIVERABLES_R1.md` 第 2–3 节：**无需安装、无需改环境**，纯 Python，实例级拦截，无全局补丁。
`auto` 只在平台指纹与已验证指纹完全一致时才选择图后端。

## 13.5 真实音频与盲听页

- 正式基准的全部 WAV（每场景 × 每后端 × 每 seed，未入 git，`.gitignore` 排除 `*.wav`）：`artifacts/QTT-GRAPH-1.0/h2h/<model>/<attn>/<tag>/`
- ENGINEERING_TEST_ONLY 参考音（Base ICL 用）：`artifacts/QTT-GRAPH-1.0/reference/ref_engineering_test_only.wav` + manifest（**未被批准为正式 F01 资产**）
- 盲听页（本机打开，答案需点击显示）：`artifacts/QTT-GRAPH-1.0/listening/ab.html`

示例：
- `artifacts/QTT-GRAPH-1.0/h2h/base/eager/p0/base_short_official_rep0_seed201.wav`
- `artifacts/QTT-GRAPH-1.0/h2h/base/eager/p0/base_short_official_rep1_seed202.wav`
- `artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_full_graph_rep0_seed201.wav`
- `artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_full_graph_rep1_seed202.wav`
- `artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_hybrid_rep0_seed201.wav`
- `artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_hybrid_rep1_seed202.wav`
- `artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_official_rep0_seed201.wav`
- `artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_official_rep1_seed202.wav`

## 13.6 剩余状态（不打包 PASS）

| 项目 | 状态 |
|---|---|
| R0 证据恢复与完整性 | 完成：审计全部通过；仅删除 2 个确认损坏的临时补丁（`2 :=` 的唯一出处）；恢复检查点 `23a8cd3` |
| R1 平台定性 / QG02 闭环 | 完成：G01–G12 全部基于真实模型重新判定，见 `evidence/qg02/qg02_matrix_r1.json` |
| R2 基线 | 完成：B0 = PLATFORM_FAILURE；B1/B2 正式数据见 13.1 |
| R3 Predictor Graph | 完成：逐位一致 |
| R4 Talker Graph / Hybrid | 完成（精确注意力）；GQA 注意力未合格；OPEN-1 未定位 |
| R5 采样 / RNG | 完成：同 seed 复现、换 seed 多样、换音色响应、改参数生效、无重复窗口、hybrid 模式切换后仍精确 |
| R6 长文本 / 分桶 | 完成：增长路径 == 单桶路径 == 官方；容量超限显式回退并保留完整音频 |
| R7 质量门禁 | L1/L2 完成（逐位一致即 Tier S）；L3 只有客观声学指标，**CER/WER 与说话人相似度无评估器**；**L4 人工听审未完成** |
| R8 Head-to-Head | 完成（本机 gfx1100）；F1 未实现 |
| R9 | 未触发（MATH SDPA 不是主要瓶颈） |
| R10 交付 | 完成：选择器、兼容矩阵、报告、音频、盲听页、根因、安装/回滚、集成代码、gfx1151 指南；分支与 Draft PR 见提交记录，**未合并 main** |

## 附录 A — 公平性与方法

- 正式计时是**未插桩的官方调用**（`generate_voice_design` / `generate_voice_clone`）的墙钟时间；唯一的观察者是 `speech_tokenizer.decode` 的透传包装（每次生成 1 次），用来保留 codec tokens 做哈希。没有逐层/逐算子同步。Profiling（`probe_*`、`kernel_cost`、`graph_cost`）与正式基准是分开的运行。
- 同一进程内按 rep → 场景 → 后端**交错**执行，p0 / p1 是两个独立进程；所有样本合并统计（中位数、P95、4000 次自助法 95% CI）。
- 同 seed 下图后端与 B1 的 codec tokens、PCM 完全相同，因此加速不是靠“音频更短”得来的；表中同时给出音频时长与 ms/帧。
- Base ICL 的参考音由官方路径生成，标记 **ENGINEERING_TEST_ONLY**，未被批准为正式 F01 资产；所有后端共用同一条参考音和同一个已编码的 prompt（B3 的 prompt 复用）。
- 文本来自 F01 资产并按词典 V1.8.0 单遍转换；音色描述为冻结的 F01 V4.0。

## 附录 B — 质量门禁

- **L1 固定轨迹**：teacher-forced logits 逐位一致（predictor 465/465 步；talker 步在精确长度与分桶容量下均逐位一致；31 帧强制轨迹 rollout 31/31）。差异归因：官方注意力 = 无差异；GQA 注意力 = 后端切换导致 bf16 ULP 级差异并累积；图 replay 本身 = 无差异；采样 RNG = 无差异（同 seed 相同）。
- **L2**：同 seed 的 codec tokens / PCM / WAV SHA256 对比（`benchmark/h2h_*.json`、`quality/quality_report.json`）。
- **L3**：CER/WER、说话人相似度 = EVALUATOR_UNAVAILABLE；客观声学指标（时长比、削波、有声比例、F0 中位数）与冻结的非劣化容忍度见 `quality/quality_report.md`。
- **L4**：`artifacts/QTT-GRAPH-1.0/listening/ab.html`（本机盲听页，答案需点击显示；当前 44 对 = 42 逐位相同 + 2 非精确 vd_long，以 LISTENING_MANIFEST 为准——QGC06 重建最小听审集）。在有人听审之前，任何非精确方案只能是 Tier B 或 PENDING_HUMAN_REVIEW。

## 附录 C — 六个关键问题

**Q：Predictor Graph 有效吗？**
A：有效：图内 28.5 ms/帧 vs 官方 HF 91.6 ms；端到端约 2.24×，且逐位一致。

**Q：Talker Graph 有效吗？**
A：单独使用时有效但幅度小于 predictor 图（官方帧时间的 ~76–80% 在 predictor）：talker_graph 103.7 ms/帧（约 1.17×）；真正的价值是作为融合图的一半。

**Q：MATH SDPA 的性能损失是否抵消图收益？**
A：不抵消：常规桶（≤1024）下图内注意力仅 ~4 ms/帧（<11%），融合帧仍比官方快 ~3×；仅超大桶（4096+）时注意力升至 ~10 ms/帧。R9 未触发。

**Q：Hybrid 是最优解吗？**
A：对本机短文本场景 F4 已足够快；hybrid 在“短请求多 + 显存紧”的部署下最优（避免无谓捕获），见 13.1/13.2。

**Q：最快的质量合格后端是？**
A：F4 融合单图（rocm_graph）——唯一更快的选择（GQA 注意力）未通过质量门禁，被禁用。

**Q：VoiceDesign / Base 的实时倍率？**
A：vd_short 融合图 2.0299× 实时（音频 16.08 s / 生成 7.966 s）；Base ICL 见 13.1 base_* 行（含一次参考音编码的分摊说明）。


## 附录 D — 约束遵守情况

- 未重新下载模型、未重装 Python 环境、未清理无关项目；未更换 ROCm/torch/transformers，未改模型精度与采样配置。
- 未修改 transformers 安装目录；所有拦截是实例级、可撤销的。
- 未安装上游最新依赖；未使用 `git reset --hard` / `git clean -fdx`。
- `2 :=` 只出现在 2 个确认损坏的临时文件中，已删除；未全局删除任何包含该字符串的内容。
- 未用贪心解码替代正常 VoiceDesign；未盲目使用 8192；未把截断音频当作成功（容量不足显式回退）。
- gfx1100 的结果未标记为 gfx1151 PASS；未合并 main；未用总体 PASS 掩盖未完成项（见 13.6）。
