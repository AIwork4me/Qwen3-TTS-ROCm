# QTT-GRAPH-1.2-R3 最终科研报告

**任务**：真实 AMD GPU 上的 Qwen3-TTS F4 GPU Timeline、硬件加速归因与科学闭环
**实验 ID**：QTT-GRAPH-1.2-R3 · **日期**：2026-12-14 · **主机**：Windows 11 10.0.26300 / AMD Radeon RX 7900 XTX (gfx1100, 48 CU) / 驱动 32.0.32029.2010 / HIP 7.14.60850 / PyTorch 2.12.0+rocm7.14.1 / transformers 4.57.3 / RGP 2.7.1.13
**模型**：Qwen3-TTS-12Hz-1.7B-VoiceDesign，冻结工作负载 vd_short / seed 101 / 227 帧

---

## Q1 真实 F4 GPU Timeline 是否获得？

**结论：部分获得（PARTIAL）。** 真实模型的 F4 RGP 原始 Profile 已获得并通过验证；**kernel 级 dispatch 时间轴未能导出**。

| 项目 | 值 |
|---|---|
| Profile 路径 | `research/QTT-GRAPH-1.2/capture/raw/b_mid_1.rgp` |
| 大小 / SHA256 | 193,028,849 B / `88c8051d3da9161b6de054c91b1f4e95a2fe7481cb7bfe177c4458ec802cd0e2` |
| Experiment ID | QTT-GRAPH-1.2-R3 / 尝试 `b_mid_1`（variant B，barrier + 交互触发） |
| 采集窗口 | dispatch 2000 个，SQTT buffer high，`[Status] Capturing` → 2.406 s 后完成 |
| ROI | 第 131 帧（227 帧中段）；因单次 replay = 8,308 节点，2000 dispatch ≈ 该帧的 24% |
| 同一进程输出 | **227 帧、codes `7de7a0ea73da…4690f`、与未 profile 的参考完全一致** |
| 复核方式 | ① `scripts/r3_rgp_inspect.py` 校验容器 magic `AMD_RDF `、大小、SHA256、符号清单；② `capture/F4_PROFILE_INDEX.json` 记录 ROI 推导；③ RGP GUI 可打开复核（步骤见 F4_PROFILE_VALIDATION.md §5）；④ `tests/test_r3_evidence.py` 自动校验 |

真实性证据（5 条，全部数据驱动）：

1. 产出进程写出的 codes/pcm 哈希与 13 次参考实验完全一致；
2. 该进程 runtime 统计记录 227 次 `CUDAGraph.replay`（graph_frames=227, fallbacks=0）；
3. 容器内含 **11,282** 个 kernel 符号、**478** 个 Cijk/Tensile MIOpen GEMM kernel、178 个 `amdhsa.kernels` 元数据块；
4. 合成大图对照 trace 仅 522 符号、3 元数据块、0 个 MIOpen kernel —— 模型路径在容器中可见；
5. 采集在 generation 期间完成，且 generation 墙钟 18.983 s 与未 profile 的 18.5–19.1 s 一致。

**未获得的部分**：kernel 名称↔dispatch 绑定、kernel 起止时间、duration、dispatch 顺序、queue、kernel 间 gap、overlap、HIP Graph launch API 事件、硬件计数器 —— 全部标记 `NOT_AVAILABLE`（`capture/F4_KERNEL_TIMELINE_STATUS.csv`）。原因：RDP CLI 1.0.0 **没有任何导出子命令**，唯一导出是 GUI 的 `Save Event timing CSV`；而该 GUI 在本机无法加载这个 193 MB 的 HIP trace（14.0 GB RSS、>1560 s CPU、6 分钟未完成；同目录 5 MB 的 D3D12 样例数秒即开）。强制结束 GUI 后 CLI 进入不可恢复的 driver session 卡死状态，恢复需重启（超出授权）。

## Q2 F4 实际加速多少？

**同条件、统一计时边界、3 个独立冷进程 × 5 次生成 = 每种模式 15 次；稳态（排除建图那一代）n=12：**

| 模式 | 中位数 (s) | 95% CI | ms/帧 | 帧/s | RTF | 实时倍速 | 峰值显存 |
|---|---|---|---|---|---|---|---|
| B1（官方路径） | **22.646** | 22.382–23.194 | 99.76 | 9.92 | 1.260 | 0.79× | 4,597 MB |
| F1（静态形状，无图） | 19.642 | 19.175–19.958 | 86.53 | 11.45 | 1.091 | 0.92× | 4,688 MB |
| F2（仅 predictor 图） | 12.343 | 12.139–12.513 | 54.37 | 18.37 | 0.680 | 1.47× | 4,749 MB |
| **F4（predictor+talker 单图）** | **10.210** | **10.118–10.312** | **44.98** | **22.22** | **0.563** | **1.78×** | 4,840 MB |

| 对比 | 加速比 | 每帧节省 | 总节省 |
|---|---|---|---|
| **F4 vs B1** | **2.218×** | 54.8 ms | 12.44 s |
| F2 vs B1 | 1.835× | 45.4 ms | 10.30 s |
| F1 vs B1 | 1.153× | 13.2 ms | 3.00 s |
| F4 vs F1 | 1.924× | 41.5 ms | 9.43 s |
| F4 vs F2 | 1.209× | 9.4 ms | 2.13 s |

B1 与 F4 的 95% CI 完全不相交；60/60 次生成 codes 哈希相同。

冷启动（每进程只跑一次生成，R3-01）单独报告，不与稳态混合：B1 32.4–33.8 s、F1 29.2–29.7 s、F2 20.6–22.1 s、F4 18.5–19.1 s。

## Q3 F4 的 GPU Kernel 本身是否变快？

**没有。Kernel 执行时间完全不变：41.541 ms/帧。**

| 测量 | 值 | 来源 |
|---|---|---|
| 单次 F4 replay 节点数 | **8,308**（8,205 kernel + 103 memcpy） | `hipGraphGetNodes/hipGraphNodeGetType` |
| 单次 replay 时长（10 次中位数） | **41.541 ms**（41.08–43.76） | replay 前后 CUDA event |
| 每 kernel 平均 GPU 时间 | **5.06 µs** | 41.541 ms / 8,205 |
| F4 每帧 GPU-observed span | 40.93 ms | 帧边界 event 对 |
| B1 每帧 GPU-observed span | **96.67 ms** | 同上 |

同样 8,205 个 kernel，在同一台 GPU 上以图方式一次性提交只需 41.5 ms，而以 eager 方式逐个提交时该帧的 GPU 跨度为 96.7 ms —— 差值 55 ms 不可能是 kernel 执行（kernel 本身已由 replay 直接量出）。

Kernel 序列三层结论：L1 输出等价 **PASS**（60+13 次全同）；L2 逻辑算子等价 **PASS**（同一模块、同一 op 集合，135 个不同 ATen op key 完全一致）；L3 物理 kernel 序列 **PARTIAL**（数量与类型已量，逐 dispatch 顺序/时序 NOT_AVAILABLE）。

## Q4 GPU Idle Gap 减少了多少？

| 指标 | B1 | F2 | F4 | 变化 |
|---|---|---|---|---|
| 帧内 GPU 停等（intra-frame stall = span − kernel） | **55.13 ms/帧** | 10.22 ms/帧 | **≈0 ms/帧**（−0.61，噪声内） | **−55.1 ms/帧** |
| 帧间 gap（帧边界之间 GPU 空转） | 2.15 ms | 1.67 ms | 3.40 ms | +1.25 ms（略微变差） |
| 227 帧累计 GPU 停等 | 12.51 s | 2.32 s | ≈0 | **−12.51 s** |

分布：B1 的帧内停等中位 55.13 ms、P95 61.2 ms（几乎每帧都发生）；F4 的 span 分布与 kernel 时长重合（1.5% 内）。真实时间轴见 `article_evidence/fig2_gpu_frame_timeline.png` 与 `fig3_frame_gap_distribution.png`（帧级）。

## Q5 CPU Submission Overhead 减少了多少？

| 指标 | B1 | F1 | F2 | F4 |
|---|---|---|---|---|
| 每帧 ATen/host 调用数（profiler 相对量） | 31,367 | 30,723 | 9,885 | **1,497（−20.9×）** |
| 每帧 host 间隔（真实，无侵入） | 98.9 ms | 86.1 ms | 53.5 ms | **44.6 ms** |
| 驱动 GPU Engine 占用（1 s 采样，三进程） | 38.3/39.1/38.8% | 43.6/43.1/43.7% | 64.4/63.9/64.3% | **76.7/76.3/76.7%** |
| P95 占用 | ~43% | ~50% | ~77% | **~94%** |

关键：8,205 次 dispatch/帧 → 1 次图启动/帧；host 侧每帧调用数下降 20.9 倍，驱动计数器（与 CUDA event 完全独立的度量）显示 GPU 占用从 38% 升到 77%。

## Q6 F4 的加速根本原因是什么？

**根本原因：把每帧 8,205 次「host 逐个提交 kernel」变成 1 次「图启动」，从而消除了帧内 GPU 停等。Kernel 执行没有变快，跨帧重叠也不是原因。**

| 加速机制 | 节省时间 | 占比 | 证据 | 置信度 |
|---|---:|---:|---|---|
| 帧内 GPU 提交停等消除 | **12.653 s** | **99.8%（占已解释 12.673 s）** | 每帧 CUDA event span 96.67 → 40.93 ms | **A** |
| Kernel 执行提升 | 0.000 s | 0% | replay 41.541 ms 不变；F4 span ≥ kernel 时间 | **A** |
| 跨帧同步/流水线改善 | −0.283 s | −2.2% | 每帧强制 `synchronize()` 消融：10.286 s vs 10.210 s（无变化） | **A** |
| CPU 提交减少（上游原因，不可叠加） | — | — | 31,367 → 1,497 次/帧 | **A** |
| 其他（prefill、vocoder decode、进程开销） | 0.303 s | 2.4% | 墙钟对账残差 | **B** |
| **未解释残差** | **0.303 s** | **2.4%** | 如实报告，不强行分配 | — |

单因素消融：

| 消融 | 结果 | 结论 |
|---|---|---|
| A：eager → 静态形状 → predictor 图 → 融合图 | 22.646 → 19.642 → 12.343 → 10.210 s | 与「被图覆盖的 dispatch 比例」单调相关 |
| B：仅 talker 建图（F3） | **20.639 s（1.10×）**，比 F2 还差 | 图不是魔法；瓶颈在 predictor 的 16 步小 kernel 洪流 |
| C：每帧强制同步 | 10.286 s（2.202×）vs 10.210 s | 帧本来就串行（D2H 取 token），收益来自帧内 |
| C'：每 10 帧同步 | 10.155 s（2.230×） | 同上 |
| E：建图成本 vs 收益 | F4 建图 0.529 s，每帧省 54.8 ms → **盈亏平衡 9.7 帧（0.78 s 音频）** | 长请求收益巨大，短请求需权衡 |

所有消融运行均复现参考 codes 哈希，未通过改变计算获得加速。

## Q7 GPU 硬件利用率发生了什么变化？

| 指标 | 定义 | B1 | F4 |
|---|---|---|---|
| GPU Engine 占用率 | Windows 驱动 `\GPU Engine(*)\Utilization Percentage`，1 s 采样，多引擎求和 | 38.3–39.1%（P95 43%） | **76.3–76.7%（P95 94%）** |
| Kernel 占每帧墙钟比例 | 41.541 ms / 帧墙钟 | 41.6% | **92.4%** |
| 帧内停等占比 | (span − kernel)/span | 57.0% | ≈0% |
| GPU-observed span / 墙钟 | 帧级观测占用 | 96.9% | 91.0% |

（GPU 核心频率、温度、板卡功耗在本机没有任何可读接口 —— ADL/rocm-smi 均不存在 —— 记为 `NOT_AVAILABLE`，未做任何推断。）

## Q8 哪些优化机制能够迁移到其他 AMD GPU AI 模型？

**已实测（仅 Qwen3-TTS F4）**：每帧 8,205 dispatch、每 kernel 5.06 µs GPU 时间、host 提交开销约 7.1 µs/kernel → 上限 ≈ 2.40×，实测 2.22×。

**可迁移的通用机制**（HIP runtime 属性）：把 host 提交移出关键路径、让整帧的 dispatch 在 GPU 上连续执行；不改变计算结果（60/60 逐字节一致）。

**依赖模型/实现**：静态形状（bucket StaticCache + device mask，单独就带来 1.15×）、predictor 的 16 步嵌套解码结构、单图融合。

**可迁移性推断（未在本任务中实测）**：以「每 dispatch 的 GPU 时间」为标度的经验规则 —— 1 µs→≈8×, 5 µs→≈2.4×, 20 µs→≈1.36×, 100 µs→≈1.07×, 1 ms→≈1.01×。据此：LLM decode、YuE2 类自回归音频、小 batch DiT 受益明显；prefill/大 batch/训练受益很小。

**得不偿失的场景**：kernel 本身很长（GPU-bound）、形状/控制流动态、显存紧张（本工作 +242 MB，另加每 cached position 的 MIOpen workspace）、生成短于约 10 帧。

## Q9 是否足以撰写一篇可信的 AMD ROCm 技术文章？

**可以，但必须按下面的边界写。**

可以公开的结论：

1. 同条件 2.218×（95% CI 10.118–10.312 s vs 22.382–23.194 s），输出逐字节不变；
2. 加速全部来自帧内提交停等的消除（12.653 s / 12.673 s = 99.8%），kernel 时间不变（41.5 ms/帧）；
3. 8,308 节点/帧、每 kernel 5.06 µs —— 可复现的物理结构数据；
4. 驱动 GPU 占用 38%→77% 的独立佐证；
5. 消融：仅 talker 建图 1.10×（反例）、每帧强制同步无影响（排除跨帧流水线假说）、盈亏平衡 9.7 帧；
6. RGP 工具链的 7 条可交付发现（交互触发精度 0.302 s、无 headless 导出、193 MB trace GUI 无法加载、router 单占、`result: -2` 歧义等）。

不得公开夸大的内容：

* 不能声称拿到 kernel 级时间轴（只有原始 trace + 节点清单）；
* 不能声称 kernel 变快；不能把帧级 span 说成 kernel active union；
* 不能把 F1 的 event 测量当作有效数据；
* 不能把当前 227 帧结果与历史 217 帧的 27.3/23.5/≈21/9.15 s 混在同一张表；
* 其他模型的收益只能用「推断」措辞，不得写成实测。

图表：9 张（SVG+PNG+CSV/JSON+Caption），见 `article_evidence/`。

## Q10 哪些工作仍然没有完成？

| 未完成项 | 性质 | 原因 |
|---|---|---|
| Kernel 级时间轴 CSV（名称/起止/时长/顺序/queue/overlap） | **阻塞** | RGP 无 headless 导出；GUI 无法加载该 trace；CLI 会话被污染 |
| 负向对照 A（复现历史失败 `result: -2`）与 C（故意错过窗口） | **未完成** | 同上；A 的一次尝试还暴露了 harness 缺陷（已修复） |
| early / late 稳态 ROI 各 ≥3 次独立采集 | **未完成** | 同上；仅 mid ROI 有 1 次参考级成功采集 |
| 3 个独立进程成功采集 | **部分** | 2 次成功（1 次为 smoke），参考级仅 1 次 |
| B1/F1/F2 的 RGP Profile | **未完成** | 同上 |
| GPU 频率/温度/功耗 | **不可用** | 本机无接口 |
| F1 的帧级 GPU span | **测量失败** | `step_eager` 事件对未覆盖 predictor 工作，已从分析中剔除并声明 |
| 远端 `.rgp` 逐字节复核 | **未完成** | 二进制过大，仅本地 SHA256 |
| 仓库 CI 变绿 | **未完成（非本任务）** | 既有 572 条 ruff 告警，与本任务无关；本包自身另有 99 条风格告警，已如实记录 |
| 历史 217 帧参考恢复 | **不在本轮门禁** | 保持冻结、未被覆盖 |

---

## 验收门禁

| Gate | 结论 |
|---|---|
| G01 当前参考 | **PASS**（13 进程、4 后端、227 帧、单一哈希、EOS 自然终止） |
| G02 采集同步 | **PARTIAL**（机制已验证并两次复现；A/C 对照与重复被工具链状态阻塞） |
| G03 真实 F4 Timeline | **PARTIAL**（真实 trace + 身份 + 节点清单 + ROI；kernel 级 CSV 阻塞） |
| G04 受控基准 | **PASS** |
| G05 Kernel 序列 | **PARTIAL**（L1/L2 PASS，L3 仅数量与类型） |
| G06 GPU 时间分解 | **PARTIAL（帧级）** |
| G07 CPU/Runtime 分析 | **PASS** |
| G08 硬件归因 | **PASS**（97.6% 已解释，2.4% 残差如实报告） |
| G09 消融 | **PASS** |
| G10 文章证据 | **PASS** |
| G11 AMD 工具链材料 | **PASS** |
| G12 GitHub 交付 | **PASS**（PR #9 draft 更新，不合并） |

**最终判定：PARTIAL。** 核心门禁 G03/G05/G06 因工具链能力与环境状态只能部分满足；其余全部完成。