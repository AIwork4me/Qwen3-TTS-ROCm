# ACCEPTANCE_MATRIX.md — QTT-GRAPH-1.1-S

| ID | 科研验收 | Status | 依据 |
|---|---|---|---|
| QTS00 | 官方 Native PyTorch 基线公平、可运行 | **PASS** | 远端 `7d26f05b`/`a3a5ffa6` gh api 核验；平台指纹重测一致；B1 为唯一正式对照（B0 平台失败证据 r1/r2 保留，B2 仅辅助） |
| QTS01 | 无损优化机制及消融证据 | **PASS** | ABLATION_REPORT.md：新 F1 对照 + 7 后端阶梯，28+12 记录全逐位一致；归因 loop≈1.0× / StaticCache+mask≈1.2× / 纯图≈2.55×；F5 等效归类 |
| QTS02 | 真实逐位一致性 | **PASS** | L1: T1–T9 全 OK（r3，465/465 步）+ 本轮 C2 kv1952；L2: 严格门禁重跑 PASS + r5 假 PASS 更正；L3: qgc09 100 请求 + qts02_rng_stream（无重置 seed 流连续性）+ qts03_capture_order（计数器证明）|
| QTS03 | RNG、状态及严格回退正确性 | **PASS** | RNG_CACHE_FALLBACK_CORRECTNESS.md：RNG 快照恢复 + 前置/中途/超限回退全逐位一致 + 流连续性 T2/T3 + OPEN-1 六序列矩阵（S1 采纳 + S2–S4 实测）+ OPEN-2 拒绝核验 + L2 修复 |
| QTS04 | 实际无损容量边界 | **PASS** | EXACT_CAPACITY_BOUNDARY.md：四量分离；e2e 自然 EOS kv≈900 / 固定长度 kv1952 / 超限回退一致 / F2 长文本 2.047× 逐位一致 / vd_long 非一致归档 REJECTED |
| QTS05 | 独立进程正式性能确认 | **PARTIAL** | 5 进程 × 3 种子 × 4 场景完成，60/60 逐位一致（正确性 PASS）；主性能点估计 2.9536× **未达 ≥3.00×**（诚实报告，CI 上界 3.044；base_tech warm 对 10/15 已声明）|
| QTS06 | 统计严谨性与性能归因 | **PASS** | summarize_h2h.py 8 项缺陷修复 + fill_report.py 根因修复 + 配对/过程聚类统计 + 机制报告（host launch vs kernel vs replay 区分；节点数不可导出如实记录）|
| QTS07 | 科研可复现及最终交付 | **PASS** | REPRODUCE.md 命令全部实跑验证；账本 append-only 10+ 条；SHA256SUMS；Draft PR（REST API 发布，main 不自动合并）|

OUT_OF_SCOPE（按任务书，不阻塞）: 人工听审 / MOS / CER/WER / Speaker Similarity / 盲听页 /
产品集成 / S06 视频 / 跨 GPU 适配 / 平台移植 / 安装包 / Web UI / GQA 研发 / FlashAttention /
Triton / 量化 / 蒸馏 / 降精度 / 改采样 / 4×–5× 目标。

**总判定**: 科研目标中「严格逐位无损 + 机制归因 + 边界明确 + 可复现交付」全部达成；
「约 3×」在最严格预注册口径下为 **2.95×（约 3× 的下沿，未达 ≥3.00 点估计目标）**，
历史口径 3.13–3.40×，两种口径均已如实报告，未做任何样本挑选或重跑刷分。
