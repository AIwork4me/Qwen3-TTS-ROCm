# QGC16 — Mandatory Acceptance Matrix（QTT-GRAPH-1.1）

状态集：PASS / FAIL / BLOCKED / NOT_RUN / PENDING_HUMAN_REVIEW / NOT_APPLICABLE。禁止以总体 PASS 掩盖单项。

| ID | 验收项目 | 状态 | 真实测试范围 | 关键证据 | 需人工确认 | 已知限制 | 对科研封存影响 | 对生产准入影响 |
|---|---|---|---|---|---|---|---|---|
| QGC00 | 当前基线审计 | **PASS** | 本地/远端/资产/GPU 实测 | BASELINE_AUDIT.md | 否 | 并行会话在同一仓库工作（已隔离处理） | 前置 | 前置 |
| QGC01 | 正式证据完整性及污染防护 | **PASS** | 121 条正式记录全过门禁；9/9 故障注入 | FORMAL_DATASET_MANIFEST.json、SHA256SUMS、selftest | 否 | 历史账本为叙述性记录，不回改 | 消除数据完整性 P0 | 前置 |
| QGC02 | 科研报告纠错 | **PASS** | 全部正式统计重算（配对口径） | SCIENTIFIC_CORRECTION_REPORT、h2h_summary_v2、REPORT_R1 rev.2 | 否 | vd_long n=1 单样本 | 满足封存的数字统一要求 | — |
| QGC03 | 有界源码审阅及修复 | **PASS** | qtt 全部生产源码 + 修复回归 9/9；**P0-4 由 QGC15 真实负载暴露并修复（探针 RNG 副作用，见报告追记）** | SOURCE_REVIEW_REPORT（含追记）、test_select_gate.py | 否 | 非线程安全（契约单 worker） | 代码质量门槛 | 消除产品 P0 ×4 |
| QGC04 | Tier S/B/Rejected 门禁 | **PASS** | 42 逐位相同对 + Tier B 客观评估 | QUALITY_GATE_REPORT、gate_v2.json | 听审另计 | Tier S ≠ 声音自然度结论 | 分级成立 | 默认路径仅 Tier S |
| QGC05 | 客观评估器及评测 | **PASS** | Paraformer+jiwer+Resemblyzer（隔离 CPU）；2 Tier B 对 + 4 Tier S 基线 | OBJECTIVE_QUALITY_REPORT、EVALUATOR_MANIFEST | 否 | CER 基线受混读转写影响（信息性） | Tier B 客观通过 | 不构成准入 |
| QGC06 | 最小人工盲听包 | **PASS（交付）** | 2 盲对 + 4 抽检 + 多 Beat 槽位 | LISTENING_MANIFEST、listening_v2/index.html | **是（PENDING_HUMAN_REVIEW）** | 多 Beat 槽 PENDING_GENERATION→已由 S06 补充音频 | 不阻塞封存 | 听审前非精确路径禁用 |
| QGC07 | OPEN-1/2 有界处理 | **PASS（规避+防护）** | 真机守卫触发 + 生产序列逐位验证 | OPEN_ISSUES_CLOSURE、qgc07_qgc08.json A1–A3 | 否 | 两项根因未解（结构隔离） | 如实披露可封存 | 不阻塞 |
| QGC08 | 容量边界及安全回退 | **PASS** | 中途回退/预超限/512/1024/999/4000 字符 | qgc07_qgc08.json B1–B4 | 否 | 2048 桶 e2e 依赖 R1 L1 证据 | 安全范围明确 | 回退语义成立 |
| QGC09 | 多请求稳定性与生命周期 | **PASS** | 100 请求、S06 工作负载、10 冷启动循环 | qgc09_stability.json、RUNTIME_STABILITY_REPORT | 否 | 未做 OOM 注入/多进程并发（披露） | — | 生命周期通过 |
| QGC10 | gfx1100 最终资格 | **PASS** | 修复后 diag_frames 5/5 + auto 路径逐位 + 复用证据 | GFX1100_QUALIFICATION_REPORT | 否 | 范围=已验证工作负载 | 科研封就绪 | **生产合格** |
| QGC11 | gfx1151 独立资格 | **NOT_RUN / BLOCKED** | 设备不可访问；单命令任务包交付 | GFX1151_QUALIFICATION_REPORT、gfx1151_qualify.sh | **是（真机执行）** | 无实测数据 | 不阻塞封存 | 该平台保持 official |
| QGC12 | 安全后端选择器 | **PASS** | 契约 + 门禁回归 + auto 真机 | PRODUCTION_BACKEND_CONTRACT、test_select_gate | 否 | — | — | 准入规则固化 |
| QGC13 | 稳定运行时交付 | **PASS** | qtt_runtime 1.1.0 + selftest 6/6 | runtime/、runtime/README | 否 | SOURCE_COMMIT 发布时固定 | — | 交付物成立 |
| QGC14 | RVL 集成 | **PASS** | 真实管线三变体跑通（8 行音频 ×3 + MP4 ×3） | RVL_INTEGRATION_REPORT、rvl-work 树 | 用户最终验收 | 短 Beat 批处理场景收益有限（如实） | — | 产品可消费 |
| QGC15 | S06 真实产品收益 | **PASS** | 修复后干净 A3/B3 全链复测（含早期三变体） | run-official3/run-graph3（8/8 行 WAV、master.wav、**整片 MP4 逐字节一致**；TTS 2.46×） | 手机观看/听审 | 官方批4 形态对短 Beat 更快（图 batch=1）；图收益主场=长旁白/单 Beat 重生成 | — | 同形 1.88× produce、2.46× TTS，成片零改变 |
| QGC16 | 双层验收与 PR 治理 | 本文件 + PR 交付 | — | FINAL_REPORT_CN、三个 Draft PR | 合并决策 | — | 见下 | 见下 |

## Research Closure Gate 判定

| 门 | 状态 |
|---|---|
| 正式数据无冒烟污染 | ✓（QGC01） |
| 原始证据可追踪 | ✓（manifest + SHA256SUMS） |
| 报告数字统一 | ✓（QGC02 v2 口径） |
| 基线标签正确 | ✓（B0/B1/B2 统一身份） |
| 样本数量准确 | ✓（121/manifest 计数） |
| 科学结论范围明确 | ✓（Tier S 限定 + vd_long 单样本） |
| 不伪造统计显著性 | ✓（n=1 无 CI） |
| 负结果留档 | ✓（GQA/OPEN/B0 失败证据全保留） |
| 未解问题状态准确 | ✓（OPEN-1/2 如实标注根因未解） |
| Tier B 与 Tier S 分离 | ✓ |
| 实验账本完整 | ✓（18 条 R1 + 7 条 R1.1 追加） |
| 远端 HEAD 核验 | ✓（发布后复核） |
| 无未处理数据完整性 P0 | ✓ |

**结论：满足科研封存条件——PR #3 可转 Ready for Review（阶段性科研成果，非全平台产品发布）。**

## Production Admission Gate 判定（gfx1100）

精确平台已验证 ✓ / 官方基线可运行 ✓ / 质量门禁 ✓ / 状态隔离 ✓ / 容量范围明确 ✓ / 安全回退 ✓ / 生命周期 ✓ / API 稳定 ✓ / 安装回滚可复现 ✓ / RVL 实际集成 ✓ / 真实视频工作负载 ✓ → **gfx1100 生产准入（qtt_runtime 1.1.0）**。gfx1151 及其它平台：未准入（auto→official）。

附注（QGC15）：生产收益最终口径以 RVL_INTEGRATION_REPORT §4 为准——同形 TTS 1.87×、produce 47.4→56.3 s（短 Beat 官方批处理反而快）、渲染不变；不宣称整片 3.1×。
