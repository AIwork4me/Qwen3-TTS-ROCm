# QTT-GRAPH-1.1 修订说明（叠加于 PR #3 原 PR_BODY.md 之上）

本推送为 **QTT-GRAPH-1.1（QGC00–QGC16）**：对 QTT-GRAPH-1.0 科研成果的科学收口、生产修复与产品技术转移。原 1.0 内容（R0–R10）保持不变；以下为 1.1 变更。

## 科学纠错（QGC02）

- 加速主口径统一为**配对中位数**（同 模型/场景/seed/进程 配对）；`h2h_summary_v2` 全表重算；REPORT_R1 修订 2（保留显式修订记录，原始账本不动）。
- 修正：B1/B2 标签错误（eager 行曾标为 B1）；Base ICL 帧数分母（含 ~217 参考音重建帧，原表低估每生成帧成本约 2×）；「3.20×」废弃（p1 单进程临时值；正式值 base_tech F4 = 3.271× 配对 / 3.26 中位数比）；「337 ms 捕获」改为逐桶逐进程实测表；盲听对数核定 44 对（42 逐位相同 + 2 非精确）。

## 证据治理（QGC01）

内容级资格门禁（非文件名级）：6 类证据分级、121/121 正式记录通过（含跨进程 B1 参考稳定性与全部 WAV 哈希复验）、9/9 故障注入检出（96 帧冒烟、重复、缺音频、坏哈希、异配置、截断、未完成、无基线、0.438 型时长比）。`FORMAL_DATASET_MANIFEST.json` + `SHA256SUMS`。

## 生产缺陷修复（QGC03，全部带回归）

- **P0**：`verification()` 必崩（`all(not diff.values())`）；qwen-tts 指纹恒空 → `auto` 从未真正加速；显式后端绕过平台门禁（新增 `UnsupportedPlatform` + `research=True` 研究覆盖）。
- **P1**：中途回退不恢复 RNG（已修，真机验证同 seed 逐位一致）；install 半装残留。
- **结构性防护（QGC07）**：OPEN-1（runtime 叠加守卫——复现偏离的组合现在无法进入支持路径；生产序列真机逐位复验）；OPEN-2（GQA 无 `allow_gqa` 即拒绝）。

## 质量与稳定性（QGC04–QGC09）

- 质量门禁 v2：Tier S 已验证范围（F4/F5/F2 20/20、F3 12/12 逐位一致对）/ Tier B（vd_long，客观指标全过冻结阈值：ΔCER −0.0048、说话人相似度 0.9994）/ Rejected（GQA）。
- 隔离 CPU 评测环境（FunASR Paraformer + jiwer + Resemblyzer）；CER 对 spoken_text（词典读音不误判）。
- 最小人工听审包（2 盲对 + 4 抽检；42 对逐位相同经哈希证明免听）。
- 容量/回退：中途回退、512/1024 桶、999/4000 字符长描述（完整服务不截断）。
- 100 请求 0 状态违规；10 次冷启动后显存 23.84/23.98 GB 完全释放。

## 交付（QGC12–QGC16）

`runtime/qtt_runtime` 1.1.0（独立 Runtime PR）；ROCm-Visual-Lab 集成 PR（可选加速后端，S06 三变体真实 MP4 证据）；gfx1151 单命令资格任务包（未验证平台 auto→official）。全部报告在 `reports/QTT-GRAPH-1.1/`（17 份 + manifest/SHA256SUMS）。

## 验收结论

Research Closure Gate **满足**（本 PR 可转 Ready for Review——阶段性科研成果）。Production Admission：**gfx1100 合格**（Tier S 范围）；gfx1151 NOT_RUN。人工项：声音听审（PENDING_HUMAN_REVIEW）、S06 手机观看、8060S 真机、最终合并——均压缩为最小集合见 `USER_ACCEPTANCE_GUIDE.md`。
