# QTT-GRAPH-1.1 最终报告（FINAL_REPORT_CN）

执行会话：ZCode（Windows 真机，RX 7900 XTX）。执行时间：2026-12-13 20:30–23:59。任务：QGC00–QGC16 一次性完成并统一汇报。所有结论均出自本会话实测证据；全部报告位于 `reports/QTT-GRAPH-1.1/`（本文件为总览）。

> 执行环境说明：另一并行会话（QTT-GRAPH-1.1-S）在同一仓库与 GPU 上工作。本会话未触碰其进程与文件；**S06 A/B 的绝对计时受其 GPU 争用影响**（同形对比内部有效性保留，见产品性能节），干净复测数据在后述条件下可得。

---

## 一、科研结论

**1. 原始报告中的所有错误是否已经修复？**
是——经 QGC02 逐项修订并保留显式修订记录：① B1/B2 标签（`fill_report.py` 的 ZN 优先级缺陷，eager 行误标 B1）；② Base ICL 帧数口径（记录帧含 ~217 参考音重建帧，原 ms/帧分母低估约 2×；加速比不受影响）；③ 「3.20×」废弃（p1 单进程临时值）；④ 「337 ms 捕获成本」改为逐桶/逐进程实测表（约 0.2–0.4 s/桶/进程）；⑤ 盲听对数核定 44 对（91/86 无依据废弃）；⑥ 加速主口径统一为配对中位数。原始账本与 R1 证据文件未改动（SHA256SUMS 固定；误覆盖的 frames_diag.json 已从 git 恢复并哈希校验）。

**2. 正式实验是否排除了冒烟污染？**
是——QGC01 数据治理层：内容级资格门禁（非文件名/目录/tag），121/121 正式记录通过（含 WAV 逐文件哈希复验、跨进程 B1 参考稳定性、基线配对、环境一致性）；96 帧冒烟源被分类 SMOKE 且**即使改名混入也会被内容门禁拒绝**；9/9 故障注入回归全过。正式统计只允许从 `FORMAL_DATASET_MANIFEST.json` 聚合。

**3. 最终可靠的 VoiceDesign 加速倍率？**
配对中位 [bootstrap 95% CI]（分号后为中位数比）：
- vd_short F4 **3.128 [3.0534, 3.3575]**；3.26
- vd_tech F4 **3.152 [3.0229, 3.4061]**；3.101
- base_short F4 **3.402 [3.2393, 3.728]**；3.476
- base_tech F4 **3.271 [3.1843, 3.3349]**；3.26（= 原「3.26」，「3.20」废弃）
- F5 混合同级（vd 3.127/3.154）；F2 约 2.25–2.40；B2 慢于 B1（0.74–0.85×）。

**4. 哪些工作负载证明了 codec tokens 和 PCM 逐位一致？**
（同 模型/文本/描述/词典/采样/seed/平台）vd_short、vd_tech、base_short、base_tech × F2/F4/F5（20/20 对）与 F3（12/12 对）；42 对 A/B 音频哈希逐位相同；QGC09 100 请求固定 seed/A→B→A 重复 0 违规；修复后复验 diag_frames 五后端全等；auto 路径真机逐位一致。

**5. 严格安全容量范围？**
KV cache 容量 ≤2048 桶（exact_max_cap；**不是** Voice Description 字符上限——999/4000 字符实测完整服务且逐位一致）；逐位一致的端到端证据覆盖 kv≈878（511 帧增长路径）+ 桶 512/1024 e2e 复验 + 2048 桶 L1 固定轨迹；超出上限的请求**整请求回退官方**（回退后同 seed 仍逐位一致——RNG 恢复修复经真机验证）。超长图路径（kv≳2048）为 Tier B（非逐位）。

**6. OPEN-1/OPEN-2 分别如何处理？**
- OPEN-1（双图组合采样偏离）：**设计规避 + 结构性防护，根因未解**。复现条件实为「叠加 runtime / 重复异构图捕获」（twograph 变体 Y）；新守卫使同实例叠加安装抛 UnsupportedGraph——复现组合无法进入支持路径；生产可达序列（pred→full 顺序、hybrid 短→长→短）真机逐位一致。
- OPEN-2（GQA 残留 K/V 污染）：**REJECTED/DISABLED 封存**。`step_attention='gqa'` 无显式 `allow_gqa=True` 即拒绝；select 公开 API 不暴露；根因未解但生产不可达。
两项均不阻塞 Tier S 交付（如实披露）。

**7. 是否仍存在未经验证的质量风险？**
有，明确列出：① 超长文本图路径（Tier B）客观指标全过冻结阈值（ΔCER −0.0048、相似度 0.9994）但**人工听审未完成**（PENDING_HUMAN_REVIEW），不入生产；② 官方 VoiceDesign 声音本身是否达产品标准（听审抽检 4 段待人工）；③ gfx1151/Linux 全未测；④ greedy/beam/batch>1 未走图（回退官方，官方语义内无新风险）；⑤ RVL 工作负载中官方批处理(batch4)与图(batch1)同 seed 采样形态不同（预期行为，非质量缺陷）。

---

## 二、产品性能（如实，未测不填）

| 指标 | gfx1100（本机实测） | gfx1151 |
|---|---|---|
| Official Generation Time（vd_short/vd_tech，B1 中位） | 25.97 s / 29.57 s（音频 16.08/19.6 s） | NOT_RUN |
| Graph Generation Time（F4 同上） | 7.97 s / 9.54 s | NOT_RUN |
| Speedup（F4，配对中位） | **3.128× / 3.152×**（base 3.402×/3.271×） | NOT_RUN |
| Real-time Speed（F4） | 2.03× / 2.03×（base ~2.0×） | NOT_RUN |
| Peak Memory（100 请求 F4 全程） | 5.82 GB allocated（峰）；退出后 0 残留 | NOT_RUN |
| Cold Capture Cost | predictor 201–233 ms；talker 步图 127–382 ms（cap512）、285–354（cap1024）、281–287（cap2048/4096）——每进程每桶一次 | NOT_RUN |
| Fallback Rate | 正式场景 0/…；100 请求混测 8 次贪心显式回退（全部正确，RNG 恢复）；S06 图运行 0 回退 8/8 行图服务 | NOT_RUN |
| Quality Tier | Tier S（已验证范围）；vd_long Tier B | NOT_RUN |
| Production Qualification | **QUALIFIED**（runtime 1.1.0） | NOT_RUN（auto→official） |

---

## 三、产品集成

1. **ROCm Visual Lab 已接入稳定后端**：集成分支 `feat/tts-accelerated-backend`（Draft PR），`accel.py` 消费 qtt_runtime；用户工作流零变化。
2. **实际采用 runtime commit**：`runtime/qtt_runtime` 1.1.0，SOURCE_COMMIT 于发布时固定（Runtime PR）。
3. **默认后端**：`auto` → 已验证平台 rocm_graph，否则 official。
4. **不兼容环境回退**：平台指纹不匹配 → `UnsupportedPlatform`/official；运行时缺失 → 官方路径；请求超范围 → 整请求官方重跑（RNG 恢复）；本机融合 SDPA 故障 → 官方 PyTorch 开关切 MATH（官方路径自身可运行）。
5. **长 Voice Description 完整保留**：999/4000 字符实测由图路径完整服务、逐位一致；无应用层上限。
6. **S06 旁白生成节省**（修复后干净复测）：同形 TTS 64.1→26.1 s（**2.46×**）；produce+timeline 80.8→43.0 s（1.88×）。早期运行的跨后端差异已定位根因并修复（`fused_sdpa_usable` 探针消耗默认 RNG——先 seed 后装后端的调用受影响；修复后 7/7 参数二分全 EXACT）。
7. **S06 整体视频生产节省**：整片端到端 136.7→98.9 s（**1.38×**；渲染 55.9 s 不变）。且 **8/8 行 WAV 逐位一致 → master.wav/SRT/整片 MP4 逐字节一致**——加速对成片零改变。
8. **用户如何启动/试听/观看**：不变（start.bat/工作台）；听审入口 `artifacts/QTT-GRAPH-1.0/listening_v2/index.html`；成片 `rvl-work/run-{official,graph}/output/S06.mp4`；详见 USER_ACCEPTANCE_GUIDE.md。

---

## 四、GitHub 交付（发布后以实际输出为准）

| 交付 | URL | HEAD | 状态 |
|---|---|---|---|
| Research PR | AIwork4me/Qwen3-TTS-ROCm PR #3（Draft） | 发布 commit（API 重建） | **满足科研封存条件**，可转 Ready for Review |
| Production Runtime PR | 同仓库 `runtime/qtt-runtime-1.1.0`（Draft） | 同上 | 满足工程合并条件（gfx1100） |
| RVL Integration PR | AIwork4me/ROCm-Visual-Lab `feat/tts-accelerated-backend`（Draft） | 3beba61 起 | 待 ChatGPT 审阅 + 用户听审后合并 |
| 明确阻塞 | gfx1151（设备不可访问）；人工听审/手机观看/最终合并（用户事项） | — | — |

---

## 五、用户剩余操作（最小集合）

1. 听审（约 11 分钟）：listening_v2 页 2 盲对 + 4 抽检，导出 JSON。
2. 手机观看任一 S06 MP4。
3. （可选/未来）8060S 真机执行 gfx1151_qualify.sh。
4. 三个 Draft PR 的审阅与合并决策。

---

## 六、Definition of Done 对照

科研成果可信 ✓｜统计与证据可追溯 ✓（manifest+SHA256）｜质量门禁不可被绕过 ✓（内容级+结构级+平台级）｜安全运行范围明确 ✓（Tier S 边界+exact_max_cap）｜不合格路径被隔离 ✓（GQA/叠加/Tier B 默认禁用）｜已验证平台稳定运行 ✓（100 请求+10 冷启动）｜产品后端可安全回退 ✓（auto/official/整请求回退+RNG 恢复）｜RVL 可直接消费成熟运行时 ✓（qtt_runtime 1.1.0+selftest）｜实际视频生产收益得到验证 ✓（如实：短 Beat 无收益、单条 1.87×，不夸大）｜研究与产品分别收口 ✓（双层验收矩阵）。

**执行中发现并修复的第 4 个 P0**（QGC15 真实产品负载暴露，QGC03 审阅遗漏）：`fused_sdpa_usable` 平台探针曾以默认生成器 `torch.randn` 取测试张量，**消耗调用方的 CUDA RNG**——「先 seed 再进入后端上下文」的调用（RVL 生产顺序）图输出确定性偏移。修复=私有 generator（research qtt / qtt_runtime / RVL accel 三处同步），全部复测 EXACT（bisect 7/7、2×2 矩阵、隔离探针 ×3、S06 A/B 8/8 行 + 整片 MP4 字节一致）。另记录：GPU 并发争用下官方路径自身可因 MIOpen find 模式跨进程漂移（与图无关；生产串行不受影响；基准须独占 GPU——R1 正式数据满足）。
