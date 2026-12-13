# QGC01 — Formal Evidence Integrity Report

生成：2026-12-13。治理层代码：`research/QTT-GRAPH-1.1/evidence_gov.py`（预注册规则冻结于该文件）。
正式数据集清单：`reports/QTT-GRAPH-1.1/FORMAL_DATASET_MANIFEST.json`。证据哈希清单：`reports/QTT-GRAPH-1.1/SHA256SUMS`（89 个证据文件）。

## 1. 问题背景与治理层设计

R1 曾发生 96 帧截断冒烟运行混入正式统计与盲听页（音频时长比 0.438 异常）。当时的修复只调整了聚合脚本的 glob（提交 16742eb），属于**文件名级**排除。本治理层把资格判定改为**记录内容级**：

1. **实验身份**：每条正式记录获得 experiment_id / run_id / purpose / model_id / model_revision / platform_fingerprint / backend（规范身份 B0/B1/B2/F2/F3/F4/F5）/ seed / prompt_hash / sampling_config_hash / max_new_tokens / completion_status / termination_reason / artifact_hash（codes+PCM+WAV 哈希）/ evidence_class。
2. **分类体系**：SMOKE / DEBUG / PROFILE / FORMAL_BENCHMARK / QUALITY_EVALUATION / FAILURE_DIAGNOSTIC；注册表 + glob 规则见 `evidence_gov.py` `FORMAL_SOURCES` / `CLASS_BY_GLOB`，未分类文件一律不得进入正式统计。
3. **预注册资格门禁**（对 FORMAL_BENCHMARK 记录逐条检查）：
   - 非 warmup 角色；`complete=True`；未撞 `max_new_tokens` 上限（自然 EOS）；
   - `max_new_tokens_effective` 等于场景注册上限（默认 2048；**vd_long 预登记 4096**，且组内基线与候选必须同上限）；
   - 音频/帧一致：VoiceDesign 记录 samples_per_frame 必须为 1920（24 kHz / 12.5 fps）且 audio_s 与 frames×1920/sr 一致（0.438 类异常检测器）；Base ICL 记录的 codec 张量**含参考音重建帧**，须满足 prompt_frames = frames − audio×sr/1920 ∈ [100, 400]；
   - codes/pcm/wav 三哈希存在且格式合法；**WAV 文件实测 sha256 与记录一致**；
   - seed = 场景基 seed + rep；text_key 与注册表一致；
   - 组级：无重复记录；每个候选记录存在同 (model, scenario, seed) 的 B1 基线；环境一致（torch/HIP/GPU）；**跨进程 B1 参考稳定性**（同 seed 的全部 B1 记录 codes+pcm 哈希必须相同——Tier S 主张的地基）；图后端只允许出现在 sdpa_math 组；同场景内 max_new_tokens 一致。

## 2. 实测结果（真实数据）

- 正式记录：**121 条全部通过**（formal=121, excluded=0, group_ok=True）。
  - 覆盖 8 个注册正式源文件；p0/p1/solo/long 四类进程位；每条 WAV（121 个，265 MB）逐一重新哈希核验通过。
  - **跨进程同 seed B1 参考 stability 通过**：例如 vd_short/seed101 在 p0、p1、solo 三个进程中的 codes_sha256/pcm_sha256 完全一致 —— 同 seed 逐位一致主张有数据地基。
- 被排除/隔离：0 条正式记录被隔离；历史冒烟污染源 `evidence/r8_bench_smoke_records.json`（6 条，max_new=96，complete=False）被分类为 SMOKE，注册表不包含它——**即使它被改名搬进 benchmark/ 目录，内容门禁（cap=96 + complete=False + 音频/帧一致性）也会拒绝它**。
- 18 条历史账本保留原样（原始记录不可修改）；其叙述性数字错误由 QGC02 的修订记录处理，不回写账本。

## 3. 故障注入回归（selftest，仅操作临时副本）

`python research/QTT-GRAPH-1.1/evidence_gov.py selftest` — 9/9 PASS：

| 注入 | 判定依据 |
|---|---|
| 96 帧冒烟记录 | max_new_tokens_effective=96 ≠ 注册上限 |
| 重复实验记录 | 组级去重键冲突 |
| 缺失音频的记录 | wav artifact missing |
| 损坏哈希 | wav sha256 mismatch（文件实测与记录不符） |
| 不同模型配置 | graph 后端出现在非 sdpa_math 组 |
| 意外截断记录 | frames 撞上限 / complete=False |
| 未结束的运行 | 整源拒绝（done≠True） |
| 不匹配的 baseline | 候选 seed 无同 seed B1 基线 |
| 音频时长比异常（0.438 型） | audio_s 与 frames×1920/sr 不一致 |

## 4. 发现的口径问题（移交 QGC02 处理）

审计中发现 R1 记录的一个**分母口径缺陷**（非污染，但影响 ms/帧类指标）：Base ICL 场景的 `frames` 字段包含参考音重建帧（本参考音 ≈217 帧；如 base_short/seed201：codes 427 帧 = 217 prompt + 210 生成，音频 16.8 s = 210×1920/24000 ✓）。R1 报告 §13.1 的 base ms/帧用了混合分母（wall/427），**低估了每生成帧的成本约 2 倍**；加速倍率（wall 比）不受影响。清单已为每条记录派生 `generated_frames` / `prompt_frames_in_codes`，QGC02 统一按生成帧口径重算。

## 5. 结论

正式统计现在只能从 `FORMAL_DATASET_MANIFEST.json` 中 evidence_class==FORMAL_BENCHMARK 的 121 条记录聚合；冒烟/调试/诊断数据在治理层被结构性隔离，且该保证有 9 项故障注入回归测试背书。原始证据未被任何报告生成过程修改（SHA256SUMS 固定当前状态）。
