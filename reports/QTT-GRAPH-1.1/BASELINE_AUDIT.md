# QGC00 — Baseline Audit（QTT-GRAPH-1.1 起点）

审计时间：2026-12-13（本地 20:30–21:10）。所有条目均为本次实测/实读，不引用历史报告作依据。

## 1. Git / 远端状态

| 项 | 实测值 |
|---|---|
| 本地分支 | `research/qtt-graph-1.0-windows-gfx1100`，工作树 clean |
| 本地 HEAD | `7e7ead82e477d117915b795cc739203b003fa67a`（本地重建历史，10 个提交） |
| 远端 PR #3 | OPEN / **Draft**，head `a3a5ffa6309547bfeb0918110c06681785c37f77`（单提交，squash 自本地内容），base `main` @ `f8e084a76ddbd8b78cbd28b27ae6f68fb61ceec3` |
| 远端 main HEAD | `f8e084a76ddbd8b78cbd28b27ae6f68fb61ceec3`（= PR base，无漂移） |
| 本地 main | `d7a88fb`（上游 f8e084a 的快照提交，与远端 main 内容一致） |
| 变更规模 | PR #3 报告 151 文件（远端）；本地分支相对 main 同源 |
| git transport | github.com:443 不可达（历史阻塞仍在）；codeload / api.github.com 可用，gh CLI 已认证为 AIwork4me。发布路径沿用 `research/QTT-GRAPH-1.0/scripts/push_via_api.py` |

注：本地 HEAD（7e7ead8）与远端 PR head（a3a5ffa）**树内容一致**（远端提交信息自带 "content re-created on top of f8e084a" 的本地历史说明），本地为研究过程历史、远端为 squash 快照。1.1 的修订将继续在本地分支累积，收口时经 API 发布到 PR #3。

## 2. 本地工作区与科研资产

- `research/QTT-GRAPH-1.0/`：`qtt/`（core 744 行 / select 101 / attention 70 / trace 115 / __init__ 21）、`scripts/`（35 个脚本）、`tests/`（见 §5）、`benchmark/`（8 个正式 h2h 原始记录 + summary）、`quality/`、`evidence/`（5.4 MB，r1/r2/r3/r5/qg02/entries 18 条账本）、`EXPERIMENT_LEDGER.jsonl` 18 条、`MISSION_STATE.json`、`REPORT_R1.md` 226 行、`DELIVERABLES_R1.md` 114 行。
- `artifacts/QTT-GRAPH-1.0/`（265 MB，git 排除 *.wav）：`h2h/` 121 个 WAV、`listening/`（ab.html + ab_audio 88 个 + ab_key.json 44 对）、`reference/`（ENGINEERING_TEST_ONLY 参考音）、baseline/candidates/probe/trajectories。
- `models/`：tokenizer 651M / VoiceDesign 4.3G / Base 4.3G 均在位（MISSION_STATE 记录 + 目录实测）。
- `_upstream/`：Qwen3-TTS 官方与 faster-qwen3-tts 冻结源、VoiceDesignPRD.md；本次新增 `rvl-main/`（ROCm-Visual-Lab main @ codeload 快照，见 §6）。

## 3. GPU / 环境健康（本次实测）

- GPU：AMD Radeon RX 7900 XTX，gfx1100，VRAM 23.98 GB，空闲 23.84 GB（无残留进程占用）。
- torch 2.12.0+rocm7.14.1 / HIP 7.14.60850 / transformers 4.57.3 / qwen-tts 0.1.1（pip） / accelerate 1.12.0 / Python 3.12.16（.venv）。
- bf16 matmul + SDPA 自检通过。`rocm` python 包版本存在（RVL 用）。
- 与 R1 冻结指纹一致（`research/QTT-GRAPH-1.0/evidence/environment_fingerprint.json`）。

## 4. 正式实验数据现状（QGC01/QGC02 输入）

8 个正式记录文件（p0/p1 独立进程 + solo + long + eager B2）：共 121 条 record，全部 `complete=True`；冒烟记录单独存放于 `evidence/r8_bench_smoke_records.json`（6 条，max_new_tokens=96，audio 7.6 s，曾混入统计与盲听页——本次审计确认当前 `h2h_summary.json` 的 `files` 列表已不含冒烟文件，但该排除依赖 glob 约定而非数据治理层，且无 evidence_class 字段；账本 18 条均无分类字段）。已知数字矛盾待 QGC02 统一：

1. **Base ICL base_tech F4 加速**：ledger/MISSION_STATE 记 3.48×/**3.20×**；h2h_summary 与 REPORT_R1 表记 3.26×。
2. **B1/B2 标签**：REPORT_R1 §13.1 表中 n=2/n=3 的 official 行实为 **B2（eager）** 文件（`h2h_base_eager_p0.json` / `h2h_voice-design_eager_p0.json`），却标注为「B1 官方 (sdpa+MATH)」（quality_report.json 的 key 标签是正确的 B1/B2）。
3. **盲听对数**：MISSION_STATE 记 86 对（另曾出现 91 对），当前 `ab_key.json` 实为 **44 对（42 identical + 2 non-identical：vd_long F4/F5）**，历史数字无对应 manifest 依据。
4. **捕获成本**：h2h warmup 段显示 predictor 图捕获 ~201–233 ms、talker step 图（cap512 exact）~126–382 ms；「337 ms」单一口径被泛化使用。
5. RTF/realtime 约定已冻结于 MISSION_STATE（realtime=audio/gen，RTF=gen/audio），与 faster-qwen3-tts 相反。

## 5. 源码与测试现状（QGC03 输入）

- `qtt/select.py`：**发现疑似 P0 缺陷**——`platform_info()` 用 `getattr(qwen_tts, "__version__", "")` 读取版本，而本环境 qwen_tts 模块**没有** `__version__` 属性（本次实测 AttributeError）→ 指纹 `qwen_tts=""` ≠ 验证值 `"0.1.1"` → `verification().verified_platform` 恒 False → **`auto` 在已验证机器上也永远选 official**。R1 报告「auto→rocm_graph」的声明与实现不符（待 QGC10 真机复验后修复）。
- `qtt/select.py`：显式 `backend="rocm_graph"` **不做平台指纹检查**（"explicitly requested" 直接装图）→ 未验证平台可被显式请求绕过（QGC12 要求禁止）。
- `qtt/core.py`：`_loop` 中途 bucket 增长超 `exact_max_cap` 抛 `UnsupportedGraph` 后整体回退官方重跑，但**不恢复 RNG 状态**（已消耗的 philox 流导致回退结果与同 seed 纯官方运行不一致）——回退语义需修复或明确限定（QGC08）。
- `tests/`：存在（`ls tests/` 见 verify 脚本群）；1.1 需为上述缺陷补回归。

## 6. ROCm Visual Lab（产品侧）现状

- 远端 main @ PRD **Lite 2.3.1**（2026-12-12），本地快照 `_upstream/rvl-main/`。开放 PR：#5（f01-local-1 词典导入）、#6（Voice Design PRD 文档）、#7（VDS 1.0，Draft）。
- 架构：FastAPI（app.py，127.0.0.1:8765）+ 原生前端 + **subprocess 隔离 worker**（`run()`：`sys.executable -c` 子进程跑 TTS/渲染，RVL_MODELS/RVL_STUDIO/PYTHONPATH 注入，GPU 错误标记 + process.log）。
- 当前生产链路：`studio.py` = VoiceDesign 生成参考音（`generate_voice_design`）→ Base `generate_voice_clone`（`produce()` 按 Beat 批量、规格/哈希缓存、审阅状态 PENDING_HUMAN）→ `timeline.prepare` → `render.export` → MP4。`episode.md` = S06 四 Beat 真实稿（B01–B04）。
- PRD R02 声明默认模型为 VoiceDesign；main 实现为「VoiceDesign 参考音 + Base 克隆」链路（PR #7 演进中）——产品侧声音链路在演化，1.1 集成只做「可选加速后端」，不重写该链路。
- 集成接口素材：`voice.py` 已有 GPU 自检 + 指纹记录（host.json）+ gfx1151/binary_rope 平台分支；`app.py` worker 已具备错误隔离与日志尾巴。
- F01 资产：`research/QTT-GRAPH-1.0/configs/f01_assets.json` 冻结了 Voice Description V4.0 + 词典 V1.8.0（来源 RVL @667c2d1 VoiceDesignPRD.md）。**不存在已批准的 F01 参考音**（Base ICL 用的参考音为 ENGINEERING_TEST_ONLY）。

## 7. 历史未解现象（QGC07 输入）

- OPEN-1：先捕 predictor 单图再捕 talker 步图 → predictor 图 replay 采样与 eager 不一致（`evidence/r3/twograph_diag.json`、`rng_order_diag.json`）；运行时以「predictor 单图仅在步图之后惰性捕获」规避（core.py `_runner` 内 NOTE）。
- OPEN-2：GQA 广播注意力输出依赖上一请求残留 K/V（`evidence/r3/state_diag.json` X1、`cache_inspect.json`、`mask_leak.json`）；GQA 未合格，`select.DISABLED` 列出、`step_attention` 默认 "auto"（→official exact）。

## 8. 与任务书历史描述的差异核对

| 任务书历史描述 | 本次实测 |
|---|---|
| 已知 HEAD a3a5ffa、151 文件、18 条账本 | 一致（远端 PR head = a3a5ffa；本地账本 18 条） |
| F4 短文本 3.26×、科技 3.10×、2.03× 实时 | h2h_summary 一致；但 Base ICL 存在 3.20/3.26 矛盾（§4.1） |
| gfx1100 环境栈 | 一致，未漂移 |
| 超长 2.68×（vd_long 2.676×） | 一致，非逐位一致（2470→2476 帧） |

## 9. 结论

研究基线与任务书一致、环境健康、证据链完整可复验；但存在四类必须处理的缺口：(a) 数据治理层缺失（evidence_class/资格门禁）；(b) 报告数字与标签错误（§4）；(c) 生产选择器缺陷（auto 指纹 bug、显式绕过、回退 RNG）；(d) 产品侧未接入。 gfx1151 本机不可访问（本机为 RX 7900 XTX），QGC11 按任务书走 NOT_RUN/BLOCKED + 可移植任务包路径。
