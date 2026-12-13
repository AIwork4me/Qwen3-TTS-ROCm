# QGC14 — ROCm Visual Lab 产品技术转移（可选加速后端集成）

集成分支：`feat/tts-accelerated-backend`（本地 `rvl-work/ROCm-Visual-Lab`，基线 = 远端 main @ PRD Lite 2.3.1 快照 f7402b1；集成提交 9d20b61 + 3beba61）。遵守 Video-first：**零新界面、零新工作流**，Narration Production 模块内部消费成熟后端。

## 1. 集成面（最小、可撤销）

| 文件 | 变更 | 说明 |
|---|---|---|
| `accel.py`（新） | `accelerate(tts)` 上下文 + `prepare_attention()` | 消费 `qtt_runtime.graph_backend`；`RVL_TTS_RUNTIME` 未配置/平台未验证/导入失败 → 官方路径（绝不跑未合格图）；选择原因/版本/回退计数返回给行证据并打印进 process.log |
| `voice.py` | gpu_model 起始处 `accel.prepare_attention()` | 本机融合 SDPA 在 eager 即坏——官方 PyTorch 开关切到 MATH，官方路径自身可运行（gfx1101 平台必需；探针内联，无 runtime 依赖） |
| `studio.py` | synth()/design() 包 `accelerate`；`RVL_TTS_SEED` 可选固定 seed；produce 在图后端服务时批大小自动 1（图仅 batch=1 资格；`RVL_TTS_BATCH` 实验覆盖） | 每条音频行 spec 记录 `tts_backend / tts_backend_reason / tts_runtime_version / tts_fallback_count`——进 `audio/index.json`（折叠高级信息的持久层） |
| `media.py`（新）+ `render.py` | ffmpeg 经 env/wheel 解析；ffprobe 缺失时 Python 回退；Chromium 缺失时 Edge/Chrome 回退 | 干净 Windows 机器的最小兼容修复（本机实测无系统 ffmpeg/ffprobe） |
| `studio.py`（附） | DEMO 引用对 PRD 2.3.x 的向后兼容 | 上游 main 在 2.3.1 PRD 下 import 即崩（`re.search(...)[1]` None）——已修 |

**未引入**：独立 Audio Studio、模型选择、benchmark 界面、底层 Graph 参数、任何 1,000 字符类应用层限制（Voice Description 原文端到端保真：999/4000 字符实测由图路径完整服务，见 QGC08 B4）。

## 2. 用户操作流（不变）

导入 Markdown → 导入 pronunciation_dictionary.json → 导入/选择 Voice Description（含冻结 profile）→ 生成旁白 → 预览/导出视频。默认 `auto`：已验证平台自动 rocm_graph，否则 official；实际后端与回退原因落在任务日志（process.log 的 `TTS backend:` 行）与 audio 行 JSON——不占主界面。

## 3. 缓存与审阅状态策略

- Tier S（逐位一致）后端与官方共享缓存（同 seed/参数/输入 → 同 PCM，QGC01 跨进程核验 + QGC08/09 同 seed 复验）；**后端不进缓存键**——既有已批准 WAV 不因接入加速而失效/需重听。
- 行 spec 中的 `tts_backend` 等字段使任何非逐位后端（如未来 Tier B 选项）天然不继承旧批准（spec 不匹配即缓存失效）。
- 不删除、不作废任何用户已批准的 WAV。

## 4. 实测（S06 真实工作负载，本机 gfx1100；修复后干净复测 run-official3/run-graph3）

同一冻结 profile（F01 V4.0 描述生成参考音，seed 固定）、同词典 V1.8.0、同 S06 四 Beat、同 `RVL_TTS_SEED=20261213`、同批形态（batch=1）：

| 变体 | 后端 | produce+timeline | render | 行后端 | 回退 | TTS 行耗时合计 |
|---|---|---|---|---|---|---|
| A3 | official | **80.8 s** | 55.9 s | official ×8 | 0 | 64.1 s |
| B3（auto） | **rocm_graph 1.1.0（含 RNG 探针修复）** | **43.0 s** | 55.9 s | rocm_graph ×8 | 0 | **26.1 s** |

- **同形 TTS 加速 2.46×**（64.1→26.1 s）；produce+timeline 80.8→43.0 s（**1.88×**）；渲染（CPU）不变。
- **8/8 行跨后端逐位一致（WAV 哈希相同）** → master.wav 逐字节一致 → timeline 语义一致（唯一差异=随机音频文件名）→ SRT 一致 → **整片 S06.mp4 逐字节一致**（878c0856ac1f33a4…，音轨 MD5 相同）。「WAV 一致则派生一致」在本产品链路被完整证明。
- 早期运行（run-official/1/2、run-graph/1/2）中观察到的跨后端哈希差异**已定位根因并修复**：`fused_sdpa_usable` 探针曾用默认生成器 `torch.randn`——先 seed 后进入后端上下文的调用（RVL studio.synth 的生产顺序）被探针消耗 RNG，图路径确定性偏移。修复=探针改私有 generator（QTT core.py、qtt_runtime、RVL accel.py 三处）。7/7 参数二分 + 2×2 加载器×上下文矩阵 + 3 次隔离复测全 EXACT（`rvl-work/param_bisect_probe.json`、`matrix2x2_probe.json`、`isolate_prompt_probe.json`）。
- 另一发现（如实记录）：与其它 GPU 任务**并发**时，官方路径自身也可能因 MIOpen find 模式（按时实测选算法）出现跨进程数值漂移——与图后端无关；生产为单用户串行 worker，不受影响；基准测试须独占 GPU（R1 全部正式数据满足）。
- MP4：`rvl-work/run-official3/output/S06.mp4` 与 `rvl-work/run-graph3/output/S06.mp4`（互为逐字节副本）；render.py 自带完整解码/帧数/音轨相关性校验通过（qa correlation≈0.9999）；工作台截图 `rvl-work/workbench_s06_official.png`。

## 5. 跨变体音频一致性（最终结论）

同 seed/同 profile/同批形态：official 与 rocm_graph **逐位一致**（8/8 行 + master + MP4 字节级）。批形态不同（官方 batch4 vs 图 batch1）时同 seed 输出不同（批形态改变采样流，预期行为，两侧均为官方质量）。

## 6. 运行/回滚

- 启用：设置 `RVL_TTS_RUNTIME=<Qwen3-TTS-ROCm>/runtime`（可用 `RVL_TTS_BACKEND=official` 一键回退；清除该变量 = 完全回到上游行为）。
- 用户启动/试听/观看路径不变（start.bat → 工作台）。
- gfx1151 等未验证平台：auto 自动 official，无需干预。
