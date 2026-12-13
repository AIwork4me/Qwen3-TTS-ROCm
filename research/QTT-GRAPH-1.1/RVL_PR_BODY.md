# feat: 可选加速 TTS 后端（auto，安全回退）+ 干净 Windows 媒体兼容

PRD version / baseline commit: Lite 2.3.1 / 远端 main 快照（codeload 2026-12-12）
Implementation HEAD: 本分支 HEAD（feat/tts-accelerated-backend）
RVL stage: RVL03R 旁路增强（不改产品工作流）
R/A coverage: R02（本地 VoiceDesign 合成，加速后端可选）、R13/R14（资产导入与重新生成不变）

## What changed and why

消费 QTT-GRAPH-1.1 科研成果（Qwen3-TTS-ROCm `runtime/qtt_runtime` 1.1.0，gfx1100 生产合格）：

1. **`accel.py`（新）**：Narration Production 的可选加速层。`RVL_TTS_RUNTIME` 指向运行时目录后，worker 内对已加载模型安装 `auto` 后端（已验证平台 → HIP 图加速；否则官方路径，**绝不跑未合格图**）。选择原因/运行时版本/回退计数写入每条音频行 JSON（`tts_backend…` 字段）与 process.log（`TTS backend:` 行）——不新增任何界面。
2. **`voice.py`**：模型加载前 `accel.prepare_attention()`——本机（gfx1100）融合 SDPA 后端在 eager 即坏，用官方 PyTorch 开关切到 MATH；无运行时依赖也生效（官方路径自身可运行的必要修复）。探针内联，未装运行时的机器不受影响。
3. **`studio.py`**：
   - synth/design 在 `accel.accelerate` 下执行；
   - 图后端服务时 produce 批大小自动 1（图仅 batch=1 资格；原批 4 会整体回退官方——已在 S06 实测中观察并如实记录），`RVL_TTS_BATCH` 可覆盖（实验用）；
   - `RVL_TTS_SEED` 可选固定 seed（可复现运行）；
   - DEMO 引用兼容 PRD 2.3.x（上游 main 在 2.3.1 下 import 即崩，已修）。
4. **`media.py`（新）+ `render.py`**：ffmpeg 经 `RVL_FFMPEG`/PATH/`imageio-ffmpeg` 解析；ffprobe 缺失时 Python 等价回退；Playwright 自带 Chromium 缺失时回退系统 Edge/Chrome。本机（无系统 ffmpeg/ffprobe、无下载的 Chromium）全管线实测跑通。

## 不变的东西

用户操作流（导入 Markdown/词典/描述 → 生成旁白 → 预览/导出）、display_text/spoken_text 分离、长文本无损导入（Voice Description 999/4000 字符实测由图路径完整服务，无应用层上限）、音频采样数主时钟、单 Beat 重生成/整片重生成、已审阅音频缓存（Tier S 后端与官方逐位一致 → 共享缓存；后端不进缓存键，用户已批准 WAV 不失效）、旧版回退。

## Actual Windows environment / GPU

Windows 11 / RX 7900 XTX (gfx1100) / torch 2.12.0+rocm7.14.1 / HIP 7.14.60850 / qwen-tts 0.1.1；`runtime/qtt_runtime` 来自 Qwen3-TTS-ROCm 固定 commit（见 qtt_runtime.SOURCE_COMMIT）。

## Reproduction commands

```bash
# 官方（上游行为）
RVL_TTS_BACKEND=official python <worker>
# 自动（默认；已验证平台加速）
RVL_TTS_RUNTIME=<Qwen3-TTS-ROCm>/runtime python <worker>
# S06 三变体实测驱动见 Qwen3-TTS-ROCm/reports/QTT-GRAPH-1.1/RVL_INTEGRATION_REPORT.md
```

## Actual WAV / MP4 evidence

S06 四 Beat × {官方批4 / 官方单条 / 图单条} 三变体完整生产：`rvl-work/run-{official,official1,graph}/output/S06.mp4`（SHA256 见 ARTIFACT_MANIFEST.json）；行级后端/回退记录在各自 `audio/index.json`；工作台截图 `rvl-work/workbench_s06_official.png`。渲染 QA（帧数/解码/音轨相关性 0.9999+）全部通过，review=PENDING_HUMAN。

## Test and acceptance results（修复后干净复测）

- 同形（单条）TTS：官方 64.1 s → 图 26.1 s（**2.46×**，0 回退，8/8 行图服务）；produce+timeline 80.8→43.0 s（1.88×）
- **跨后端逐位一致**：8/8 行 WAV 哈希相同 → master.wav/SRT/**整片 S06.mp4 逐字节一致**（含 RNG 安全探针修复：平台探针曾消耗默认 CUDA RNG，已改私有 generator——本 PR accel.py 与上游 runtime 同步修复）
- 官方批 4 形态仍快于图单条（短 Beat 固定成本主导）；图收益主场为长旁白与单 Beat 重生成（正式基准 3.1–3.3×）
- gfx1151 等未验证平台：auto 自动官方路径（无需干预）
- 已知限制：图后端不服务 batch>1（集成层自动降级单条）

## Requested review / next minimal action

ChatGPT 源码/证据审阅；用户在真机听审 S06 旁白与观看 MP4 后决定合并。合并不自动；建议先合 Qwen3-TTS-ROCm 的 runtime PR（本 PR 的固定依赖）。
