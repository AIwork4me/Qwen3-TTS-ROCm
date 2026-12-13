# QTT-GRAPH-1.1 — 用户验收指南（Alex Zhang）

本 Mission 的全部工程与验证工作已由本会话完成并留证。**剩余的只有真正需要你本人完成的事项**——已压缩为最小高价值集合（约 20 分钟）。

## 1. 声音听审（约 11 分钟）— 最重要

双击打开：`C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\artifacts\QTT-GRAPH-1.0\listening_v2\index.html`

1. **盲听 2 对**（vd_long 超长文本，唯一非逐位一致的加速样本）：答偏好/自然度/术语/漏读/音色一致性。
2. **官方声音抽检 4 段**（VoiceDesign ×2 + Base ICL ×2）：自然度、术语发音、**是否达到发布标准**。
3. 点「导出我的作答」保存 `listening_answers.json` 交回。

判定语义：①决定超长文本加速（Tier B）是否保留为研究选项；②决定 F01 声音资产是否达标——都**不影响**已验证平台默认加速路径（其与官方逐位一致，声音就是官方声音）。

## 2. S06 视频实看（约 2 分钟）

- 官方基线成片：`C:\Users\Rocm\Desktop\Qwen-TTS\rvl-work\run-official\output\S06.mp4`
- 图后端成片：`C:\Users\Rocm\Desktop\Qwen-TTS\rvl-work\run-graph\output\S06.mp4`
- 工作台（真实波形/时间轴/事件检查器）：`rvl-work\run-official` 下启动方式见 RVL_INTEGRATION_REPORT；或直接看截图 `rvl-work\workbench_s06_official.png`。

请在手机上实际观看其中一个 MP4（发布前审阅）。两片旁白为同 seed 不同采样形态（官方批处理 vs 图单条）——**音质均为官方质量**，听感应无差别；如需逐位一致的成片对，可用相同批形态重跑（一条命令，见下）。

## 3. gfx1151 真机验证（当你有 8060S 机器时，约 30 分钟）

在 8060S 机器上（Qwen3-TTS-ROCm 仓库根目录、.venv 与 models/ 就绪）：

```bash
bash research/QTT-GRAPH-1.1/scripts/gfx1151_qualify.sh
```

任一步失败即停止（不要放宽门禁）；全部通过后把实测指纹加入 `runtime/qtt_runtime/select.py` 的 VERIFIED_PLATFORM 并提交。在那之前，8060S 机器上 RVL 自动走官方路径（无需任何操作）。

## 4. PR 审阅与合并（最终决策）

三个 Draft PR（发布后 URL 见 FINAL_REPORT_CN）：
1. **研究 PR #3**（Qwen3-TTS-ROCm）：QGC00–QGC16 全部修订与证据——已满足科研封存条件，你确认后可转 Ready for Review。
2. **Runtime PR**（同仓库）：`runtime/qtt_runtime` 生产包（可独立审阅/合并）。
3. **RVL 集成 PR**（ROCm-Visual-Lab）：可选加速后端 + 干净 Windows 媒体兼容。

合并由你决定；不自动合并 main。

## 5. 日常使用（产品视角）

- RVL 生成旁白：默认 `auto`——已验证平台自动加速（选择原因/回退数在 process.log 与 audio 行 JSON）；未验证环境自动官方路径。
- 一键回退：`RVL_TTS_BACKEND=official`；完全移除：清除 `RVL_TTS_RUNTIME`。
- 长 Voice Description 不会被截断（实测 4,000 字符完整服务）。
