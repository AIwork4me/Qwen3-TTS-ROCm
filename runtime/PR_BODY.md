# Runtime PR — qtt_runtime 1.1.0：Qwen3-TTS 图加速生产运行时包

## 是什么

`runtime/qtt_runtime`：从 QTT-GRAPH-1.1 科研成果提取的**最小稳定生产运行时**（纯 Python、实例级、可撤销）。对已加载的官方 `Qwen3TTSModel` 安装资格验证过的 HIP Graph 后端；官方调用不变。

## 为什么独立成 PR

科研分支（PR #3）承载全部实验/证据/诊断脚本（151+ 文件）；产品消费方只需要这一个目录。本 PR 只含 `runtime/`（core/select/attention/selftest/README），依赖 PR #3 的代码审阅结论（SOURCE_REVIEW_REPORT）与质量证据，不复制研究资产。

## 安全性（全部有真机证据）

- 仅在**精确验证的平台指纹**（gfx1100 / torch 2.12.0+rocm7.14.1 / HIP 7.14.60850 / transformers 4.57.3 / qwen-tts 0.1.1）上安装图后端——`auto` 与显式请求**都**过门禁；不匹配 → 官方路径或 `UnsupportedPlatform`。
- 请求级回退 = 整请求官方重跑 + RNG 恢复（同 seed 逐位一致，真机验证）。
- REJECTED 路径不可达：GQA 注意力（`allow_gqa` 显式研究旗标才可）、runtime 叠加（OPEN-1 守卫）。
- 100 请求稳定性 0 状态违规；10 次冷启动后显存完全释放。

## 使用

```python
from qtt_runtime import graph_backend
with graph_backend(tts, backend="auto") as sel:
    print(sel.backend, sel.reason)          # rocm_graph / verified platform: ...
    wavs, sr = tts.generate_voice_design(text=..., instruct=...)
```

自动验证：`.venv/Scripts/python.exe -m qtt_runtime.selftest [--gpu]`（CPU 6/6 通过；GPU 段含 auto 路径逐位一致）。

## 验收状态

gfx1100 = PRODUCTION QUALIFIED（Tier S 已验证工作负载）。gfx1151 未验证：`auto` 自动选官方路径；资格流程见 `reports/QTT-GRAPH-1.1/GFX1151_QUALIFICATION_REPORT.md`。已知限制见 `runtime/README.md` §已知限制。

## 证据索引

`reports/QTT-GRAPH-1.1/`：PRODUCTION_BACKEND_CONTRACT（行为合同）、QUALITY_GATE_REPORT、RUNTIME_STABILITY_REPORT、GFX1100_QUALIFICATION_REPORT、OPEN_ISSUES_CLOSURE、SOURCE_REVIEW_REPORT。
