# qtt_runtime — Qwen3-TTS 图加速生产运行时（QTT-GRAPH-1.1 / QGC13）

- 版本：**1.1.0**
- 来源：`AIwork4me/Qwen3-TTS-ROCm`，commit `SOURCE_COMMIT`（见 `qtt_runtime/__init__.py`，发布时固定）
- 行为契约：`reports/QTT-GRAPH-1.1/PRODUCTION_BACKEND_CONTRACT.md`
- 质量/资格证据：`reports/QTT-GRAPH-1.1/`（QUALITY_GATE / RUNTIME_STABILITY / OPEN_ISSUES_CLOSURE / GFX1100_QUALIFICATION）

## 它是什么 / 不是什么

是：一个**纯 Python、实例级、可撤销**的加速层——对已加载的官方 `Qwen3TTSModel` 实例在 `with` 块内把已资格验证的 HIP Graph 后端装上去，官方调用（`generate_voice_design` / `generate_voice_clone` / `create_voice_clone_prompt`）保持不变。
不是：不修改模型权重、不修改 site-packages、不安装依赖、不引入新的采样或精度、不含研究资产（benchmark/诊断脚本不入本目录）。

## 兼容矩阵（唯一已验证平台）

| 项 | 值 |
|---|---|
| OS / GPU | Windows 11 / AMD gfx1100（RX 7900 XTX, 24 GB） |
| torch / HIP | 2.12.0+rocm7.14.1 / 7.14.60850 |
| transformers / qwen-tts | 4.57.3 / 0.1.1 |
| 模型 | Qwen3-TTS-12Hz-1.7B-VoiceDesign 与 -Base（bf16，本地快照哈希见质量门禁） |
| 质量 | F4/F5/F2 在已验证工作负载上同 seed codec+PCM **逐位一致**（Tier S）；超长文本（kv>2048 桶）为 Tier B（非逐位）并默认显式回退官方 |
| 其它平台 | **未验证** → `auto` 自动选择 official； gfx1151 资格流程见 `reports/QTT-GRAPH-1.1/GFX1151_QUALIFICATION_REPORT.md` |

## 安装

无需安装。消费方（ROCm Visual Lab）以固定 commit 引用本目录：

```python
import sys
sys.path.insert(0, r"<path-to>/Qwen3-TTS-ROCm/runtime")   # 或 vendored 副本
from qtt_runtime import graph_backend
```

## 使用

```python
with graph_backend(tts, backend="auto") as sel:      # 已验证平台 -> rocm_graph；否则 official
    print(sel.backend, sel.reason)                   # 写入生成证据/任务日志
    wavs, sr = tts.generate_voice_design(text=spoken_text, instruct=voice_description)
    # sel.stats: fallbacks / capture_ms / replays / hybrid_decisions / fallback_rng_restored
```

## 回退与回滚

- 请求级：图不可服务（容量>2048 KV / greedy / beam / batch>1）→ **整请求官方路径**，RNG 恢复保证同 seed 逐位一致；原因在 `sel.stats["fallbacks"]`。
- 调用级：退出 `with` 块即恢复实例（无残留补丁）。
- 进程级：SDPA 开关仅当融合后端实测不可用时设置（worker 进程内，官方路径自身所需）。
- 文件级：删除/不引用 `runtime/` 目录即可，零残留。

## 自动验证

```
.venv/Scripts/python.exe -m qtt_runtime.selftest          # CPU：选择器门禁回归
.venv/Scripts/python.exe -m qtt_runtime.selftest --gpu    # + 真机 auto 路径逐位一致
```

## 已知限制（如实）

1. 加速档位仅覆盖「已验证平台 + 采样生成 + batch=1 + 默认采样 + KV≤2048 桶」；超出即回退官方（正确性优先）。
2. 非线程安全：单 worker 串行调用（契约）。
3. 图/静态缓存显存随桶数累积（本机实测峰值 5.82 GB；worker 退出完全释放）。
4. 超长文本图路径（Tier B）非逐位一致：默认禁用（exact_max_cap=2048 显式回退），不入生产。
5. Windows 上 ROCm DLL 卸载可能慢/挂（本次 10 次冷启动实测正常退出 ~15 s 完成）；受控 `hard_exit` 仅限自有 worker。
6. OPEN-1/OPEN-2 未解根因已由结构性约束隔离（禁止叠加 runtime / GQA 拒绝），详见 OPEN_ISSUES_CLOSURE.md。
