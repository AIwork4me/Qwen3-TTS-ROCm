# QGC12 — Production Backend Contract（生产后端选择、安全回退与禁用机制）

实现载体：`runtime/qtt_runtime/`（QGC13 打包的生产运行时；行为与本契约一致）。本契约是 ROCm Visual Lab 消费该运行时的唯一接口规范。

## 1. 公开后端与语义

| 后端名 | 语义 | 质量档 |
|---|---|---|
| `official` | 未经修改的官方执行路径（本平台经官方 PyTorch 开关将 SDPA 落到 MATH——这是**实际可运行**的官方路径；官方默认 B0 在本栈为 PLATFORM_FAILURE，故 official fallback 语义 = B1 形态，不是盲目 B0） | 官方基线 |
| `rocm_graph` | F4 融合单图（每帧一次 replay；predictor 15 步 + talker 步整体捕获） | Tier S（已验证范围） |
| `hybrid_graph` | F5（短请求仅 predictor 图；≥盈亏平衡帧数或图已在时用融合图） | Tier S（已验证范围） |
| `auto` | 按下述算法选择 | — |

F2（predictor 单图）为 hybrid 的内部路径，不单独暴露为公开 API（可作显存受限的独立选项，需另行资格验证后开放）。

## 2. `auto` 选择算法（可审计，每步留痕）

1. 采集真实平台指纹（`platform_info()`：gfx / GPU 名 / torch / HIP / transformers / qwen-tts 版本，importlib.metadata 级）。
2. 与 `VERIFIED_PLATFORM` 逐字段比对；**任一不匹配 → `official`**，mismatch 字段与理由写入 `Selection.reason`。
3. 匹配 → 按正式实测选择 `rocm_graph`（F4；本机快于或等于 F5 且更简单）。
4. 请求级不满足图条件（容量 > exact_max_cap、greedy、beam、batch>1、TRAIL 超限、叠加 runtime）→ `UnsupportedGraph` → **整请求官方路径重跑**，原因记入 `stats["fallbacks"]`；图已消耗的 RNG 状态在重跑前恢复（同 seed 逐位一致保持，QGC08 B1 真机验证）。
5. 显式请求 `rocm_graph`/`hybrid_graph`：**同样必须过平台门禁**——不匹配时抛 `UnsupportedPlatform`（不静默装图）；研究场景可显式 `research=True` 覆盖，reason 标注 RESEARCH OVERRIDE。
6. 选择原因、fallback 次数、实时倍率等信息由消费方（RVL）写入任务日志/折叠高级信息。

## 3. 平台指纹字段（最小充分集）

| 字段 | 纳入理由 |
|---|---|
| gfx 架构（gfx1100） | 图捕获语义/驱动行为随架构变化 |
| torch 版本（2.12.0+rocm7.14.1） | SDPA 调度器、图池、StaticCache API |
| torch.version.hip（7.14.60850） | HIP runtime 行为（DLL 卸载、图语义） |
| transformers（4.57.3） | generate/_sample/attention_mask 透传行为 |
| qwen-tts（0.1.1） | 模型 API 与采样默认值 |
| 运行时版本（qtt_runtime.__version__）+ 模型快照哈希 | 运行时/模型升级后不得沿用旧资格（消费方在生成证据中记录） |

不纳入：OS 补丁号、驱动小版本、GPU 名称字符串（同 gfx 不同 SKU 不因名称阻塞；gfx+torch+hip 已覆盖行为差异维度）。**新增平台必须走 QGC11 类型的完整资格验证后才可加入 VERIFIED_PLATFORM。**

## 4. 进程级 SDPA 设置（`ensure_runnable_attention`）

- 行为：仅在**探针实测**融合 SDPA（flash/mem-efficient）不可执行时，通过 **PyTorch 官方开关**（`torch.backends.cuda.enable_flash_sdp(False)` 等）将其关闭，使调度落到 MATH；融合后端可用时不做任何修改。
- 范围：**进程级全局**（官方 PyTorch 语义），不随 `with` 块退出恢复——官方路径自身也需要 MATH（本平台）。
- 原始状态/退出/异常恢复：不修改任何非官方全局；探针异常视为不可用（fail-safe 到 MATH）。
- 对同进程其他模型的影响：会同样影响其它 SDPA 消费者 → **契约：TTS 必须运行在隔离 worker 子进程**（RVL 现有 subprocess 架构满足）；禁止在产品主进程/其它 AI 应用进程内启用图后端。
- 不默认启用任何未经验证的融合 SDPA。

## 5. 禁用机制（不可绕过清单）

| 禁用项 | 机制 | 绕过路径审查 |
|---|---|---|
| GQA 广播注意力（OPEN-2） | `step_attention='gqa'` 无 `allow_gqa=True` 即抛 `UnsupportedGraph`；select 公开 API 不暴露该参数 | 无生产可达路径（QGC07 A3 真机验证） |
| Tier B 超长图路径 | `exact_max_cap=2048`（KV 容量上限）；超限请求显式回退官方 | 显式调大 exact_max_cap 属研究行为，产品契约禁止 |
| 未验证平台自动启用 | auto 指纹门禁（P0-2 修复后真实生效） | 显式请求也被 `UnsupportedPlatform` 拒绝（P0-3） |
| 不安全捕获组合（OPEN-1） | 同实例叠加 runtime → `UnsupportedGraph`；一进程一后端 | 生产单 worker 单后端满足 |
| greedy/beam/batch>1 | `UnsupportedGraph` → 官方重跑 | — |

研究模式与生产模式区分：`research=True` 与 `allow_gqa=True` 是**默认拒绝**的显式研究旗标（仅平台资格验证/有界诊断可开启，且开启后 reason 会标注 RESEARCH OVERRIDE）；ROCm Visual Lab 的集成层（`accel.py`）不暴露这两个参数，消费方代码无法触达。

## 6. 回退语义（QGC08 验证）

- 回退 = **整请求**在官方路径重新生成：不重复拼接已生成音频、不遗漏、不混用缓存、部分图输出永不作为最终输出。
- RNG：图 replay 消耗的 philox 状态在重跑前恢复 → 同 seed 与纯官方运行**逐位一致**（B1 真机验证；stats 记 `fallback_rng_restored`）。
- 回退原因逐条记录于 `stats["fallbacks"]`（消费方持久化）。
- 严重设备错误（hipError 非法访存等）：不假定 context 健康——worker 进程失败退出，由上层（RVL subprocess 架构）重建干净 worker；不做同 context 继续推理。
- 模型/运行时生命周期：runtime 绑定模型实例；worker 进程退出即释放（QGC09 冷启动循环验证）。

## 7. 消费方义务（RVL 侧）

1. TTS 全部在 subprocess worker 内执行（现有 `app.run()` 架构）；worker 结束前 flush 产物/日志后使用运行时提供的受控退出（见 QGC09 报告的正常/受控退出对比）。
2. 生成证据（spec/row）必须记录：实际后端、runtime 版本、选择原因、fallback 次数与原因、seed、采样参数、模型 revision——已有索引机制直接扩字段。
3. 缓存策略：**Tier S（逐位一致）后端与官方共享缓存**（同一 seed+参数+输入 → 同一 PCM，哈希一致，QGC01/QGC04 证明）；**非逐位一致后端不得继承已批准 WAV 的审阅状态**（RVL 现有 review 字段按 spec 哈希绑定，天然满足——但后端属于 spec 输入时必须进哈希）。本契约建议：后端不进缓存键（Tier S 等价性成立时），但**进生成证据**；一旦启用任何 Tier B 后端（研究用途），该后端必须进缓存键。
4. 不得因接入加速后端删除/作废用户已批准的 WAV。
5. 长 Voice Description（999/4000 字符实测）：完整保留、由图路径按资格服务或显式回退（QGC08 B4 验证）；**不得**为图加速重新引入应用层字符上限。
