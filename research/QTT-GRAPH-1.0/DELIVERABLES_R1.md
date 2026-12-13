# QTT-GRAPH-1.0 R1 — 交付物：兼容性矩阵 / 安装与回滚 / 产品集成 / gfx1151 复验指南 / 根因清单

> 适用范围：Windows Native ROCm，AMD Radeon RX 7900 XTX（gfx1100，24 GB），torch `2.12.0+rocm7.14.1`，
> HIP `7.14.60850`，transformers `4.57.3`，qwen-tts `0.1.1`，Python 3.12.16，模型 `Qwen3-TTS-12Hz-1.7B-VoiceDesign`
> 与 `Qwen3-TTS-12Hz-1.7B-Base`（bf16）。其它平台一律视为**未验证**。
> 性能与质量结论见 [REPORT_R1.md](REPORT_R1.md)。

## 1. Windows gfx1100 兼容性矩阵（全部为本机实测）

| 能力 | 状态 | 说明 | 证据 |
|---|---|---|---|
| HIP Graph capture / replay（基础算子、BF16 GEMM） | PASS | replay 与 eager 逐位一致；图内约 3.0 µs/节点（eager 约 5.1 µs） | `evidence/r3/verify_sdpa_math.json` T1/T2、`r3/mask_leak.json` |
| SDPA **MATH** 后端（eager 与图内） | PASS | 图内与官方路径逐位一致 | T5–T8 |
| SDPA **flash** 后端 | **PLATFORM_FAILURE** | plain eager 即 `hipErrorInvalidValue`，0/45 用例 | `evidence/r1/sdpa_eager_diag.json` |
| SDPA **mem-efficient** 后端 | **PLATFORM_FAILURE** | `No available kernel` / invalid argument，0/45 | 同上 |
| 官方 loader 默认配置 `attn_implementation="sdpa"`（B0） | **PLATFORM_FAILURE** | dispatcher 选到融合后端即失败；必须关闭融合后端才能运行官方模型 | `evidence/r2/B0_default_sdpa_FAIL.log` |
| Speech Tokenizer（内部也调用 SDPA） | PASS（需 MATH） | 同上，进程级关闭融合后端 | `evidence/r2/B2_eager_validation.log` |
| transformers **Eager** 注意力（B2） | PASS（可运行） | 更慢；与 B1 数值不同（不同算子序列） | `benchmark/h2h_summary.md`（B2 vs B1） |
| `torch.multinomial` 正确性 | PASS | 分布检验通过 | `evidence/r1/multinomial_diag.json` |
| 图内 RNG（graph-safe philox） | PASS | 与 eager 抽样逐个相同，eager 随机流不被 capture 扰动 | T3、`r3/rng_base_diag.json`、`r3/rng_order_diag.json` |
| transformers `StaticCache` 在图内 `index_copy_` | PASS | 层是惰性分配的，需先 `early_initialization()` | T5/T6 |
| 预建 4D 加性掩码绕过 `masking_utils.eager_mask` | PASS | `eager_mask` 在 capture 内做 H2D 标量拷贝会失败；4D 掩码原样透传，无需改安装目录 | T5–T8，`evidence/qg02/G08.stdout.log` |
| 官方 15 步 predictor 循环单图捕获 | PASS | 逐位一致 | T1/T2/T8 |
| 官方 talker 解码步（28 层）单图捕获 | PASS | 逐位一致，分桶容量 512/1024/2048 仍逐位一致 | T5/T6/T7/T8 |
| predictor + talker 融合单图（每帧一次 launch） | PASS | 逐位一致 | T7/T8、`r3/frames_diag.json` |
| 容量分桶与增长（256…8192） | PASS（kv≤~880 逐位一致） | 增长路径 == 单桶路径 == 官方（L1，511 帧） | `evidence/r5/verify_sampling.json` L1 |
| 超长文本（kv≳2048，桶宽≠精确长度） | **非逐位一致** | vd_long（198 s 音频）：官方 307 s → 图 114.7 s（2.67×），但 2470→2476 帧——大 kv 下 MATH SDPA 归约顺序随张量宽度变化，ULP 差异累积；Tier B / 待人工听审。默认 `exact_max_cap=2048`：超过即显式回退官方 | `benchmark/h2h_summary.json` vd_long |
| 容量超限 / 贪心 / beam / batch>1 | 显式回退 | `UnsupportedGraph` → 官方路径，原因写入 `stats["fallbacks"]` | 同上 L2 |
| Triton / Inductor GPU codegen / 本地编译器 | 不可用 | 环境中没有（`triton` 模块不存在、`has_triton()` 为 False、PATH 上无任何 C++/HIP 编译器），无法做算子融合；未尝试安装，遵守“不更换 ROCm 环境” | `evidence/r1/toolchain_probe.json` |
| `torch.nn.functional.rms_norm`（融合） | 可用但非逐位一致 | 快 5–6×，但约 25% 输出差 1 ULP → **未采用** | `evidence/r3/fusion_probe.json` A |
| 预计算 RoPE 查表 | 逐位一致 | 收益很小（~0.26 ms/帧），**未采用** | 同上 D |
| GQA 广播注意力（不展开 16 头 K/V） | **未合格** | 非逐位一致（logits max_abs≈0.2，KL≤2.5e-3）；且融合图输出依赖上一请求残留的 K/V | T5/T6、`r3/state_diag.json` |
| 图池显存（官方注意力） | 内存发现 | 约 3.2 MB / 缓存位置（每次 GEMM 调用在图池里各占一个 MIOpen workspace） | T6/T9 |
| gfx1151 / 其它 GPU | **未验证** | 见第 5 节 | — |
| Linux ROCm | 未验证 | — | — |

## 2. 安装与回滚

**安装：无需安装任何东西。** 运行时是纯 Python 包 `research/QTT-GRAPH-1.0/qtt/`，只调用环境中已有的
torch / transformers API；没有修改 transformers 安装目录、没有新增依赖、没有重新下载模型。

**启用**（对一个已加载的官方 `tts` 实例）：

```python
import sys; sys.path.insert(0, "research/QTT-GRAPH-1.0")
from qtt.select import graph_backend

with graph_backend(tts, backend="auto") as sel:      # auto: 已验证平台 → rocm_graph，否则 official
    print(sel.backend, sel.reason)
    wavs, sr = tts.generate_voice_design(text=text, instruct=instruct)   # 官方调用保持不变
```

**回滚：**

| 级别 | 操作 | 持久性 |
|---|---|---|
| 请求级 | 图无法服务（容量/贪心/beam/批处理）时自动回退官方路径，原因在 `sel.stats["fallbacks"]` | 自动 |
| 调用级 | `graph_backend(tts, backend="official")` 或不进入 `with` 块 | 退出 `with` 即恢复实例属性，无残留 |
| 进程级 | `ensure_runnable_attention()` 通过 **PyTorch 官方开关** 关闭了不可用的融合 SDPA 后端（进程内全局）；恢复：`torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)` | 仅当前进程 |
| 文件级 | 删除 `research/QTT-GRAPH-1.0/`（或直接不 `import`） | 无任何安装产物 |

未做且不需要做的事：monkeypatch、修改 `site-packages`、更换 ROCm / torch / transformers 版本、改变模型精度或采样配置。

## 3. 最小产品集成（独立后端）

`qtt/select.py` 提供四个后端名：`official`、`rocm_graph`、`hybrid_graph`、`auto`。

- `auto` 只在平台指纹（GPU 架构、torch、HIP、transformers、qwen-tts）与 `VERIFIED_PLATFORM` 完全一致时选择图后端，
  否则选择 `official` 并给出原因；未通过门禁的配置（GQA 注意力）列在 `DISABLED` 中，`auto` 永不启用。
- 拦截方式是**实例级**的：`talker.generate` / `code_predictor.generate` 以实例属性覆盖并在退出时删除，
  `_sample` 的交接通过仅属于该实例的临时子类完成；没有任何全局补丁。
- 与上游 faster-qwen3-tts（冻结提交 `b35fdc7d…`）的关系：只借鉴了“predictor 整段捕获”的思路，未安装其代码
  （其依赖栈与本环境冲突）；本运行时直接复用官方模块与官方 HF `_sample` 的算子顺序，因此可以做到逐位一致。

## 4. 失败根因清单

| 现象 | 根因 | 类别 | 处理 |
|---|---|---|---|
| B0（官方默认 sdpa）无法生成 | flash / mem-efficient 后端在 plain eager 即失败 | PLATFORM_FAILURE | 关闭融合后端 → B1 |
| 上一会话 G08 “talker 图无法捕获” | `eager_mask` 在 capture 内 `torch.tensor(0.0, device=cuda)` | 模型库兼容性 | 预建 4D 掩码（已验证逐位一致），无需展开层循环 |
| 上一会话 G05/G07 无 JSON | 测试脚本维度写错 | 测试脚本错误 | 改用真实模型验证 |
| 上一会话 G06/G10 “RNG FAIL” | 检验设计错误（近确定分布、dof 错、重叠指标算在参考自身上） | 测试脚本错误 | T3 / rng_base / rng_order 重测通过 |
| 融合图与官方从第 0 帧起不同（修复前） | 运行时用 `subtalker_*` 作为 predictor 生成配置的参数名，实际回退到 checkpoint 默认采样参数 | 运行时 bug（已修复） | 映射为官方嵌套调用的 `do_sample/top_k/top_p/temperature` |
| 图步骤导致官方顶层 `generate` 报 IndexError / 维度不符 | 图步骤返回 1-D codec ids、4-D hidden | 运行时 bug（已修复） | 按 `[B,16]` / `[B,1,H]` 返回 |
| `begin()` 在首次 update 前崩溃 | StaticCache 层惰性分配 | 运行时 bug（已修复） | `early_initialization()` |
| 脚本退出后进程挂起数分钟 | Windows 上 `os._exit` 仍会执行 ROCm 运行时的 DLL 卸载 | 平台行为 | `hard_exit()`（TerminateProcess） |
| 掩码区写入 NaN 后 GPU multinomial 卡死 | NaN 经 `0×NaN` 传播 | 实验事故（仅诊断中） | 不再向缓存写 NaN |
| “双图组合”不逐位一致 | 先捕获 predictor 图再捕获步图后，predictor 图 replay 的抽样与 eager 不同；算子级微测试无法复现 | **未定位** | 设计上规避：predictor 单图只在步图之后惰性捕获 |
| GQA 融合图依赖上一请求残留 K/V | 隐藏行无 inf/NaN；孤立微测试对有限垃圾行精确免疫 | **未定位** | 不采用 GQA 注意力 |

## 5. gfx1151 复验指南（gfx1100 的结果不能当作 gfx1151 的 PASS）

在 gfx1151 机器上按顺序执行（仓库根目录，模型已放在 `models/`）：

1. 指纹：`.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'research/QTT-GRAPH-1.0'); from qtt.select import platform_info, verification; print(verification())"`
   → 预期 `verified_platform: False`，`auto` 应选择 `official`。
2. SDPA 定性：`python research/QTT-GRAPH-1.0/scripts/diag_sdpa.py` → 看 flash / mem-efficient / math 各自可用比例。
3. 图运行时验证：`python research/QTT-GRAPH-1.0/scripts/verify_graph.py --attn sdpa_math` → T1–T9 必须全部 `OK`。
4. 端到端逐位一致：`python research/QTT-GRAPH-1.0/scripts/diag_frames.py` → 五个后端 `equal_official` 均为 `True`。
5. 采样/长文本：`python research/QTT-GRAPH-1.0/scripts/verify_sampling.py` → `VERDICTS` 全 `true`。
6. 性能与真实音频：`bash research/QTT-GRAPH-1.0/scripts/run_formal_chain.sh` → `benchmark/h2h_summary.md`。
7. 仅当 3–5 全部通过，才把新的指纹加入 `qtt/select.py` 的 `VERIFIED_PLATFORM`。显存更小的机器（如共享内存的 APU）
   注意默认 `exact_max_cap=2048` 是**逐位一致**的上限（更大桶在超长文本上会偏离官方，见矩阵）；
   显存更小的机器应进一步调低（如 1024），超过上限会显式回退官方路径。

任何一步失败：保留日志到 `evidence/`，该平台保持 `official`，不要据 gfx1100 的结论放宽门禁。

## 6. 修订记录

| 提交 | 内容 |
|---|---|
| `23a8cd3` | R0 恢复检查点：完整性审计、ledger 修复、删除损坏的临时补丁 |
| `05c22bc` | R1–R4：图运行时、T1–T9 验证、逐位一致证据、ledger R3/R4 |
| （后续） | R5–R8 采样/长文本/质量/正式基准、QG02 闭环、本交付物与最终报告 |
