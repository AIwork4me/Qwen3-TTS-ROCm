# QGC03 — Bounded Source Code Review（Draft PR #3 生产运行时）

审阅范围（有界）：`research/QTT-GRAPH-1.0/qtt/`（core.py 744 行、select.py、attention.py、__init__.py、trace.py）+ 直接服务生产路径的脚本（bench_h2h.py、summarize_h2h.py、fill_report.py、make_ab_page.py）。科研报告类文档不在本轮重点。全部结论基于逐行阅读 + 真机复验；修复均已附回归测试。

## 1. 缺陷清单与处置

### P0（已修复 + 回归测试）

| # | 缺陷 | 位置 | 影响 | 修复 |
|---|---|---|---|---|
| P0-1 | `verification()` 中 `all(not diff.values())`：`not` 作用于整个 values view，`all(bool)` 必抛 `TypeError`——**该函数在任何需要工作的场合都会崩溃**，从未被真正执行过 | `select.py:61` | 平台验证从未实际运行；gfx1151 指南第 1 步会直接崩 | 改为 `not diff`；测试覆盖 匹配/不匹配/空值 三态 |
| P0-2 | `platform_info()` 用 `getattr(qwen_tts, "__version__", "")` 取版本，本环境 qwen_tts 模块无该属性 → 指纹恒为 `""` ≠ `"0.1.1"` → **`auto` 在已验证机器上也永远选 official**（R1 报告「auto→rocm_graph」与实现不符） | `select.py:54` | 产品永远不加速（fail-safe 方向，但产品目标落空） | 改用 `importlib.metadata.version("qwen-tts")`；真机复验指纹全匹配 |
| P0-3 | 显式 `backend="rocm_graph"/"hybrid_graph"` **不做平台检查**（"explicitly requested" 直接装图）→ 未验证平台可被显式请求绕过质量门禁（违反 QGC12「显式请求也不得无提示绕过」） | `select.py` graph_backend | 未验证平台上静默跑未合格图路径 | 新增 `UnsupportedPlatform`：非验证平台上显式图后端一律拒绝；`research=True` 显式研究覆盖并在 reason 中标注 |

回归：`research/QTT-GRAPH-1.1/tests/test_select_gate.py` — 9/9 PASS（真机 .venv）。

### P1（已修复 + 待 QGC08 真机验证）

| # | 缺陷 | 位置 | 影响 | 修复 |
|---|---|---|---|---|
| P1-1 | `_loop` 中途 bucket 增长超 `exact_max_cap` 抛 `UnsupportedGraph` → `_generate` 整体重跑官方路径，但**图 replay 已消耗的 philox RNG 不恢复** → 回退结果与同 seed 纯官方运行**不逐位一致**（R1「容量超限显式回退官方」只验证了音频完整，未验证同 seed 一致性） | `core.py` `_generate` | Tier S 同 seed 一致性主张在「中途回退」请求上不成立 | 进入 `_loop` 前 snapshot `torch.cuda.get_rng_state(dev)`，回退重跑前恢复；`stats["fallback_rng_restored"]` 计数。真机验证在 QGC08 脚本（hint_frames 制造中途增长 → 对比纯官方同 seed codes/PCM） |
| P1-2 | `rt.install()` 中途异常（第二个补丁失败）时异常直接传播，半装补丁不回收 | `select.py` graph_backend | 实例可能残留部分拦截 | install 包 try/except → `rt.remove()` 后 re-raise |

### P2（接受并记录，不阻塞）

1. **线程模型**：`_handover` 临时替换 `tk.__class__`、runner 状态按请求重绑——**非线程安全**。RVL TTS 运行于单线程 subprocess worker，产品契约（QGC12）明确「单 worker 串行调用」为准入条件。`remove()` 恢复路径已核对（pred.generate 还原保存的原函数；tk.generate 删除实例属性回退类属性；`_handover` finally 还原类）。
2. **进程级 SDPA 开关不回退**：`ensure_runnable_attention()` 通过官方 PyTorch 开关禁用本机不可用的融合后端，且退出 `with` 后不恢复——这是设计（官方路径自身也需要 MATH；探针确认融合后端可用时不做任何修改）。契约：TTS 必须运行在隔离 worker 进程（RVL 已如此），不污染产品主进程。
3. **GPU 显存生命周期**：图 + StaticCache 属于 GraphRuntime；runtime 不 `remove()` 也不释放。契约：runtime 生命周期绑定模型实例与 worker 进程；worker 退出释放（QGC09 冷启动循环验证）。
4. **predictor EOS 拒绝**：若 predictor 配置带 EOS（本模型无），每次请求回退并记录——行为正确（fail-safe）。
5. **TRAIL_CAP=8192**：trailing text 超限 → UnsupportedGraph → 回退（有记录）。
6. **捕获失败**：非 UnsupportedGraph 的捕获异常向上传播给 worker（错误可见、不静默）；半构建 runner 由 GC 回收，不污染已捕获图。RVL worker 的 GPU 错误标记接管（app.py gpu_markers）。
7. **`_capacity` 超 8192 桶的 64 对齐**：随后被 exact_max_cap 守卫拦截 → 回退；一致。
8. **GQA attention 注册**：全局注册表下私有名 `qtt_gqa`，仅捕获期间经实例 config 选择，退出恢复；生产 `step_attention="auto"`（→ official exact），`DISABLED` 列出且 auto 永不启用（保持）。

## 2. 正确性核对（逐项，结论=代码路径 + 已有证据）

- **张量 shape/dtype/device/stride**：predictor 循环逐步使用官方 `prepare_inputs_for_generation` 等价的 cp/position_ids（预计算张量与官方形状一致）；talker 步按官方 decode 分支形状（`[B,16]` codec ids、`[B,1,H]` hidden）。端到端同 seed codes+PCM 逐位一致（121 条正式记录 6/6+4/4）是最高强度验证。
- **图静态地址 / 输入缓冲区**：`in_buf.copy_`、`forced_buf.copy_`、`begin()` 全量重绑（l0/ctrl/hidden/rope_delta/trail/t_max/KV 拷贝）；replay 前状态完备（R5 S1–S6、determinism_diag）。
- **KV position**：`ctrl[1]=l0+k`，mask `kp<=pos`；与官方 cache_position 对齐（L1 teacher-forced 465/465 + 分桶 512/1024/2048 逐位一致）。
- **采样参数映射**：`subtalker_*` → 嵌套 `do_sample/top_k/top_p/temperature`（R3 修复后的映射；frames_diag_BEFORE_fix 存档了错误版本证据）。
- **EOS / max_new_tokens**：`_draw` 与 HF `_sample` 逐行对应（pad 处理、unfinished 逻辑）；`max_length-1` 帧数估计（C4）。
- **Attention Mask**：4D 加性掩码绕过 `eager_mask` H2D（C1）；值与官方相同（0 / finfo.min）。
- **返回值兼容**：`GenerateDecoderOnlyOutput(hidden_states=((层元组), codec_ids)…)` 与官方顶层 generate 约定一致（C3）。
- **RNG**：capture 用 `fork_rng`（eager 流不受扰动）；图内 philox 与 eager 抽样一致（rng_base/rng_order + S1/S2）；本报告 P1-1 修复中途回退缺口。

## 3. 产品风险核对（任务书清单）

| 风险 | 处置 |
|---|---|
| 错误配置被误判为已验证 | P0-2/P0-3 修复后指纹真实生效；QGC12 契约再叠加 runtime 版本与模型 revision |
| 依赖升级后自动启用旧图 | 指纹含 torch/HIP/transformers/qwen-tts 版本（现在真的会比对）；升级即 mismatch → official |
| 输入超范围 | 容量/TRAIL/beam/batch 显式 UnsupportedGraph → 回退（RNG 已恢复） |
| 切换音色/词典/连续多 Beat/实例复用 | `begin()` 全量重绑 + QGC09 百次请求与 A→B→A 隔离实测 |
| 模型卸载重载 | runtime 绑定实例；worker 进程模型即卸载（QGC09 循环实测） |
| 部分捕获成功后失败 | 异常上抛可见；无半装补丁残留（P1-2） |
| 退出挂起 | `hard_exit` 仅由脚本/worker 显式调用，运行时自身不终止进程（QGC09 治理） |

### 追记（QGC15 发现的第 4 个 P0，已修复）

**P0-4**：`fused_sdpa_usable()` 平台探针用默认生成器 `torch.randn` 构造测试张量——**消耗调用方 CUDA RNG**。「先 `torch.manual_seed` 再进入 `graph_backend`」的调用（RVL studio.synth 的生产顺序）图输出确定性偏移（同 seed 不再逐位一致）。R1 基准的顺序是「install → seed」故从未触发——这正是「隔离测试通过而真实产品负载暴露缺陷」的又一实例（参见 [[qtt-e2e-bitexact-testing]] 记忆）。修复：探针改用私有 `torch.Generator`（research `qtt/core.py`、生产 `qtt_runtime/core.py`、RVL `accel.py` 三处同步）。验证：7/7 参数二分、2×2 加载器×上下文矩阵、隔离探针 ×3、S06 A/B 8/8 行 + master.wav + **整片 MP4 逐字节一致**。QGC03 审阅当时未能发现（探针副作用不在被审调用图的静态语义里），如实记录。

## 4. 结论

生产运行时核心逻辑（图捕获/重放/回退/RNG/清理）在修复 3×P0 + 2×P1 后达到生产准入的代码质量要求；全部修复带回归测试；P2 项以契约方式固化到 QGC12。R1「auto 在已验证平台选图后端」的声明在修复后才真实成立——旧代码从未满足该声明（此前无 GPU 端到端 auto 路径验证，QGC10 补）。
