# QGC07 — OPEN-1 / OPEN-2 Bounded Closure

证据：`research/QTT-GRAPH-1.1/evidence/qgc07_qgc08.json`（+ `.log`、`qgc08_b1_midloop.log`）；R1 原始证据 `evidence/r3/twograph_diag.json`、`state_diag.json`、`cache_inspect.json`、`mask_leak.json`。GPU 诊断预算：约 25 分钟（< 90 分钟上限），无继续追查的根因线索消耗。

## OPEN-1（双图组合采样偏离）— 设计规避 + 结构性防护，根因未解（如实记录）

**现象（R1 证据复核）**：`twograph_diag.json` 中复现非逐位一致的是变体 **Y**（同一进程内：pred_graph runtime 与 talker_graph runtime **叠加安装**生成后，再以第三个 full_graph runtime 捕获新步图）——8 帧仅 3 帧一致；而 X（步图捕获后惰性捕获 predictor 单图的使用顺序）与 Z（同进程 pred.replay vs eager 定输入）均逐位一致。R1 文档表述「先捕 predictor 单图再捕步图导致偏离」与该证据的组合条件不完全一致——**触发条件实为叠加 runtime / 重复异构步图捕获**，算子级微测试无法复现（R1 已证）。

**本次处置（不宣称根因已解）**：
1. **结构性约束（新代码，已验证生效）**：`GraphRuntime.install()` 检测同实例已有 runtime → 抛 `UnsupportedGraph`（`qtt/core.py`）。复现该偏离所必需的叠加配置现在**无法进入任何支持路径**；`remove()` 后再装合法。
2. **生产可达序列逐位一致验证（真机）**：
   - seq1 `pred_graph → remove → full_graph`：两步均 equal ✓
   - seq2 单 hybrid runtime `短(纯predictor图) → 长(融合) → 短`：三步均 equal ✓（hybrid_decisions 留档）
3. **可复现脚本**：`research/QTT-GRAPH-1.0/scripts/diag_twograph.py`（R1 原样保留；其叠加用法现在会被 1 的守卫拒绝——若需重放 R1 现象须临时绕过守卫，属研究行为）。
4. **风险说明**：根因（疑与 HIP 图捕获期间 philox 生成器状态/多图池交互有关）未定位；在本约束 + 单 runtime/单后端/单进程的生产用法下未观察到偏离。若未来需要同进程多 runtime，必须先解决根因。

**状态：AVOIDED_BY_DESIGN + STRUCTURAL_GUARD（根因 OPEN，不阻塞 Tier S 交付）**

## OPEN-2（GQA 广播注意力残留 K/V 污染）— REJECTED / DISABLED 封存

**现象（R1 证据，未变）**：GQA 融合图输出依赖上一请求残留在桶里的 K/V（`state_diag.json` X1）；隐藏行无 inf/NaN；孤立微测试对有限垃圾行精确免疫；根因未定位。

**本次处置**：
1. **禁用机制检查（真机）**：
   - `GraphRuntime(tts, "full_graph", step_attention="gqa")` → **UnsupportedGraph 拒绝**（新 `allow_gqa` 旗标默认 False；仅研究诊断可显式开启）✓
   - 生产入口 `qtt.select.graph_backend` 的 QUALIFIED 后端**从不传递** step_attention → 恒为 "auto"（→ official exact）✓
   - `select.DISABLED["gqa_attention"]` 列出且 auto 永不选择 ✓
2. **绕过路径审查**：显式 `rocm_graph`/`hybrid_graph`（经 QGC03 P0-3 修复后还要过平台门禁）同样不暴露 GQA；唯一入口是研究级直接构造 GraphRuntime 且必须显式 `allow_gqa=True`。
3. 不重新研发 GQA 注意力（任务书约束）；exact 注意力图内存成本（~3.2 MB/缓存位）已记录并接受。

**状态：REJECTED / DISABLED（生产不可达；不阻塞 F4/F5 交付）**

## 对生产准入的影响

两项未解现象均已被结构性隔离（叠加禁止 / GQA 拒绝），且生产可达序列真机逐位一致（见上）。不构成 Production Admission Gate 的阻塞项；均已在 QUALITY_GATE_REPORT（Rejected 节）与产品契约（QGC12）中披露。
