# QGC10 — gfx1100 Final Requalification（修复后最终生产资格）

原则执行：复用通过 QGC01 完整性审计的 121 条正式 R1 实验；**只重跑受 QGC03 代码修改影响的验证**。全部真机（RX 7900 XTX / Windows / torch 2.12.0+rocm7.14.1 / HIP 7.14.60850 / transformers 4.57.3 / qwen-tts 0.1.1；本次实测与冻结指纹一致）。

## 1. 受影响面与重跑矩阵

| QGC03 变更 | 影响的行为 | 重跑验证 | 结果 |
|---|---|---|---|
| P0-1/P0-2 指纹修复 | auto 选择路径 | `verify_open_and_fallback.py` C 段：graph_backend(auto) 真选中 `rocm_graph`（reason 含 verified platform），同 seed **逐位一致** | ✓ |
| P0-3 显式后端平台门禁 | 显式请求 | `tests/test_select_gate.py` 9/9（含拒绝/research 覆盖/auto 降级） | ✓ |
| P1-1 回退 RNG 恢复 | 中途回退 | B1（中长文本 hint=20 越限）：回退后与纯官方同 seed **逐位一致**，rng_restored=1 | ✓ |
| P1-2 install 异常回收 | 生命周期 | 单元级（test_select_gate）+ 100 请求无残留 | ✓ |
| OPEN-1 叠加守卫 | 多 runtime | A1 拒绝叠加 ✓；A2 生产序列（pred→full / hybrid 三段切换）逐位一致 | ✓ |
| OPEN-2 GQA 拒绝 | 注意力选择 | A3 无 allow_gqa 即拒绝 | ✓ |

## 2. 未变行为的复用证据

- 五后端帧级逐位一致：`research/QTT-GRAPH-1.1/evidence/qgc10_diag_frames.json`（本次重跑，修复后代码；R1 版本证据 `evidence/r3/frames_diag.json` 原样保留）——lean/pred/talker/full/hybrid 全部 equal_official=True。
- T1–T9 捕获基础能力、R5 采样/RNG、R6 长文本增长：**代码路径未变**（核心循环/捕获逻辑无 diff），R1 证据经 QGC01 门禁后继续有效。
- 正式性能与质量统计：`benchmark/h2h_summary_v2.json`（QGC02 修正口径）。

## 3. 生产资格状态（gfx1100）

| 门禁 | 状态 | 依据 |
|---|---|---|
| 平台指纹精确验证 | ✓（**修复后真实生效**） | select verification 真机匹配 |
| 官方可运行基线（B1） | ✓ | R1 正式 121 条 + 跨进程一致（QGC01） |
| F4/F5 质量门禁（Tier S） | ✓ | 20/20+20/20 逐位一致对 + gate_v2 |
| 多请求状态隔离 | ✓ | QGC09 Phase1 0 违规 |
| 安全容量范围 | ✓ | exact_max_cap=2048；512/1024 e2e 重验；超限回退 RNG 恢复 |
| 安全回退 | ✓ | B1/B2 + 100 请求中 8 次贪心回退全部正确 |
| Runtime Lifecycle | ✓ | 10 冷启动循环 + 退出后显存全释放 |
| 产品 API 稳定 | ✓ | qtt_runtime 1.1.0 + selftest |
| 安装/回滚可复现 | ✓ | runtime/README（零安装、with 块级撤销） |

**结论：gfx1100 = PRODUCTION QUALIFIED（范围：Tier S 已验证工作负载；Tier B 与未验证平台保持禁用/回退）。**
