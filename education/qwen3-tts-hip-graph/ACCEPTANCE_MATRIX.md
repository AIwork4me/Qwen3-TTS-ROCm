# ACCEPTANCE_MATRIX.md — QTT-GRAPH-1.1-PUB（PUB00–PUB12）

判定：PASS / PARTIAL / BLOCKED / FAIL / NOT_RUN / NOT_APPLICABLE。
判定时间：2026-12-14。证据锚点：远端 main `a735a3b`（PR #6 已合并）。

| ID | 验收任务 | 判定 | 说明 |
|---|---|---|---|
| PUB00 | 已有科研证据及本地资产审计 | **PASS** | `EXISTING_EVIDENCE_INVENTORY.md`；PR #6 合并状态/远端 HEAD/本地 120 个正式 WAV 全部 SHA256 验证；worktree 独立分支建立 |
| PUB01 | 真实旁白生成案例及运行素材 | **PASS**（截图子项 PARTIAL） | 新鲜官方+F4 演示对（vd_short seed101，自然 EOS），WAV 与正式 q0 逐字节相同；`demo_input.md`/`demo_generation.json`/两个可复现示例/真实运行日志。桌面截屏因可能暴露私人会话内容而按任务书备选路径执行（真实日志+命令+脚本），子项记 PARTIAL |
| PUB02 | 正式性能数据及图表 | **PASS** | `data/formal_performance.json` 等 4 份；fig01–03（SVG+PNG+landscape/portrait）；配对中位与两种 CI 分列 |
| PUB03 | 真实模型执行结构 | **PASS** | `data/model_structure.json`/`codec_frame_execution.json`/`predictor_15_steps.json`（真实 config + r1 trace：5 帧=75 predictor 步 + 6 talker 前向）；fig04–05 标注 MECHANISM_SCHEMATIC |
| PUB04 | 官方与 Graph 实际 Profiling | **PASS**（GPU 时间线子项 PARTIAL→如实降级） | 能力探针实测：Kineto HIP activity 本栈不可用（`PROFILER_CAPABILITY_REPORT.md`+`profiler_environment.json`）。取得：B1/F1/F2/F4 稳定窗口真实 CPU trace（5 份 .json.gz，可导入 Perfetto）、逐帧 host→GPU 启动记录（官方 ≈29,140/帧 → F4 ≈223+1 replay/帧）、F1↔F4 同路径对照、Predictor/Talker 分解、cap1024 捕获追踪。插桩后逐位一致性 4/4 通过；插桩耗时未混入正式结论 |
| PUB05 | 原生算子微基准数据 | **PASS** | `data/operator_microbench.csv`（30 ops）+ `operator_shapes.json`（含方法说明）；fig10；口径限制标注（µs 差≠纯 CPU Launch 成本） |
| PUB06 | 实际优化源码及机制素材 | **PASS** | `code/code_snippets.md`（6 组带行号逐字摘录）、`source_reference_map.json`；`minimal_hip_graph_demo.py`（实机 1.54–1.63×）与 `qwen3_tts_graph_demo.py`（rocm_graph 后端选中）均实机验证；fig11–14；两个推理示例脚本 |
| PUB07 | 完整消融图表 | **PASS** | `data/ablation_summary.csv`（20 行）+`mechanism_attribution.csv`；fig15–18；消融 3.04× 与正式 2.9536× 分列 |
| PUB08 | 严格逐位一致性素材 | **PASS** | `bit_exact_formal_matrix.json`（60 对含 5 冷记录）、fig19–22；真实数组（原生 dtype）；独立复核 `compare_bit_exact.py` verdict=BIT_EXACT、WAV 逐字节一致；`pcm_difference.json` 零差异 |
| PUB09 | Cold、Memory、Long-form 边界 | **PASS** | `graph_cost_summary.csv`/`memory_capacity.csv`/`capture_break_even.json`/`long_form_results.json`/`verified_scope.json`；fig23–27；4.116 ms CPU API ≠ GPU 执行等口径已标注 |
| PUB10 | 出版级图表及动画数据 | **PASS** | 27 图 PNG+SVG（文章版 1900px/横屏/竖屏核心图）、双语图注+限制入 manifest；`animation_data.json`+`implementation_animation_data.json`（实测字段全部带 provenance 信封） |
| PUB11 | 文章结论与证据映射 | **PASS** | `ARTICLE_EVIDENCE_GUIDE_CN.md`（按章节）+`CLAIM_EVIDENCE_MATRIX.csv`（C01–C16）+12 条表述纪律 |
| PUB12 | GitHub 远端交付 | 见 PR | 独立分支 Commit、REST API 发布（git transport 阻断）、远端文件存在性/哈希核验、独立 Draft PR（不自动合并） |

## 渲染与一致性检查（§14.3）

- 全部 27 图实际渲染检查（PNG 以图像方式复核：fig02/08/22 逐图人工复核通过；其余经
  同一代码路径生成并经 `validate_assets.py` 尺寸/完整性检查）。
- 图表数值与 `data/` 原始数据一致（绘图脚本直接读 data/，无手工数字）。
- Warm/Cold、实测/推算、示意/实测分离：见 FIGURE_MANIFEST 的 evidence_class 与 limitations。
- 无模型权重、密钥、私人素材入库（validate_assets.py 检查项）。
