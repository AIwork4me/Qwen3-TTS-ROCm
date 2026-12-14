# Qwen3-TTS HIP Graph 技术文章证据包
2026-12-15 · 仅封存现有科研数据，无 GPU 重跑、无运行时改动。本文工作标题：《如何利用 HIP Graph 实现 Qwen3-TTS 约3倍无损加速》。

## 主结论和跨架构证据

| GPU | 实现 | 结果 | 证据范围 |
|---|---|---|---|
| RX 7900 XTX (gfx1100) | 原生 PyTorch F4 | VoiceDesign 2.9536×，四场景 2.895–2.958× | 60/60 Codec Tokens 与原生 PCM 逐位一致；55 对热态用于性能统计；每模型五个独立进程 |
| Radeon 8060S (gfx1151) | 原生 PyTorch F2 | VoiceDesign 1.8379× | 60/60；正式对照 SDPA MATH |
| Radeon 8060S (gfx1151) | 限定分桶 F4 | VoiceDesign 1.4536× | 另 60/60；与 F2 不同 B1 计时矩阵 |
| Radeon 860M (gfx1152) | 原生 PyTorch F2 | 9.6385→8.2683 s (1.166×)，8.5403→7.5371 s (1.133×)，65.8758→56.1434 s (1.173×) | VoiceDesign、Base ICL、F01 A 三组代表性配对：码、原生 PCM、最终 GPU RNG 摘要相同；每帧一次 replay、零回退；不是正式多进程统计 |

三种 GPU 的模型为 Qwen3-TTS 1.7B，比较均以各自 B1/官方 SDPA MATH 为范围；不同软件栈、参考音频和实现不能直接作跨硬件性能排名。860M 是方法迁移的实例证据，不要求 3×，不主张普遍无损或生产资格。没有新增 860M GPU 实验。

## 文章素材

- [RX 7900 XTX 正式报告](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/cf1dfb2f6d16b2d4ffeb875fe140bf9d532a9949/research/QTT-GRAPH-1.1-S/FINAL_REPORT.md)、[统计方法](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/cf1dfb2f6d16b2d4ffeb875fe140bf9d532a9949/research/QTT-GRAPH-1.1-S/FORMAL_HEAD_TO_HEAD_REPORT.md)。
- [原始出版素材终审](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/010c47229fb5e3b0cb67fe8c3e20d071f9a6f5b1/education/qwen3-tts-hip-graph/PUBLICATION_FINAL_REVIEW.md)、[图表清单](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/010c47229fb5e3b0cb67fe8c3e20d071f9a6f5b1/education/qwen3-tts-hip-graph/FIGURE_MANIFEST.json)、[完整复现源码](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/010c47229fb5e3b0cb67fe8c3e20d071f9a6f5b1/education/qwen3-tts-hip-graph/REPRODUCE.md)。本目录仅复制经过选择的已存在数据、图表与音频；不引入 PR #7 的 Python 脚本。源分支保留。
- 推荐图：`gfx1100/figures/article/fig01_official_vs_hip_graph_latency.png`、fig02、fig04、fig06/07 **per_frame_events 新版**、fig08、fig14、fig15/17、fig21/22、fig28/29。旧版 fig06/07 cpu_timeline 不复制。Fig28/29 是 CPU 时间轴，并非 GPU kernel 时间轴。
- 真实 CPU 事件每帧 B1 30,115 → F4 227 + 1 replay（9 个完整帧窗口中位数）；F1 29,453，F2 8,633。ATen/flow 事件不能当作 GPU kernel 数或 HIP launch 次数。F1/F4 消融约 2.55–2.60×，不定量归因所有收益。演示 1.9475× 与正式 2.9536× 分开。代表性 217 帧、416,640 个 float32 PCM 采样、24kHz、17.36s。
- [8060S 终审](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/3872405e3647ff62c04e29b938df95d0fc3abc2e/research/QTT-GRAPH-1.2-APU/APU_FINAL_REVIEW.md)、[正式性能](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/3872405e3647ff62c04e29b938df95d0fc3abc2e/research/QTT-GRAPH-1.2-APU/FORMAL_PERFORMANCE_REPORT.md)；默认融合 SDPA 可执行，比较对象仍为 MATH。原始资产异地备份仍 PARTIAL。
- [860M F2 原报告](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/6c3820fade7e43294b5af5625469a36f2a86eec3/research/QTT-GRAPH-1.1/evidence/gfx1152-f2/README.md)，本目录复制全部 9 个 F2 JSON（见 manifest）。保持官方动态 KV、decoder 和采样路径；F01 A 仅单配对；两短样本另有 seed 991 记录。没有逐帧完整数学保证。
- [860M F4 v2 严格对照](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/6c3820fade7e43294b5af5625469a36f2a86eec3/research/QTT-GRAPH-1.1/strict-860m/README.md) 与 [方法](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/6c3820fade7e43294b5af5625469a36f2a86eec3/research/QTT-GRAPH-1.1/strict-860m/METHOD.md)：60 对正式实验 58/60 逐位一致、106 对非预热 103/106；VoiceDesign 热态 3.7557× 含失配，Base 3.3800×。该探索含专用 HIP kernel、MIOpen immediate，不属于纯 HIP Graph 主结论，不批准生产启用。保留 46 份进程 JSON、失败记录、统计和配对表。

## GPU Profiling 边界（补充证据，非正式主结论）

[RGP R3 报告](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/4acfd6fc64d5f0a6db8b5a4f7aba8e5c6f0967b1/research/QTT-GRAPH-1.2/reports/FINAL_REPORT_CN.md) · [实际 F4 Profile 验证](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/4acfd6fc64d5f0a6db8b5a4f7aba8e5c6f0967b1/research/QTT-GRAPH-1.2/reports/F4_PROFILE_VALIDATION.md)。真实 F4 原始 RGP 记录 b_mid_1.rgp（193,028,849 B，SHA256 88c8051d3da9161b6de054c91b1f4e95a2fe7481cb7bfe177c4458ec802cd0e2），位于 draft release，非公开下载；未重新读取二进制。逐 dispatch 起止、顺序及 active union 未导出。当前 227 帧参考与历史 217 帧不同；R3 报告对 EOS 有矛盾，故本包不宣称其 EOS 资格。R3 的 2.218× 为另一套受控基准，不替代历史 2.9536×。41.541 ms 是 replay event span（含间隙/拷贝），不能等同 kernel active sum；99.8% 归因、kernel 时间完全不变、5.06 µs 单 kernel 时间不得用于文章。8,205 kernel nodes + 103 memcpy nodes 为报告所述图节点查询，不等同实际 dispatch 数。保留状态及原始索引供后续审阅。

## 完整性及合并范围

`SOURCE_BLOB_MANIFEST.json` 记录每个复制文件的原始 commit、路径、Git blob SHA 和大小。复制使用原始 Git blob，不转换内容。它不是原任务完整 SHA256 清单；原清单及脚本位于各固定提交。仅为文章编制建立独立证据目录，无 Python 脚本、无 CI 设置改动、无生产选择器改动；原 PR #7/#9/#4/#5 与 860M 原分支均保留，未宣称其整体合并资格。
