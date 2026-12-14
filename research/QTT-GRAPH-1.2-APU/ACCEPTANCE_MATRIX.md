# Radeon 8060S 验收矩阵

Windows Native，gfx1151。状态限定于本次场景和指定配置。“完成实验”与“该后端通过”分别列出。[正式基线](EXPERIMENT_PROTOCOL.md) 对应 PR #6 封存树。

| ID | 状态 | 判定与范围 |
|---|---|---|
| APU00 | PASS | [准入](ENVIRONMENT.md)。隔离克隆，同树 main，真实驱动、SDK、模型及 UMA。历史 Base 工程参考不可得，已明确标作新参考 |
| APU01 | PASS | [官方调用](OFFICIAL_PYTORCH_BASELINE.md)。B0、B1、B2 完整生成。B3、B4 单后端全链路 FAIL，保留异常和实际 dispatch |
| APU02 | PASS | [探针](evidence/verify_sdpa_math.json) 与 [算子](evidence/B1-operators.json)。真实模型内的 BF16 投影、归一化、旋转位置编码、嵌入、掩码、KV、采样和捕获重放受端到端覆盖。动态与静态宽度精度另判 |
| APU03 | PASS | [实现](GFX1151_IMPLEMENTATION_CHANGES.md)。共用 Runtime，Windows 指纹，限定 F2 入口，修正桶显式复验。普通 auto 在本机仍为官方 |
| APU04 | PASS | [逐位门禁](BIT_EXACT_QUALIFICATION.md)。F2 与限定桶 F4 分别 60/60。原始 F1、F3、F4、F5 各 0/4，FAIL。容量拒绝、增长、后续流、固定轨迹均有独立记录 |
| APU05 | PASS | [28 格原始矩阵](ABLATION_REPORT.md)，另有同进程四臂与无图对照。无损倍率排除分叉结果 |
| APU06 | PASS | [两轮确认](FORMAL_PERFORMANCE_REPORT.md)。每轮 10 个进程、60 对自然结束，全部 Warm。配对与聚类区间分列 |
| APU07 | PASS | [长文](LONG_FORM_REPORT.md)。F2 单对 2365 帧逐位相同。F4 长文自然 EOS 性能 NOT_RUN，仅做容量边界及回退 |
| APU08 | PARTIAL | [机制](PROFILING_AND_MECHANISM_REPORT.md)。实测主机 Trace、HIP Event、同步分段和重放。设备活动、Kernel 次数、GPU 空隙及节点数 UNAVAILABLE |
| APU09 | PASS | [跨架构](CROSS_ARCHITECTURE_REPORT.md)。引用封存数据，保留软件栈与参考差异。gfx1100 本次重新实测 NOT_RUN |
| APU10 | PASS | [素材](education/README.md)。八组横竖深浅 SVG/PNG，四份浮点音频与数组、真实 Trace、CSV、动画数据 |
| APU11 | PASS | [九部分讲解](education/TEACHING_NOTES_CN.md) 与中英文术语，按数据范围限制结论 |
| APU12 | PASS | [研究 PR #8](https://github.com/AIwork4me/Qwen3-TTS-ROCm/pull/8)。提交、推送、远端核验和离线复算。保持 Draft，最终 HEAD 由 PR 记录 |

## 资格边界

- 原始分桶及默认融合 SDPA 与 B1 的可互换性未通过。不能合并为全平台通用自动加速声明。
- F2 支持本次两套模型的明确研究入口。修正 F4 限研究配置。未验证批处理、并发或任意文本长度。本次不进行人工听审、视频制作、产品发布或主分支合并。
- [校验清单](SHA256SUMS) 覆盖本研究目录内除自身外的交付文件。原机材料按 [独立清单](evidence/local_manifest.json) 核对。复算见 [说明](REPRODUCE.md)。
