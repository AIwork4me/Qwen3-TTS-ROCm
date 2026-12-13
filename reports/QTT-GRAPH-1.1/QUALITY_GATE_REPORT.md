# QGC04 — Quality Gate Reconstruction（Tier S / Tier B / Rejected）

机器可读门禁：`quality/gate_v2.json`（research/QTT-GRAPH-1.0/，由 `research/QTT-GRAPH-1.1/evidence_gov.py` 数据派生）。
数据地基：`reports/QTT-GRAPH-1.1/FORMAL_DATASET_MANIFEST.json`（QGC01 门禁通过的 121 条正式记录）。

## 1. Tier S — 严格逐位一致（当前唯一可进生产默认路径的档位）

**定义**：在以下全部条件一致时，候选后端与官方 B1 的 **codec tokens 逐位一致 + PCM 样本逐位一致 + 采样率一致 + 音频长度一致 + 自然 EOS 完整结束（未截断）**，并记录 WAV SHA256：

| 条件 | 冻结值 |
|---|---|
| 模型权重/revision | Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign `local-snapshot:1fb7c3d2a45e5da3`；Base `local-snapshot:45feed57dfb63675`（bf16） |
| 平台指纹 | Windows 11 / gfx1100 / RX 7900 XTX / torch 2.12.0+rocm7.14.1 / HIP 7.14.60850 / transformers 4.57.3 / qwen-tts 0.1.1 |
| 输入文本 | F01 资产词典 V1.8.0 单遍转换后的 spoken_text（prompt_hash 4828bddd…） |
| Voice Description | F01 V4.0（冻结于 configs/f01_assets.json） |
| Base ICL 参考音 | ENGINEERING_TEST_ONLY 参考音（manifest 留档；**非**批准 F01 资产） |
| 采样配置 | qwen-tts 0.1.1 checkpoint 默认（sampling_config_hash 96bfa050…），max_new_tokens=2048，batch=1 |
| seed | 每请求 `torch.manual_seed(seed)` |

**已验证工作负载（唯一允许宣称 Tier S 的范围）**：

| 后端 | 逐位一致对 | 场景（文本，seeds） | KV 范围 |
|---|---|---|---|
| F4 融合单图 | **20/20** | vd_short（casting_short_vd，101–103）、vd_tech（new_text_a，102–104）、base_short（new_text_a，201/202）、base_tech（new_text_b，202/203） | 桶 512/1024；增长路径 L1 逐位一致至 kv≈878 |
| F5 混合 | **20/20** | 同上 | 同上 |
| F2 predictor 图 | 20/20 | 同上 | 同上 |
| F3 talker 步图 | 12/12 | vd_short、vd_tech | 同上 |
| CTRL-lean（无图对照） | 12/12 | vd_short、vd_tech | — |

（vd_long 上 F4/F5 = 0/1 → Tier B。）42 对 A/B 音频逐样本相同（盲听页归档）；WAV SHA256 逐条在 manifest；**容器一致性与音频样本一致性已区分**——比较基于 PCM 数组哈希，WAV 文件哈希仅作存档（重封装不改 PCM）。

**Tier S 的边界（必须随结论一起陈述，不得省略）**：
1. Tier S ≠ 声音自然/发音正确/所有输入无损——它只证明「与官方路径输出相同」。官方 VoiceDesign 声音本身是否达标属 QGC05/QGC06 人工维度。
2. **2048 是 KV cache 容量上限（exact_max_cap），不是 Voice Description 字符上限**，也不证明所有 kv≤2048 输入逐位一致——已验证范围如上表（kv≈878 以内端到端 + 桶 512/1024/2048 的 L1 固定轨迹）。QGC08 做真实边界夹具后更新范围。
3. 覆盖限定在「采样生成、batch=1、默认采样」；greedy/beam/batch>1 一律回退官方。
4. 中途回退（graph 已消耗 RNG 后转官方）的请求在 P1-1 修复（RNG 恢复）**之前**不保证同 seed 一致；修复后的验证见 QGC08。

## 2. Tier B — 非逐位一致（不得进入默认生产路径）

| 项 | 内容 |
|---|---|
| 成员 | vd_long 图路径（F4/F5：2470→2476 帧，+0.48 s 音频，ULP 累积）；任何改变数值归约顺序的路径；B2（eager 注意力，0/10 逐位一致） |
| 客观评估 | quality_report.json 冻结容忍度（时长比 0.9–1.1、削波增量 ≤0.001、有声比例差 ≤0.05、F0 中位比 0.9–1.1）内无红旗；CER/WER 与说话人相似度见 QGC05 |
| 人工听审 | PENDING_HUMAN_REVIEW（QGC06 最小盲听包含 vd_long 2 对） |
| 生产策略 | 默认禁用；仅显式研究用途；**不得继承任何 Tier S 的人工批准状态** |

## 3. Rejected — 禁用（不得默认或显式启用）

| 项 | 证据 | 禁用机制 |
|---|---|---|
| GQA 广播注意力（qtt.attention） | 输出依赖上一请求残留 K/V（state_diag X1）；非逐位一致（logits max_abs≈0.2）；孤立微测无法复现根因 | `select.DISABLED` 列出；`step_attention` 默认 "auto"（→ official exact）；QGC07 复核绕过路径 |
| 输入污染 / 无法解释退化 / 无法验证完整性 | — | 按定义拒绝：无证据即不通过 |

## 4. 门禁执行

- 正式统计只允许引用 FORMAL_BENCHMARK 记录（QGC01 治理层强制）。
- 后端身份统一 B0/B1/B2/F2/F3/F4/F5（QGC02）。
- 生产默认只允许 auto → 已验证平台的 Tier S 后端（rocm_graph=F4）；未验证平台 → official（QGC03 修复后指纹真实生效）。
- 质量结论的任何变更（扩场景/扩平台/改采样）必须先扩 manifest 证据再改声明。
