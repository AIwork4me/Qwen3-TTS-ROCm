# UPSTREAM_TECHNOLOGY_AUDIT — faster-qwen3-tts（QG01）

**Mission**: QTT-GRAPH-1.0 · Quality-Preserving Graph Acceleration for Windows Native ROCm
**分支**: `research/qtt-graph-1.0-windows-gfx1100`（基于 main 快照 f8e084a）
**目标机**: Windows 11 (build 26300) + AMD Radeon RX 7900 XTX (gfx1100, 24GB)
**B0 基线栈**（本机已验证，指纹见 `research/QTT-GRAPH-1.0/evidence/environment_fingerprint.json`）:
torch 2.12.0+rocm7.14.1 (HIP 7.14.60850) · torchaudio 2.11.0+rocm7.14.1 · transformers 4.57.3 ·
accelerate 1.12.0 · **qwen-tts==0.1.1**（官方 PyPI 包，Windows 全链 import 通过）· Python 3.12.16

---

## 0. 冻结的审计对象

| 项 | 值 |
|---|---|
| upstream 仓库 | github.com/andimarafioti/faster-qwen3-tts |
| frozen commit | `b35fdc7d71eb3e4d19e63f4b4a330a1aef31d682`（main） |
| 版本 | faster-qwen3-tts **0.5.4**（pyproject.toml） |
| 获取方式 | codeload.github.com tarball（本机网络 github.com git 协议被阻断；codeload / raw / api.github.com 可达） |
| 本地审计副本 | `<workspace>/_upstream/faster-qwen3-tts-HEAD/`（不提交；下文行号均指此副本，已逐条字节级复核） |
| 官方模型实现 | qwen-tts==0.1.1（PyPI）＝ QwenLM/Qwen3-TTS main `022e286b98fbec7e1e916cb940cdf532cd9f488e` |
| 研究仓库 | AIwork4me/Qwen3-TTS-ROCm main `f8e084a76ddbd8b78cbd28b27ae6f68fb61ceec3`（v0.3.0） |

**上游依赖的关键事实**：faster-qwen3-tts 0.5.4 依赖 `qwen-tts-hf>=0.1.1.post1,<0.2` +
`transformers>=5.15.1,<6`。`qwen-tts-hf` 是**非官方**的 "Unofficial Qwen3-TTS
compatibility build for Transformers 5"，安装**同一 `qwen_tts` 包命名空间**，与官方
`qwen-tts==0.1.1`（transformers 4.57.3）**不可同装**（上游 README 明示 "do not
install both distributions in the same environment"）。

**上游声明的验证平台**（README "AMD GPUs (ROCm)" 节 + Results 表）：
AMD Instinct MI300X VF（**gfx942**）/ ROCm 7.2.4 / torch 2.9.1 / 容器
`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.9.1`，SDPA + bf16，89/90
测试通过；另有 CUDA 各卡（4090/H100/T4/GB10/Jetson Orin）与 Windows RTX 4060（CUDA）。
**未验证**：gfx1100 任何卡、Windows+ROCm 组合、transformers 4.57.3 组合。
→ 本审计的每一条技术结论进入 QTT-GRAPH-1.0 时都必须在 gfx1100 真机重验；上游通过
**不构成**本任务任何门禁的通过证据。

---

## 1. 官方模型结构速览（B0 语义基准；数字取自已下载 checkpoint 的 config.json，非硬编码）

**Talker**（`Qwen3TTSTalkerForConditionalGeneration`）：
28 层 decoder，hidden 2048，16 attn heads / 8 KV heads（GQA 2:1），head_dim 128，
intermediate 6144；**mrope 3D position ids**（text/codec 位置三段独立，text_position_ids
单独用于 mask）；codec vocab **3072**（真实 codec token 空间 [0,2048)，特殊 id 在
2048–3071：codec_eos_token_id=**2150**）；text vocab 151936，text_projection =
ResizeMLP(2048→2048)；num_code_groups = **16**；DynamicCache；左 padding batch。
解码每步：input_ids=当前 codebook-0 token → code_predictor.generate(**15 步**) →
16 组 embedding 求和 + trailing_text_hidden（或 tts_pad_embed）→ 单 token forward →
codec_head → HF 采样（Talker 参数）→ 下一 token。

**Code Predictor**（`Qwen3TTSTalkerCodePredictorModelForConditionalGeneration`）：
5 层 decoder，hidden **1024**，16/8 heads，vocab **2048**（纯 codec token 空间）；
**每音频帧一次全新 generate**：输入 inputs_embeds=[past_hidden(talker 2048),
embed₀(cb0)]（2 token prefill）+ 14 步单 token decode；第 g 步用
codec_embedding[g-1] 嵌入上一 token、lm_head[g] 出 logits（lm_head[i] 预测 codebook
i+1）；采样走 HF generate（**SubTalker 参数**，无 rep penalty/suppress）；position 语义
= 2 + 14 = **16 个有效位置**（上游静态缓存按 17 预留）。

**其余组件**：speaker encoder（Base 专属，ECAPA-TDNN，24kHz mel，出 x-vector）；
speech tokenizer 12Hz（Mimi 风格 codec，transformers MimiModel，encode/decode 24kHz）；
processor（Qwen2TokenizerFast）。

**官方 generation_config.json（VoiceDesign/Base 实测）**：do_sample=true ·
temperature=**0.9** · top_p=**1.0** · top_k=**50** · repetition_penalty=**1.05** ·
subtalker（true/0.9/1.0/50）· **max_new_tokens=8192**。

**性能瓶颈机理（上游 BLOG + 本审计确认）**：每音频帧 = 1 次 talker 前向 + 15 次
predictor 前向 = **16 个 HF generate 步进**，每步 ~500 个小 kernel launch；HF generate
的主机端逻辑（processor/warper 构造、mask/位置计算、cache 增长、循环开销）+ 逐 kernel
dispatch 占主导。上游在 Jetson Orin 0.6B 的分解：talker 75ms→12ms、predictor
190ms→26ms、overhead 65ms→16ms（每步 330ms→54ms）——图捕获消除的是**主机开销**，
不是 GPU 计算。

---

## 2. 逐项技术审计表（上游实现 → 一致性 → 风险 → gfx1100 移植注意）

| 项目 | 上游实现（已核行号） | 与官方一致性 | 主要风险 | gfx1100 移植注意 |
|---|---|---|---|---|
| **StaticCache** | Talker：`talker_graph.py:42` StaticCache(max_cache_len=max_seq_len)，prefill 后 `prefill_kv`(:154-172) 把 DynamicCache 逐层 `static_cache.update()` 拷入；Predictor：`predictor_graph.py:60` StaticCache(max_cache_len=17)，每帧 `reset()`。 | 结构等价；数值不等价（见 §4-10）：mask 形状 [1,1,1,max] vs 动态长度 → SDPA/eager kernel 选择不同 → bf16 非 bit-exact（上游测试注释自证）。 | 静态 mask 的额外计算量随 max 增长；prefill 拷贝为显式 D2D copy。 | StaticCache 在 transformers 4.57.3 存在且官方模型代码即在此版本运行；直接复用官方 forward + StaticCache，无需改 kernel。 |
| **PredictorGraph** | `predictor_graph.py`：完整 15 步（prefill 2 token :121-127 → lm_heads[0] :131 → 采样 :132-138 → 14 步 decode :142-165，codec_embeds[cb-1] + small_to_mtp + lm_heads[cb]）整体捕获为**单张 CUDA graph**（:183-201），采样 `sample_logits`（multinomial）**在图内**。cache_position 逐张量预分配（:63-66），mask 按 position 预建（:87-105，含 sliding 变体）。 | 完整保留 15 步自回归与逐步依赖；无提前 EOS（与官方 predictor generate 无 eos 停止一致，sequences 恒 15 token）。 | 采样参数在**构造时固化**进图（见 §3-R5）；RNG 在图内（见 R6）；bf16 数值差（R9）。 | G06/G07 通过后同结构移植；先做 P2（采样图外）再进 P3（采样图内）。 |
| **TalkerGraph** | `talker_graph.py`：单 token decode 图（:98-108 官方 model forward + StaticCache + 显式 position_ids）；`run()`(:200-216) 每次 replay 前：input_buf.copy_、cache_position[0]=position、attn_mask.copy_(表[position])、position_ids=(rope_deltas+cache_position) 展开 (3,1,1)；`set_generation_state`(:174-198) 按左 padding 重建 mask 表 + 同步 rope_deltas；`_build_attention_masks`(:70-93) 预建 max_len 张 [1,1,max] mask。 | 位置/RoPE/mask 语义对齐官方 decode 分支（`modeling_qwen3_tts.py:1693-1711`：position = cache_position[0] + rope_deltas，3D 展开）；prefill 仍走官方动态路径 ✓ | max_seq_len 默认 2048（`model.py:37/113`）静默截断（R1/R2）；mask 表随 max 二次方内存；batch=1 固定。 | 官方 `generate` 的 padding 分支（`tam` 左 padding）需完整对齐；实测 8192 桶 + ICL prefill 的 VRAM 预算。 |
| **Sampling** | `sampling.py:32-66` `sample_logits`：suppress → temperature → top-k → top-p → `torch.multinomial(F.softmax(logits),1)`；`apply_repetition_penalty`(:10-29) 全历史 unique + where。 | 顺序与 HF processors→warpers 一致；**top-p 实现与 HF 有移位差异**（HF 4.57 保留首个使累计概率越过阈值的边界 token，上游不保留 :57-65）；softmax/multinomial 在 bf16 内做（HF 内部精度行为待 QG06 实测）；rep penalty 的 token 集合范围（官方 HF 侧 input_ids 是否含 prompt，因 inputs_embeds prefill 而异）未在测试中覆盖（所有 parity 测试 rep=1.0）。 | top_p<1 时分布差异；bf16 softmax 数值差；rep penalty 语义对齐风险。 | QG06 边界样例逐项实测后决定：图外复用官方 warper（保语义）或图内自定义（需分布等效验证）。 |
| **RNG** | Predictor 采样在图内（multinomial :139/:164）；`capture()`(:169-201) warmup×3 + capture-stream 各跑完整 `_full_loop()` → **消耗随机数**；replay 推进随机 offset（PyTorch 图 RNG 机制，CUDA 行为）。 | 无对应官方语义（官方逐次独立采样）。 | 相同 seed 下 fast 与官方 RNG 流不对齐（warmup 消耗、图内推进）；replay 是否每次产生新随机数 **Windows ROCm 未验证**。 | G10 必测：warmup/capture/replay 的 RNG 消耗、同 seed 复现、跨任务污染。 |
| **Voice Prompt Cache** | `model.py:47` `_voice_prompt_cache`；键 = `(str(ref_audio), ref_text, xvec_only, append_silence)`（:430-468）；命中直接复用 vcp+ref_ids。 | 缓存的是官方 `create_voice_clone_prompt` 产物；**输入被静音附加改变**（见 R7）。 | 键不含文件内容 hash / 模型 revision / tokenizer revision / 预处理配置 → 同路径不同内容静默用陈旧值。 | F4 按任务书实现内容 hash 键 + 显式失效验证。 |
| **Model Lifecycle** | `model.py:184-243` from_pretrained 一次性构造两图（惰性捕获）；`warmup(prefill_len)`(:245-262) 首次捕获；`_warmed_up` 标记后不再重建；模型常驻。 | 官方 B0 每次调用内部各自起 cache；常驻语义由调用方决定（公平基线应为 B1=官方+常驻）。 | 参数变化不触发重捕获（R5）；连续任务的图内状态需隔离验证。 | F4 记录冷启动/捕获/热启动分解；graph reuse 键设计。 |
| **Long-form** | `generate.py:174-177` `current_pos >= max_seq_len-1 → break`（静默）；`streaming.py:131-134` 同（字节级复核：`current_pos = prefill_len + step_idx`，与本审计早期显示损坏的"减号"嫌疑不同——**无此 bug**，加号正确）。 | 官方 max_new_tokens=8192（generation_config.json）+ 无 cache 上限（DynamicCache 增长）→ **上游 2048 桶必然截断长音频**。 | 180s ≈ 2160 帧 + ICL prefill（≈文本+ref 双份）→ 超 2048 后静默丢尾。 | 桶容量分档（512/1024/2048/4096/8192）+ 超限显式策略（换桶或官方回退），禁静默截断。 |
| **Compatibility** | faster 0.5.4 → qwen-tts-hf（transformers 5 兼容 build，同 `qwen_tts` 命名空间）；测试用 `torch_dtype=` 等 transformers 5 期命名。本机官方栈 transformers 4.57.3。 | 官方 0.1.1 模型代码与 qwen-tts-hf 同源（同一套 Qwen3TTS* 类），架构一致；API 细节（kwarg 名、masking 层）4.x/5.x 有差异。 | **同环境双装冲突**（同命名空间）；直接 `pip install faster-qwen3-tts` 会拉入 transformers 5 → 破坏官方基线。 | 本任务**不安装** faster-qwen3-tts-hf 组合：把图技术移植到官方 0.1.1 + transformers 4.57.1/4.57.3 栈，逐点重验。 |
| **Parity Test** | `tests/test_e2e_parity.py`：全部 **贪心**（do_sample=False, top_k=0, temperature=1.0, rep=**1.0**）；FP32+TF32-off+eager 才逐 token 断言（:429-485）；bf16 只测结构有效性（:603-631）；`parity_mode=True` 只验证**输入构建**一致（双方都走 HF generate 动态路径，:785-873）。 | 验证的是"算法层"与"输入构建"，**不是** BF16 采样路径的输出等价。 | 上游"parity 通过"≠ fast 采样路径品质通过；生产配置（temp 0.9/top_k 50）下的 token 级差异无测试覆盖。 | 本任务 Tier 判定一律以 gfx1100 实测固定轨迹+随机生成对比为准。 |

---

## 3. 任务书列出的十项风险核查结论（逐条实锤/澄清）

| # | 风险（任务书） | 核查结论 | 证据 |
|---|---|---|---|
| R1 | 默认 max_seq_len=2048 | **属实**。`model.py:37`（`from_pretrained` 默认）与 :113 双处 2048；`TalkerGraph.__init__` 签名默认 512（`talker_graph.py:27`）但被 2048 覆盖。官方 generation_config max_new_tokens=8192 → 长文本静默截断 | generate.py:174-177 |
| R2 | 到达缓存容量后直接 break | **属实**。`if current_pos >= talker_graph.max_seq_len - 1: break`，无提示、无回退、无错误 | generate.py:175-177 / streaming.py:132-134 |
| R3 | 自定义 Top-p Sampling | **属实且与 HF 有真实语义差**：HF 移位式保留首个越阈 token；上游 :57-65 无移位 → 同样输入下保留集合更小（默认 top_p=1.0 时无影响，GUI 改动 top_p 后立即出现差异） | sampling.py:57-65 vs HF 4.57 TopPLogitsWarper |
| R4 | Talker 与 SubTalker 参数传递 | **属实**：`fast_generate` 签名收 subtalker_*（generate.py:32-35）但 fast 路径从不使用；PredictorGraph 构造时固化 do_sample=True/top_k=50/temperature=0.9（model.py:221-224），用户传参被**静默忽略** | model.py:215-224 |
| R5 | Graph Capture 固化采样参数 | **属实**。Python float 常量在捕获时嵌入 kernel；温度/top_k 变化后不重捕获即沿用旧值；无 re-capture 触发器 | predictor_graph.py:33-49,115-167 |
| R6 | Graph Warmup 消耗随机数 | **属实**。capture() 里 warmup×3 + capture-stream 各跑完整 `_full_loop()`（含 multinomial×15）→ RNG 流前移；此后同 seed 的官方路径与 fast 路径随机数**不可能对齐** | predictor_graph.py:169-201 |
| R7 | Voice Clone 默认追加静音 | **属实**。`_load_ref_audio_with_silence` 默认 0.5s（model.py:284-299），`generate_voice_clone(append_silence=True)`（:829）→ ref_code 与官方 B0（无静音）**输入即不同** | model.py:284-299,452-453 |
| R8 | Voice Prompt Cache 仅按路径和文本建键 | **属实且更弱**：键 `(path, ref_text, xvec_only, append_silence)`（model.py:430）——无内容 hash、无模型/revision、无预处理配置 | model.py:430-468 |
| R9 | BF16 Fast Path 与 FP32 Parity Test 的区别 | **属实**：逐 token parity 仅在 FP32+TF32-off+eager 下断言；bf16 只做"结构有效"（token 范围/EOS/长度），**从不**与官方逐 token 比较；其测试注释明确承认静态/动态 mask 形状差导致 bf16 在部分架构上 10 步内即翻转 token | test_e2e_parity.py:235-313,429-485,603-631 |
| R10 | 上游依赖与 qwen-tts v0.1.1 兼容性 | **冲突确认**：faster 0.5.4 硬依赖 qwen-tts-hf（transformers≥5.15.1）与官方 qwen-tts==0.1.1（transformers==4.57.3）同命名空间互斥；必须隔离环境，且其代码在 transformers 4.57.3 上未验证 | pyproject（双方） + README |

**附加发现（任务书未列）**：
- A1 `streaming.py:131` 曾疑似位置回归（显示损坏导致），已字节级复核为 `prefill_len + step_idx` 正确——**无此 bug**，撤销怀疑（记录以避免后续误传）。
- A2 batch：fast 路径所有静态 buffer 固定 [1,1,H]，仅支持 batch=1；官方支持 batch（Qwen3-TTS-ROCm 已验证 B∈{1,2,4,8}）。
- A3 predictor vocab=2048 vs talker codec vocab=3072：predictor 只预测真实 codec token（[0,2048)），无特殊 id——移植采样/suppress 时注意两 vocab 不同。
- A4 上游 parity 对 ICL 容忍长度差 ≤1（HF 假 EOS 剥离产物）；非严格逐位。
- A5 rep penalty 仅惩罚 codebook-0 已生成序列（官方 HF 侧 input_ids 语义待 QG06 实测对齐——所有上游测试 rep=1.0 回避）。

---

## 4. 上游性能声明（仅供参考，不可作为 gfx1100 预期；RTF 口径见注）

| GPU（上游数据） | 0.6B 基线→graphs | 1.7B 基线→graphs | 声明来源 |
|---|---|---|---|
| RTX 4090 | 0.82 → 4.78（5.8×） | 0.82 → 4.22（5.1×） | README Results |
| H100 80GB | 0.435 → 3.884（8.9×） | 0.439 → 3.304（7.5×） | README Results |
| Windows RTX 4060 | 0.23 → 2.26（9.8×） | 0.23 → 1.83（7.9×） | README Results |
| Jetson Orin | 0.179 → 1.307（7.3×） | 0.183 → 1.089（6.0×） | README Results |
| MI300X VF gfx942 / ROCm 7.2.4 | "validated"，**无数字** | 同 | README AMD 节 |

注：上游 RTF = 音频秒/墙钟秒（**>1 = 快于实时**）；Qwen3-TTS-ROCm 仓库 RTF = 墙钟秒/音频秒（<1 才是实时）。两仓库口径相反，本任务统一用 **Real-time Speed = 音频时长/生成耗时**，引用时全部换算。7900 XTX 与 4090 同属高核数消费卡，但 (a) Windows HIP dispatch 路径、(b) MIOpen 惰性编译、(c) 单核 CPU 强度均影响图收益——**实际加速必须本机实测**。

---

## 5. 对 F1–F4 设计的直接输入（审计结论）

**可直接采用（架构无关层）**：
1. 静态 I/O buffer + 逐 replay 的 cache_position/mask 表/rope_deltas 缓冲更新模式（talker_graph.py 的 replay 前置状态机）。
2. Predictor 15 步"2-token prefill + 14 单步"的位置语义（17 桶）、每帧 reset、逐张量预分配 cache_position。
3. prefill→decode 切换：prefill 官方动态路径 + D2D KV 拷贝进 StaticCache。
4. rep penalty 向量化（unique + where）、suppress mask 预建。
5. 生成循环结构（token→predictor 15 步→embedding 求和+trailing text→talker 单步→采样）。

**必须按任务书改造**：
1. 缓存桶分档 + 官方 8192 语义上限 + 超限显式策略（禁静默 break）。
2. 采样优先官方 warper 图外路径（P2/T2 先行），图内采样（P3/T3）必须先过 QG06 RNG/分布验证。
3. SubTalker 参数完整传递 + 温度重配置（显式重捕获 + 参数键入图缓存键）。
4. Voice prompt cache 键扩展（内容 hash + model/tokenizer revision + 预处理配置）。
5. 去除默认静音附加（与官方 B0 输入一致；静音作为可选实验而非默认）。
6. RNG 种子管理（warmup 消耗记账 / 图内推进实测 / 任务间隔离）。

**必须 gfx1100 真机重验（QG02 G01–G12 全项）**：
HIP Graph capture/replay 本身、index_copy_、SDPA（含 [1,1,1,max] mask 下 bf16 一致性）、RMSNorm/RoPE/Embedding、topk/softmax/multinomial、多 replay 状态污染、显存池稳定性、销毁/重建。

---

## 6. 审计方法与局限

- 审计基于 frozen commit `b35fdc7` 完整源码逐文件精读（predictor_graph/talker_graph/generate/streaming/sampling/model/utils 全量 + tests/test_e2e_parity.py 全量 + README/BLOG + pyproject + 官方 0.1.1 模型源码 modeling_qwen3_tts.py 2299 行全量 + qwen3_tts_model.py 877 行全量 + processor）。
- 引用行号经字节级复核（含一次显示损坏事故的澄清：streaming.py:131 为加号，无误）。
- 局限：未在 gfx1100 运行上游代码（其依赖栈与官方冲突，R10）；所有"一致性"判断基于静态语义分析，动态行为（RNG 推进、bf16 数值、kernel 选择）留待 QG02/QG06 实测定论。