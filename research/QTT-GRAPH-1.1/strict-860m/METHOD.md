# 860M 严格对照方法

本轮只测单机、单卡、串行、batch 1 的整句合成。比较项为官方 Qwen3-TTS 1.7B BF16 生成接口 B1 和同权重的受保护 F4 v2。计时不含工作室排队、磁盘音频导出或人工听审。

## 预先固定的输入和判定

- 开跑前的 [计划和执行脚本](https://github.com/AIwork4me/Qwen3-TTS-ROCm/tree/9889c81b8f464be695c8ae690e8a950068938fdd/research/QTT-GRAPH-1.1/strict-860m) 固定了顺序、种子、纳入标准和阈值。每个进程保存执行文件、配置、[F01 素材](../../QTT-GRAPH-1.0/configs/f01_assets.json) 和运行时文件的 SHA-256。源文件指纹按本机工作副本原始字节计算，Git 的换行转换也会影响它。
- 对照 [7900 XTX 正式报告](../../QTT-GRAPH-1.1-S/FORMAL_HEAD_TO_HEAD_REPORT.md)、[原始执行代码](../../QTT-GRAPH-1.0/scripts/bench_h2h.py) 和 [原始统计代码](../../QTT-GRAPH-1.1-S/scripts/summarize_formal_11S.py)。校准测试会读取十份历史数据，验证 60 对、55 对热态、四个场景的中位数和两种置信区间，以及 VoiceDesign 的 2.9536 倍。两台机器使用不同的驱动、PyTorch、HIP 版本与 F4 实现，不能直接比较跨机器的 PCM 哈希。
- 沿用 F01 V4.0 描述与 V1.8.0 字典，先单次词条替换再处理韵律。语言 auto，不给长度提示。按 QTS05 计划显式设上限 2048，避免本机 generation_config.json 中的 8192 覆盖计划。原驱动脚本未传上限时在统计中假定 2048。保留 checkpoint 的其余采样参数。达到边界不计自然结束。
- 在 VoiceDesign 冷启动第一条 B1 上生成工程参考，使用 casting_short_vd、种子 101、PCM16 WAV 和同一转读稿。Base 每进程独立编码一次再共享，检查 WAV、参考码和说话人向量哈希。参考波形仅存本机。跨机器复用生成配方，跨本机进程复用同一文件。
- B1 和 F4 共享 SDPA + MATH、同一 tokenizer 和相同精度。F4 使用 [860M 专用内核](../../../runtime/qtt_runtime/fused_860m.py) 与 [MIOpen immediate](../../../runtime/qtt_runtime/miopen_860m.py)。切回 B1 时卸载图拦截器并关闭解码快路。冷 B1 工作进程从未进入 F4 上下文。

| 场景 | 转读文稿 | 字符数 | 种子 | 组别 |
|---|---|---:|---|---|
| vd_short | casting_short_vd | 108 | 101–103 | 原协议 |
| vd_tech | new_text_a | 105 | 102–104 | 原协议 |
| base_short | new_text_a | 105 | 201–203 | 原协议 |
| base_tech | new_text_b | 261 | 202–204 | 原协议 |
| vd_micro | new_text_a 首个问句 | 28 | 101–103 | 独立进程扩展 |
| base_micro | 同一问句 | 28 | 201–203 | 独立进程扩展 |

## 时间边界与配对

1. 每模型先测九组独立对照。每组开两个新解释器，按组交替 B1→F4 与 F4→B1。每个解释器只跑一种后端，连续两次使用相同的文稿和种子。冷启动从父进程创建子进程前到首次音频 GPU 同步结束，含解释器、导入、设备初始化、模型加载、Base 参考编码、后端准备及首次合成。没有清系统文件缓存或驱动磁盘缓存，不能推断重启后的首次安装成本。另报冷调用 API 时长和第二次同长度热态时长。每场景三对仅作描述。
2. 再按 q0–q4 各启动一次。每个进程只加载一个模型，先在该模型第一场景上用种子 777、上限 48 依次预热 B1 和 F4，再按种子序号、场景、B1→F4 穿插。统计时钟在重设种子、GPU 同步后启动，返回音频再同步结束。提示编码、加载、上下文准备与校验哈希都在计时外。两臂有相同的轻量观察器，保留 talker 返回值和复制一次解码输入。decode_tail_s 从进入解码到 API 返回并同步，可能含排队中的工作、Base 裁剪和输出复制。不能把该值当作单一 GPU 算子时长。异步准备 MIOpen 句柄和生成有重叠，不重复相加。
3. formal_all 保留所有正式对照。qts05 仅纳入同一进程、同场景同种子的完整成对记录，排除回退和本次新建图。若 F4 在正式调用内建图，等本进程全部正式记录结束后再按 F4→B1 复测一次该格。coverage 在原热态集合上补入这些复测中的合格对，不覆盖原始数据。复测顺序和长度缓存状态不同，覆盖面板仅用于敏感性分析。即使没有建图，首次遇见的解码长度仍可能触发慢路径。独立进程第二次同长度结果用于核对这一点。
4. 每对比值为 B1 墙钟秒数除以 F4 墙钟秒数。按场景取配对比值的中位数，模型主指标取两个场景中位数的几何平均，另报所有比值的几何平均。时间列与 RTF 分别取配对子集各臂中位数。RTF 为合成时间除以音频时间。Base 的声码总长含参考前缀，生成帧数与 RTF 均扣除参考。
5. 与 QTS05 相同，分别按对与按进程整组有放回抽样 4000 次，NumPy 种子 0 和 1，取百分位 95% 区间。模型级整组抽样共享两个场景的进程索引。进程仅五个，同种子为重复测量。区间不涵盖跨机器、跨版本或未知文稿的系统误差。正式流程固定 B1 在前，不能排除顺序、共享功耗和温度影响。
6. 完整性要求自然 EOS、无回退、每新增帧一次图回放、每次绑定与扩容各一次首帧检查、八次目标卷积。无损按同种子新生成与含参考声码、原始 PCM、采样率、形状、类型、全序列和 CPU/GPU 最终 RNG 比较，也检查 B1 跨进程复现。任何失败否决全局无损结论，速度慢和校验失败都不因结果被丢弃。稳达 3 倍要求无损、覆盖齐全、两种热态面板所有模型和场景点估计及进程区间下界均达 3，且独立同长度热态每对达 3。逐条保证还需覆盖面板每一对达标。

## 运行期间的两项变更

1. 初版在 B1 首次预热前进入 F4 上下文。VoiceDesign q0 两次在 B1 预热阶段发生 HIP 访问冲突，均未产出样本。[原始记录摘要](attempts.json) 保存了时间、日志哈希与退出码。[9abf9a6](https://github.com/AIwork4me/Qwen3-TTS-ROCm/commit/9abf9a642433f600bbf7074ab3cd2cd7c37b5b91) 改成先完成官方预热再准备 F4，单列 deferred_setup_s。保持全部正式记录的顺序。已完成的 18 个 VoiceDesign 独立进程保留原脚本指纹，两种脚本使用相同的独立进程执行方法。未定位底层崩溃原因。
2. Base 首对独立进程在 20:04 完成后发现，原计划每句八次卷积的假设只适用于单块。首条 Base 输入含 228 帧参考码与 234 帧新增码，实测 16 次。核查 qwen-tts 0.1.1 的 modeling_qwen3_tts_tokenizer_v2.py 第 886–897、1015 行，本机文件 SHA-256 为 `844e8dd8c0182ef9c6463c874631c22ef3c5a4fd1899dd657016164cc5379628`。chunked_decode 每次推进 300 帧，保留 25 帧左上下文，每块调用一次 decoder。[运行时](../../../runtime/qtt_runtime/miopen_860m.py) 在每次调用中有八个目标卷积。因此检验式为 `8 × ceil(完整解码输入帧数 / 300)`。Base 在解码后裁掉参考，计算块数时必须计入参考。原计划、原始计数、调用、计时和速度入组规则均未修改。CSV 保留 dispatch_original_8、valid_original_8 和按块检查的 dispatch、valid，汇总见 decoder_check。逐位一致由实际输出与 RNG 独立判定。首轮结论与这个修正分别报告，不能把计数修正视作修复音频差异。

## 复现

从 Qwen3-TTS-ROCm 根目录运行。只复算统计需要 Python 3.10+ 和 NumPy。脚本校验进程、顺序、采样配置、时间分解、文本指纹和配对唯一性，缺失进程会使完整汇总失败。

~~~powershell
$dir = "research/QTT-GRAPH-1.1/strict-860m"
python "$dir/verify.py"
python "$dir/summarize.py" "$dir/raw" --out "$env:TEMP/qtt-recalculated"
python "$dir/audit.py" "$dir/raw" --summary "$env:TEMP/qtt-recalculated/summary.json" --out "$env:TEMP/qtt-recalculated/audit.json"
~~~

重新合成需要与 [860M 设备记录](../evidence/gfx1152-studio/device.json) 一致的环境、[运行时 1.1.0](https://github.com/AIwork4me/Qwen3-TTS-ROCm/tree/72308a7df23c473a330c1d74983645b285367f77/runtime/qtt_runtime) 加 [六个本机扩展模块](https://github.com/AIwork4me/Qwen3-TTS-ROCm/tree/f35a5efca1193873f4ca290e10218803f7eb8fc3/runtime/qtt_runtime)，模型目录按 plan.json 的 revision 命名。下例沿用本机已安装环境，另开空目录，避免覆盖旧证据。

~~~powershell
$base = Join-Path $env:LOCALAPPDATA "VoiceDesignStudio"
$py = "$base/env/Scripts/python.exe"
$env:PYTHONPATH = "$base/runtime"
$env:PATH = "$base/tools;" + $env:PATH
$env:VDS_MODELS = "$base/models"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$dest = Join-Path $env:TEMP ("qtt-860m-" + [guid]::NewGuid())
& $py "$dir/campaign.py" "$dest"
& $py "$dir/summarize.py" "$dest" --out "$dest/analysis"
~~~

如需复核工作区估算，在上述固定环境、合成进程全部结束后单独运行下列命令。此步骤使用 GPU 上的 MIOpen 描述符，读取两个模型的 tokenizer 配置，不重跑 TTS。若只复验已存数值，verify.py 即可。

~~~powershell
& $py "$dir/decoder_probe.py" "$dir/raw" --out "$env:TEMP/qtt-recalculated/decoder-workspaces.json"
~~~

只发布各工作进程的 JSON、配对表与汇总。日志和参考音频留在本机。控制进程依靠原子写入的 done 标志判断正常结束，Windows 下子进程和独立查询进程按运行时约定使用 hard_exit。查询程序先写出 JSON 再退出。raw 文件保留采集时的 CRLF 字节，以便复验原始文件哈希。
