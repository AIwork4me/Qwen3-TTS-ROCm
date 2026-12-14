# Radeon 8060S 技术视频素材索引

从 [教学讲解](TEACHING_NOTES_CN.md) 和 [动画数据](animation_data.json) 开始。图表可从 [清单](FIGURE_MANIFEST.json) 按图号、方向和主题选取。[横屏](figures/01-wide-dark.png) 与 [竖屏](figures/01-phone-light.png) 使用独立排版。wide 为 1920×1080，phone 为 1080×1920。SVG 可编辑，PNG 按 1.5 倍输出。dark 与 light 各一版，共 32 个版式、64 个文件。

默认环境为 [Windows gfx1151，ROCm 10.2，BF16](../ENVIRONMENT.md)。VD 是 VoiceDesign。每台设备都使用本机官方 B1 SDPA MATH。默认 B0 可用但输出不同。图 08 只展示短句，不能代替两场景几何平均。单点、插桩测量、示意步骤和正式样本需分开标示。

| 图 | 画面与建议用途 | 原始数据与口径 |
|---|---|---|
| [01](figures/01-wide-dark.svg) | 一帧的代价 | [模型结构](../evidence/model_structure.json)、[16 帧](../evidence/profB1.json)。VD 短句 seed 101，主机前向累计时间占比 |
| [02](figures/02-wide-dark.svg) | 主机提交和设备执行 | [运行时代码](../../QTT-GRAPH-1.0/qtt/core.py)。方块为原理示意，长度不代表时间 |
| [03](figures/03-wide-dark.svg) | 真实主机时间轴 | [时间片 ms](data/trace_spans.csv)、[均值](data/profile.csv)、[Trace](traces)。同一输入第三帧，原始分桶。每行原点独立 |
| [04](figures/04-wide-dark.svg) | 无损门禁与速度阶梯 | [单帧墙钟与倍率](data/ladder.csv)、[整句消融](../benchmark/ablation_summary.csv)。原始配置，APU 单对与 XTX 双 seed，失败格无无损倍率 |
| [05](figures/05-wide-dark.svg) | B1 和 F2 零差异 | [逐位证据](data/proof.json)、[Token 矩阵](data/matrix.csv)、[波形包络及差值](data/waveform.csv)。前 64 帧着色，全长 512 个分窗 |
| [06](figures/06-wide-dark.svg) | 捕获成本 | [线性估算](data/capture_model.csv)、[实测冷暖](data/cold_warm.csv)。帧数乘单帧节省毫秒再减捕获毫秒 |
| [07](figures/07-wide-dark.svg) | 长文容量选择 | [长文单对](../evidence/vdlong.json)、[边界](../evidence/boundary.json)。seed 104 完整 EOS，秒，含首次捕获 |
| [08](figures/08-wide-dark.svg) | 两机并排 | [各机 F4 配对](data/cross.csv)。短句 Warm 中位数，APU 使用修正分桶。另三场景见 CSV |

## 文件使用

- [B1.wav](audio/B1.wav)、[F2.wav](audio/F2.wav) 和 [F4-width.wav](audio/F4-width.wav) 是相同短句的真实一致样本。[F4.wav](audio/F4.wav) 是原始 512 桶的**失败对照**。四份来自不同调用，均为浮点 WAV，24 kHz。不要把 WAV 文件哈希当作 PCM 哈希。
- [data](data) 下同名 NPZ 包含 tokens 与 pcm，可直接用 NumPy 读取。[compare.py](../scripts/compare.py) 计算逐元素位模式差异、未配对尾部和绝对误差。不要用屏幕波形重合替代逐位核对。
- Chrome Trace 是原始 CPU 事件列表。解压 gzip 后在本地查看。F4 仅截取 replay 调用，含 3 条主机事件，图内算子不可见。图 03 以 record_function 时间戳重绘，未测得的 GPU 空隙留空。F1、F4 的 Trace 均为原始配置。
- 动画 JSON 每组都带证据编号、相对研究根目录的路径、范围、单位、平台和数据性质。illustrative 用于结构和线性估算，不能替代设备计时。measured 的派生统计应保留对应记录和分母。
- [生成脚本](../scripts/charts.py) 与 [数据脚本](../scripts/animation.py) 的执行顺序见 [复现说明](../REPRODUCE.md)。引用正式性能请用 [两轮独立结果](../FORMAL_PERFORMANCE_REPORT.md)，引用额外图收益请用 [同进程对照](../benchmark/matched.csv)。
