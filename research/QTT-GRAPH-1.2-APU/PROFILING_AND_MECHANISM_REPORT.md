# 一帧的主机工作

[CPU Chrome Trace](education/traces) 为真实 torch.profiler 原始导出，gzip 解压后可用 Perfetto 打开。单帧范围为第 3 次解码前向。另一次独立前 16 帧运行用 perf_counter 和 HIP Event，事件区间可包含主机等待和队列空隙。F4 只量重放调用，未含外层采样、EOS 判断和参数更新。原始 F1、F4 在此轨迹已分叉，不能将该 Trace 冒充修正版或正式成绩。

| 后端 | 范围 | ATen调用 | item | Host均值ms | Stream均值ms |
|---|---|---|---|---|---|
| B1 | talker_frame | 29880 | 32 | 129.912 | 133.213 |
| F1 | static_frame | 29228 | 0 | 99.636 | 106.222 |
| F2 | talker_frame | 8398 | 2 | 74.486 | 78.424 |
| F4 | full_replay | 2 | 0 | 7.531 | 75.164 |

B1 的 16 帧内有 240 次 Predictor 前向，内层 generate 在外层 Talker 前向累计主机区间中占 **77.31%**，包含等待，不能当作纯 CPU 开销或整句占比。Talker 先做一次预填充，每新增一帧消耗一个首码，5 层 Predictor 自回归补 15 组，28 层 Talker 更新缓存并生成下一组 logits。28 + 15×5 = 103 次 SDPA。最后把整段离散码交给 Speech Tokenizer，每帧 1920/24000 秒。

## CPU 事件数 / self 毫秒

| 事件 | B1 | F1 | F2 | F4 |
|---|---|---|---|---|
| aten::mm | 737 / 22.21 | 737 / 20.29 | 197 / 5.09 | 0 / 0.00 |
| aten::bmm | 222 / 8.53 | 222 / 7.30 | 57 / 1.94 | 0 / 0.00 |
| aten::addmm | 15 / 0.93 | 15 / 0.80 | 0 / 0.00 | 0 / 0.00 |
| aten::_scaled_dot_product_attention_math | 103 / 2.16 | 103 / 1.63 | 28 / 0.39 | 0 / 0.00 |
| aten::multinomial | 15 / 0.36 | 15 / 0.46 | 0 / 0.00 | 0 / 0.00 |
| aten::_local_scalar_dense | 32 / 22.13 | 0 / 0.00 | 2 / 37.90 | 0 / 0.00 |
| aten::cat | 517 / 3.68 | 446 / 3.09 | 172 / 1.14 | 0 / 0.00 |
| aten::rsqrt | 428 / 1.59 | 428 / 1.60 | 113 / 0.41 | 0 / 0.00 |
| aten::cos | 16 / 0.21 | 16 / 0.10 | 1 / 0.01 | 0 / 0.00 |
| aten::sin | 16 / 0.13 | 16 / 0.08 | 1 / 0.01 | 0 / 0.00 |
| aten::embedding | 30 / 0.25 | 30 / 0.10 | 16 / 0.05 | 0 / 0.00 |

相同输入下，F2 将内层循环重放一次，外层框架仍执行。ATen 主机调用从 29880 降为 8398，item 从 32 降为 2，真实输出未变。F4 仅见两次 fill_ 和重放标记。F4 的两条 ATen 事件只覆盖重放调用，B1 的 29,880 条覆盖整帧前向，不能计算两者的减少百分比。图重放减少了 Python、框架分派、标量读回和反复提交的机会，原有矩阵乘等计算仍然执行。不能将以上减少量全部换算成 Host Launch 时间。

本机 supported_activities 只有 CPU。GPU 活跃时间、空隙、精确 launch / Kernel / Graph Node 计数、各 GPU 算子耗时均 UNAVAILABLE。rsqrt、三角函数、cat 只是相关底层操作，不能断言是 RMSNorm、RoPE、KV 的完整耗时。详见 [16 帧记录](evidence/profB1.json)、[算子记录](evidence/B1-operators.json) 和 [分阶段实测](OFFICIAL_PYTORCH_BASELINE.md)。

[图 06](education/figures/06-wide-dark.svg) 以原始 F2 预热时 234.3 ms 构图成本除以短句平均每帧节省 60.73 ms，线性估计约 3.86 帧。单点近似，忽略解码器冷启动和固定成本，不能用作生产阈值。
