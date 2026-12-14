# 严格逐位验证

比较生成的 int64 码、包含参考前缀的完整解码器输入、原生 float32 PCM 的形状、dtype 与连续字节 SHA256。哈希前没有重采样或类型转换。另对保存的原始数组按等宽无符号整数位模式逐元素比对，独立检查容器哈希。终止证据来自 talker.generate 返回序列，最后一个 token 必须是 2150。Base 只取新增帧为分母。模型默认 8192，旧脚本的 2048 推断未用于验收。

| 证据 | 结论 |
|---|---|
| [T1–T3](evidence/verify_sdpa_math.json) | Predictor eager 与图各 465/465 步 logits 一致，捕获不改变默认随机流，同 seed 可复现，换 seed 有变化 |
| T4–T5 | 精简循环及精确 KV 长度通过，图与 eager hidden 一致 |
| T6–T7 | 512、1024、2048 的原始桶均有 logits 分叉，逐帧强制轨迹 0/31。有效 KV 在步骤 0、14、29 均不相同。脚本 OK 仅表示探针执行完毕 |
| T8–T9 | F2 一致，原始 F3/F4 失败。微基准只作机制参考 |
| [多请求与次序](evidence/sampling.json) | 48 token 定长。A→B→A、不同描述、温度和子采样温度，F0/F2 各 6/6。F5 在短请求选 F2。42、242、424 的 F2 均精确，原始 F4 分叉 |
| [容量拒绝](evidence/fallback.json) | 预拒绝零重放、中途拒绝 116 次重放后恢复 RNG。两次重跑及下一条不重设 seed 的 B1 都与干净流一致 |
| F2 拒绝 | 第 11 次 Predictor 采样前注入一次 UnsupportedGraph，227 次重放，完整请求、后续流和未注入的连续两次生成均精确。未声称任意异步 HIP 错误可恢复 |
| [边界](evidence/boundary.json) | seed 112，l0=853，cap=2048，生成上限 1100，实际 1099 帧、KV=1952，码与 PCM 相同。末 token 15，非自然 EOS，排除。限制 1024 时完整回退到相同固定轨迹 |
| [修正分桶连续流](evidence/stream.json) | seed 301、无重设、重设 301 的检查为 [True, True, True] |
| 自然 EOS | 两次独立正式矩阵见 [逐进程账本](FORMAL_PERFORMANCE_REPORT.md)，长文另计 |

[真实示例](education/data/proof.json) 中 3392 个 token、407040 个 PCM 样本，B1、F2、修正版 F4 逐位相同。原始 F4 在共同帧内 3199 个 token 不同，另多出 80 个，首差零基 [1,3]。[所有分叉的计数](evidence/ablation_differences.json) 只在共同区间计差，未配对尾部单列。没有听审、代理音质指标或跨设备声纹结论。
