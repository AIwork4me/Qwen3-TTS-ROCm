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

## 修正前后的补充验证

原始 F4 在 [fresh 与 no-reseed](evidence/fallback.json) 两项中失败，首差分别为零基 [2,3]、[0,0]。这两条没有触发拒绝，与同一文件中通过的两种拒绝回退分开判定。原始 F1、F3、F4 在六种定长采样中各仅 1/6 一致。F5 的短轨迹调度至 F2。

[修正后的 T7](evidence/corrected_trajectory.json) 在 384 桶复用相同的官方条件与强制码轨迹。单步和融合两种路径各 31/31 帧 logits 逐位一致，所有强制码相同，步骤 0、14、29 的有效 KV 字节一致。[修正 F4 的六组采样](evidence/corrected_sampling.json) 复用 [原始 B1](evidence/sampling.json) 的六条参考，输入、输出、末码、有效长度、重放数和 RNG 均通过检查，覆盖 A→B→A、另一条描述与温度变化。定长 48 上限的结果只用于诊断。
