# 兼容改动与复现

**默认选择仍保守。** 共用 qtt/select.py 原指纹没有操作系统，现纳入 sys.platform，Linux 和 WSL 无法继承 Windows 资格。旧测试把本机必须是 gfx1100 写成断言，见 gate.log。保留原机断言，增加 1151 负例和 Linux 反例，见 gate2.log。未合并 #4/#5 的平行运行时，未修改 Kernel、模型和生成算法。

1. B1 实际开关必须固定。ensure_runnable_attention 只在默认探针失败时关融合，在这台机器不会自动固定 MATH。所有匹配实验显式关 Flash、Efficient、cuDNN SDPA 并开 MATH，覆盖 Tokenizer。
2. 原始 512 桶的短句第 2 帧第 4 码组开始分叉。固定 B1 首帧 28 层真实 Q/K/V，KV=269，重复 KV 头后不加掩码、添加同长零掩码、补至 270/288/320/384 均为零差。补至 512/1024/2048 各出现 42 个 BF16 输出差异。269 和 512 的图与同宽 eager 逐位相同。[隔离证据](evidence/width.json) 直接支持宽度敏感性。该结论只覆盖固定有效 KV=269 的这些工作点，具体底层规约顺序未实测。
3. 观察到 384→512 的 301 请求精确，才引入窄桶测试。[两条合成轨迹](evidence/bands.json) 在 201–1024 每个有效长度与就近桶比较无差，随后四个自然试点均匹配。配置在 [narrow_runtime](scripts/formal.py)，直接复用 GraphRuntime，initial_frames=1、buckets=(256,384,512,1024)、exact_max_cap=1024。修正配置单独做 60 对确认。超限返回官方，长文优先 F2。不能由这些离散测试推导数学边界。
4. [研究入口](scripts/qualified.py) 仅在本机精确 Windows、Python、驱动、HIP、PyTorch、依赖、模型文件集合和哈希匹配时安装 F2。采用官方 MATH 上下文，退出时恢复。F4 只在明确的复验脚本中使用。普通 auto 仍选官方。见 [VoiceDesign](evidence/logs/loader-vd.log) 与 [Base](evidence/logs/loader-base.log)。没有在本机重新执行 gfx1100。

原始证据不因修正而改判。研究入口用于本次单条默认采样，串行调用。上游并发、额外模型、批处理、任意驱动及其他语言不在资格范围。

锁定研究入口读取的环境 JSON 的 SHA256，并要求当前设备为 0。在其他机器重新生成环境清单不会自动授予资格。最后一轮 [VoiceDesign](evidence/logs/pinned-vd.log) 与 [Base](evidence/logs/pinned-base.log) 均在真实请求中复验，含 Linux 与驱动不符的拒绝断言。运行方式见 [复现指南](REPRODUCE.md)。
