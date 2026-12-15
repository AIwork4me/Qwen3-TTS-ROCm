# Radeon 8060S 跨架构研究终审

审阅对象为 [PR #8 的 f67b844](https://github.com/AIwork4me/Qwen3-TTS-ROCm/commit/f67b844914ed731b867a3084403ebbbac6b91dff)。基线 main 为 a735a3b694c43640d3587aa1ac55ee4674da2cce，其 Git tree 与 PR #6 封存提交 cf1dfb2 相同。本轮只做离线复核、选择器回归和材料封存，未重跑正式 GPU 实验。

## FINAL01　从原始进程文件重建

[独立程序](scripts/final_audit.py) 直接读取 formal_raw 和 narrow_raw。重建时不导入原统计脚本，不读取派生报表、manifest 或账本。按模型、进程序号、场景和预注册 seed 限定每轮十份进程文件，只允许每个键恰好一条 B1 和一条指定 Graph 记录。检查干净工作树、完成状态、输入和原始输出摘要、解码器输入、帧数、采样率、有效 KV、配置上限、自然 EOS 2150、重放和回退。原生数组另从恢复目录直接逐字节复验。

| 轮次 | 进程 | Warm 精确对 | 新捕获 | 回退 | Replay / 新增帧 | VoiceDesign 几何平均 |
|---|---:|---:|---:|---:|---:|---:|
| Predictor F2 | 10 | 60/60 | 0 | 0 | 17580 / 17580 | 1.8379× |
| 修正桶 F4 | 10 | 60/60 | 0 | 0 | 17580 / 17580 | 1.4536× |

[重建结果](evidence/final/rebuilt.json) 逐进程保存源文件 SHA256，逐场景保存两个耗时中位数、配对比中位数、中位数之比、实时倍率与两类区间。每场景五个进程、每进程三个 seed。用 NumPy 批量生成 4000 次索引，分别重采样 15 对（seed 0）和五个进程簇（seed 1）。主区间为进程聚类区间。八组数据的这些指标与原报表在绝对误差 1e-12 内一致。

两轮 B1 共 120 条，按四场景 × 三个 seed 分成 12 组。每组十条记录的输入、Token 和原生 PCM SHA256 全部一致。重建文件的 B1_cross_round_seconds 保留每个键的三个摘要与十个实测秒数。不同轮次的 B1 中位数差异仍在，缺少独立控制实验，原因未定。

另验长文 F2，单对 415.100 → 263.832 秒，1.5734×，2365 帧，包含 245.4 ms 捕获，未计入 Warm 矩阵，不提供单对 CI。

## FINAL02　可引用的结论

> 在 Windows Native Radeon 8060S 上，以官方 SDPA MATH 为同轮基准，Qwen3-TTS VoiceDesign 短句和技术段的配对加速中位数取几何平均，F2 为 1.8379×，修正静态分桶的 F4 为 1.4536×。包含 Base ICL 的两轮各 60 对均达到 Codec Tokens 与原生 PCM 逐位一致。RX 7900 XTX 的 2.9536× 是该机 F4 的独立封存结果。

- [默认 B0](OFFICIAL_PYTORCH_BASELINE.md) 在本机由 Flash 和 Efficient 完成推理，与 B1 输出不同。上述无损倍率仅适用于 B1。两轮 B1 独立，不能据此比较 F2 与 F4 绝对速度。[同进程补充实验](benchmark/matched.csv) 每场景只有一组。
- [原始 F4](evidence/ablation_differences.json) 四个自然场景全部分叉。短句 seed 101 的第一处不同为零基 [1,3]。[固定有效 KV=269](evidence/width.json) 时，补到 384 为零差，补到 512 出现 42 个 BF16 输出差异，同宽的 eager 和 Graph 在所测点一致。该对照只定位到当前工作点对宽度敏感。具体设备规约次序未测。修正分桶 60/60 不能证明任意输入均精确。
- [CPU Trace](PROFILING_AND_MECHANISM_REPORT.md) 中 B1 的 29,880 条 ATen 调用覆盖整帧前向，原始 F4 的两条只覆盖重放调用。两者不计算降幅。GPU 活动和内核计数不可见，APU08 仍为 PARTIAL。
- [跨机比较](CROSS_ARCHITECTURE_REPORT.md) 中硬件、内存体系、软件栈均不同。两套模型主权重摘要可对齐，Base 的工程参考音频已重建，和历史文件摘要不同。结论只涉及同机配对。

## FINAL03　共用选择器与 CI

相对 main，共用 select.py 在旧指纹上增加 win32，并从 sys.platform 取值。既有 gfx1100 的 Windows 组合保留原资格。普通 auto 在本机 gfx1151 仍走官方，F2 研究入口需要显式调用及精确环境匹配。修正桶 F4 仅为实验配置。

[选择器回归](evidence/final/selector.json) 运行真实选择逻辑，模拟安装与注意力探针。Windows gfx1100 使用冻结的历史参数。Linux 和 WSL2 使用 linux 平台值，另测缺失 OS、gfx1151、逐项软件失配与本机实际指纹。未匹配组合拒绝未经授权的显式图后端。[原门禁测试](evidence/final/gate.log) 同样通过。没有在本机重跑 gfx1100。

针对 [main 日志](https://github.com/AIwork4me/Qwen3-TTS-ROCm/actions/runs/49185928341) 和 [PR 日志](https://github.com/AIwork4me/Qwen3-TTS-ROCm/actions/runs/49233095593)，两边均为 Ruff 0.17.7。[逐条记录](evidence/final/lint.json) 依据 Git 原文未变行映射，保留文件、规则、完整消息、列、原始行 SHA256 和双方行号，按多重集比较。**422 条匹配，10 条发生行号移动，新增 0，消失 0**。Windows 上同版 Ruff 对两个 Git 快照分别复现 391 条，另 31 条为 Ubuntu CI 的 EXE001，已纳入上述线上对照。Python 3.12 在仓库 Ruff 步骤失败，后续单测未运行。没有关闭 CI 门禁或改写历史文件，仍需维护者判断合并条件。

## 离线复核

在仓库根目录运行，使用 Python 3.12 与 NumPy 2.2.6，选择器另需已安装的项目环境。请保留断言。比较命令需要完整 Git 历史及两份事先下载的失败日志。

```powershell
$a = "research/QTT-GRAPH-1.2-APU"
python "$a/scripts/final_audit.py"
python "$a/scripts/review_selector.py"
python research/QTT-GRAPH-1.1/tests/test_select_gate.py
python "$a/scripts/review_lint.py" main.log pr.log
python "$a/scripts/seal.py"
```

日志来自 `gh run view 49185928341 --log-failed` 和 `gh run view 49233095593 --log-failed`。复核后续提交时，在第二个路径后追加该次完整 HEAD 与运行 ID。

## FINAL04　原始资产与恢复点

原始目录为 `C:\Users\rocm\QTT-data12`。按 [逐文件清单](evidence/local_manifest.json) 归档 1109 个文件、1,952,012,537 字节，含 Token / Native PCM 数组、正式进程记录、原始 Trace、宽度探针、失败样本、源码、环境与模型摘要。未将模型权重、工程参考或私人诊断文件上传到 GitHub。

新建恢复目录 `C:\Users\rocm\QTT-Archive\QTT-GRAPH-1.2-APU-FINAL`。两个 ZIP 均已解压到独立目录并逐文件复验。[备份索引](evidence/final/recovery.json) 记录字节数、位置与 SHA256。

| 文件 | 内容 | SHA256 |
|---|---|---|
| raw-f67b844.zip | 原始数据与 local_manifest.json | `f4b27f2b6558faf62defc3200f3b323eb24be4412aa318e16a79dc4b5f48562b` |
| education-ci.zip | 89 份更新后教学文件和两份 CI 日志 | `5429a076f233486dbd2220d6357ae13035be1635208c6aefcc60ea20f87766ca` |

本机只识别到一块 NVMe。原目录和恢复点位于同一物理盘。当前可以恢复目录误删，不能保证整盘故障后恢复。未核实独立介质或异地副本，未向外部服务同步。归档含本机诊断及工程参考，按本机私有数据保管。

恢复时先用 Get-FileHash 比对两份归档摘要，再解压到新的空目录。已验证的恢复根为上述备份目录下的 restore-test，raw 子目录可直接传给 seal.py。

```powershell
$v = "$HOME/QTT-Archive/QTT-GRAPH-1.2-APU-FINAL"
Get-FileHash "$v/*.zip" -Algorithm SHA256
python "$a/scripts/seal.py" --raw "$v/restore-test/raw"
python "$a/scripts/review_lint.py" "$v/restore-test/ci/main.log" "$v/restore-test/ci/pr.log"
```

## FINAL05　交付边界

[PR #8](https://github.com/AIwork4me/Qwen3-TTS-ROCm/pull/8) 记录最终提交及复核后的远端检查状态。[SHA256SUMS](SHA256SUMS) 覆盖本研究目录除清单自身外的交付文件。科研复核结束，提交维护者评审。历史 CI 失败仍需处理，未自动合并。
