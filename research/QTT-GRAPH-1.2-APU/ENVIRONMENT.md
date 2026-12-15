# APU00 · Windows 设备记录

独立克隆 C:/Users/rocm/QTT-APU12，分支 research/qtt-graph-1.2-windows-gfx1151。没有其他 worktree，启动时现有 Python 服务是 Visual Lab 和 shortlab，未更改它们或系统电源设置。其他应用活动没有完全隔离。起始 main 为 7d26f05。PR #4 和 #5 是未合并的平行研发与产品包，前者包含共用运行时相关改动，二者都不在 #6 祖先链，未引入。详见 [基线与统计约定](EXPERIMENT_PROTOCOL.md)。

| 设备或软件 | 记录 |
|---|---|
| CPU | AMD Ryzen AI Max+ 395，32 个逻辑处理器 |
| GPU | AMD Radeon(TM) 8060S Graphics，gfx1151，HIP integrated=1 |
| 执行资源 | HIP MultiprocessorCount 与 PhysicalMultiProcessorCount 均返回 20，WarpSize 32。记录运行时枚举口径，未将此数换算成产品标称 CU |
| Windows | Windows-11-10.0.26300-SP0，驱动 32.0.22032.6002 |
| UMA | 系统 131072 MB，OS 可用容量 126616 MB。DXDiag Dedicated 4096 MB，Shared 101292 MB，Display 105388 MB。PyTorch 可见 101292.6 MiB |
| 电源 | Performance。HIP 报告峰值时钟属性 2900000 / 800000 kHz，非实时采样。温度、瞬时频率和功耗 UNAVAILABLE |
| 软件 | Python 3.12.13，torch 2.14.0+rocm10.2.0，torch.version.hip 7.17.26434，hipRuntimeGetVersion 71726434，ROCm SDK 10.2.0，transformers 4.57.3，qwen-tts 0.1.1 |
| 精度 | BF16，未改权重，不替换 PyTorch Kernel，未启用 CPU 推理 |

[指纹 JSON](evidence/environment.json) 的 HIP 属性数组依次为本机头文件枚举号、调用返回码、数值。Allocated 为活跃张量峰值，Reserved 为缓存分配器保留峰值，Graph Pool 为请求结束时进程私有池段之和，均不能与系统 Shared 或 Dedicated 相加。

| 模型 | 本地快照目录 | 主权重SHA256 |
|---|---|---|
| Qwen3-TTS-12Hz-1.7B-Base | fd4b254389122332181a7c3db7f27e918eec64e3 | 38fc7fc51c5e776e840414b6fd443962e9411b9654888fd7913e4da643cb857c |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | 5ecdb67327fd37bb2e042aab12ff7391903235d3 | 391e8db219f292c515297cdceeb43e4eae67cdde35fa57e79a6a8a532fca0522 |

配置、分词器及语音解码权重完整 SHA256 见指纹。两套主权重与 tokenizer 权重均在 [历史审计](../QTT-GRAPH-1.0/evidence/r0_recovery_audit.json) 找到相同摘要。快照目录名只作本地 revision 线索。沿用 [F01](../QTT-GRAPH-1.0/configs/f01_assets.json) 内嵌 V4.0 描述、1.8.0 词典和相同原文转换。历史工程参考 WAV 未随仓库发布，依原配方重建 B2 seed 101、PCM16，SHA256 为 b5919ddae1ff786e6067ed1158f1adcd9199f8f1baead1b4dca72cd68b90d294，原值 a31d33dd995fd7ea1e41ac08820e929320e138b668c81bda5b60100dac7b38f0。因此 Base 是**新参考工作负载**，仅本机两臂共享相同实际 Prompt。未上传参考音频。
