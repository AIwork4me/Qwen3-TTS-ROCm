# demo_input.md — 演示输入（PUB01）

## 输入文本（F01 冻结：casting_short_vd，108 字符）

> 你有没有想过，我们的个人电脑，也可以成为一个人工智能实验室？借助 AMD Ryzen 处理器、
> AMD Radeon 显卡，以及开源 GPU 计算平台 ROCm，我们可以一起探索人工智能背后的计算原理。

（含英文技术术语 AMD Ryzen / AMD Radeon / GPU / ROCm；发音词典 V1.8.0：ROCm→"Rock 'em"）

## Voice Description（F01 V4.0）

> A sophisticated female science documentary narrator in her early thirties, with a warm,
> silky, resonant mid-to-low register voice. She is a native Mandarin speaker with clear
> articulation and standard broadcast pronunciation.

## 冻结条件

| 项 | 值 |
|---|---|
| 模型 | Qwen3-TTS-12Hz-1.7B-VoiceDesign（快照 1fb7c3d2…） |
| 精度 | BF16 |
| 采样 | qwen-tts 0.1.1 checkpoint 默认（do_sample、temperature 0.9、top_k 50、top_p 1.0、repetition_penalty 1.05；subtalker 同） |
| Seed | 101（官方与 Graph 相同 seed） |
| EOS | 自然结束（无 max_new_tokens 截断） |
| batch | 1 |
| 平台 | RX 7900 XTX (gfx1100) · Windows 11 · torch 2.12.0+rocm7.14.1 · HIP 7.14.60850 |

## 场景

- A（官方）：官方 PyTorch 原生推理（SDPA MATH 注意力在本平台自动生效）→ `official_demo.wav`
- B（加速）：F4 Full HIP Graph（同一文本/描述/seed/采样）→ `hip_graph_demo.wav`
- 两者输出**逐字节一致**（codec tokens、原生 PCM、WAV 文件全部逐位一致，
  见 `audio/representative_pair_manifest.json` 与 `data/pcm_difference.json`）。
- 对应运行代码：`code/official_inference_example.py` 与 `code/hip_graph_inference_example.py`。

正式性能口径见 `data/formal_performance.json`（五进程预注册矩阵，2.9536× 主结论）；
单会话演示耗时见 manifest 的 `fresh_run_timing`（演示性数据，不是正式统计）。
