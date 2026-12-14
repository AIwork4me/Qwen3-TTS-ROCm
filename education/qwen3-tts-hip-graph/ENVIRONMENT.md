# ENVIRONMENT.md — 平台与软件指纹（全部真机核验）

## 硬件

| 项 | 值 |
|---|---|
| GPU | AMD Radeon RX 7900 XTX（gfx1100） |
| 显存 | 24 GB（审计时空闲 23.8 GB） |
| 平台 | Windows 11（Windows Native，非 WSL2） |
| 驱动 | 32.0.32029.2010（封存指纹核验值） |

## 软件

| 项 | 值 |
|---|---|
| Python | 3.12（仓库 venv） |
| PyTorch | 2.12.0+rocm7.14.1 |
| HIP | 7.14.60850（`torch.version.hip`；`torch.version.cuda=None`） |
| transformers | 4.57.3 |
| qwen-tts | 0.1.1 |
| 精度 | BF16（全程未降） |
| 绘图（本轮新增） | matplotlib 3.11.2、numpy 2.5.5（仅离线图表，不进入任何测量路径） |

## 模型快照（冻结）

| 模型 | 快照 |
|---|---|
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `1fb7c3d2…` |
| Qwen3-TTS-12Hz-1.7B-Base | `45feed57…` |
| Qwen3-TTS-12Hz Tokenizer | 随模型 |

采样：qwen-tts 0.1.1 checkpoint 默认（`sampling_config_hash 96bfa050…` 全程一致）；
每请求 `torch.manual_seed(seed)`。`exact_max_cap=2048`，`step_attention="auto"`（官方精确注意力）。

## 输入资产（F01 冻结，V1.8.0 词典 + V4.0 声音描述）

`research/QTT-GRAPH-1.0/configs/f01_assets.json`
（VoiceDesign 文本 casting_short_vd / new_text_a / new_text_b / new_text_c_full_regression，
Base ICL 同文本 + ENGINEERING_TEST_ONLY 参考音频）

## 已验证平台门控

`qtt.select` / `qtt_runtime.select` 仅在上述指纹上允许安装图后端；其它平台显式拒绝
（见 `data/verified_scope.json`）。

## 环境备注（如实记录）

- 会话继承环境变量 `HIPRTC_COMPILE_OPTIONS_APPEND` 指向用户另一项目的 miopen_shims
  include 目录；正式历史实验在同一环境完成。
- 本机另有两个 uvicorn 服务进程（rvl-work 会话，端口 8799，不占显存，与封存分支无关）。
