#!/usr/bin/env python
"""minimal_hip_graph_demo.py — HIP Graph 捕获/回放最小教学示例（RX 7900 XTX 实机验证）。

用纯 PyTorch 原生算子演示 CUDA/HIP Graph 的两个核心动作：
  1. Capture  —— 在侧流上预热后，把一段固定的计算序列录制成图；
  2. Replay   —— 每次只提交一次回放，Host 不再逐个算子提交 kernel。

计算内容刻意选成"大量微秒级小算子"的串联（300 个逐元素/规约微操作），这正是
LLM decode 每帧的真实形态：单步 GPU 耗时极小，eager 模式下 host 逐个提交的开销
反而成为瓶颈。HIP Graph 用一次 replay 替换全部逐算子提交。

运行（仓库根目录）：
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -I \
      education/qwen3-tts-hip-graph/code/minimal_hip_graph_demo.py

教学简化说明：真实 Qwen3-TTS 加速实现（research/QTT-GRAPH-1.0/qtt/core.py）在此基础上
增加了 StaticCache 预分配、设备端 4D 掩码、图内采样与 bucket 增长；本示例只演示
Capture/Replay 机制本身，不冒充完整实现。
"""
import os
import sys
import time

import torch


def tiny_chain(x):
    """约 300 个微秒级微操作（模拟 decode 每帧的小算子串），形状固定。"""
    for _ in range(100):
        x = x * 1.0001
        x = x + 0.0001
        x = torch.rsqrt(x.abs().mean(-1, keepdim=True) + 1e-6) * x
    return x


def bench(fn, n_iter=50):
    """计时：CPU 连续提交 n_iter 次，最后同步一次（模拟真实 decode 的提交节奏）。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_iter * 1e3


def main() -> int:
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | HIP {torch.version.hip}")

    x = torch.ones(1, 64, device=dev, dtype=torch.bfloat16)

    # ---------- eager：每个微操作一次 host 提交 ----------
    out_eager = tiny_chain(x.clone())
    ms_eager = bench(lambda: tiny_chain(x))

    # ---------- capture（图捕获） ----------
    static_in = x.clone()
    static_out = torch.zeros_like(out_eager)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                     # 侧流预热（分配/内核选择在此稳定）
        for _ in range(3):
            static_out.copy_(tiny_chain(static_in))
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):                      # 录制：整段序列进入一张图
        static_out.copy_(tiny_chain(static_in))

    # ---------- replay（一次回放 = 一次 host 提交） ----------
    def replay():
        static_in.copy_(x)                         # 只更新输入缓冲区
        g.replay()

    replay()                                       # 首次回放
    torch.cuda.synchronize()
    assert torch.allclose(static_out.float(), out_eager.float(), atol=1e-2), "graph output mismatch"
    ms_graph = bench(replay)

    # ---------- 结果 ----------
    print(f"eager  : {ms_eager:8.3f} ms/次   （约 300 个微操作逐个提交）")
    print(f"graph  : {ms_graph:8.3f} ms/次   （1 次 replay = 1 次 host 提交）")
    print(f"加速   : {ms_eager / ms_graph:5.2f}x")
    print("说明：单操作 GPU 计算微小时收益最大；若单操作本身计算量大（GPU-bound），收益会缩小。"
          " Qwen3-TTS 每帧约数千个微秒级小算子，eager 的 host 提交开销正是瓶颈（见正文）。")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)      # Windows ROCm 平台退出阶段可能悬挂，强制安全退出
