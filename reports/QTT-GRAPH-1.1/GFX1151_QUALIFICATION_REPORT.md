# QGC11 — gfx1151（Radeon 8060S）Qualification Report

状态：**NOT_RUN / BLOCKED（设备不可访问）**——本任务执行机为 RX 7900 XTX（gfx1100），无可远程访问的 AMD Ryzen AI MAX+ PRO 395 / 8060S 环境。按任务书：不阻塞 gfx1100 与产品集成，不推断 gfx1100 结果到 gfx1151。

## 已交付的可移植验收任务包（单命令）

```
# 在 8060S 真机上（Qwen3-TTS-ROCm 仓库根目录，.venv 与 models/ 就绪后）：
bash research/QTT-GRAPH-1.1/scripts/gfx1151_qualify.sh
```

步骤（任一失败即停止，禁止放宽门禁）：
0. 指纹 + auto 选择检查（预期 `verified_platform=False → official`——gfx1100 指纹不含 gfx1151）
1. SDPA 平台定性（math/flash/mem-efficient/eager——**不假设 gfx1100 的融合后端失败在此重现**）
2. 图能力 T1–T9（生产路径 `--step-attention official`）
3. 五后端端到端逐位一致（diag_frames，断言 equal_official 全真）
4. 采样/RNG/长文本分桶（verify_sampling，VERDICTS 全真）
5. 容量/回退/OPEN 守卫（verify_open_and_fallback）
6. 稳定性冒烟（可扩至正式 100 请求套件）
7. `qtt_runtime.selftest --gpu`（含 auto 路径逐位一致）

通过后才允许：把**实测指纹**加入 `runtime/qtt_runtime/select.py::VERIFIED_PLATFORM`，并以实测数据决定 F4/F5 选择（不复制 gfx1100 结论）。日志落 `research/QTT-GRAPH-1.1/evidence/gfx1151/`。

## 环境准入清单（QGC11-A，待真机填写）

GPU / GFX 架构 / 驱动 / ROCm / HIP / PyTorch / transformers / qwen-tts / 统一内存配置 / 可见内存 / 模型 revision——脚本第 0 步自动导出大部分；其余人工补记。

## 对本次 Mission 的影响

- gfx1151 相关的一切生产开关保持关闭：`auto` 在该平台将选 `official`（fingerprint mismatch → fallback），显式图请求被 `UnsupportedPlatform` 拒绝。
- RVL 侧若在 8060S 机器运行：默认即安全回退，无需用户操作；加速资格待上述任务包在真机执行并通过后再开启。
