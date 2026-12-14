# code_snippets.md — PUB06 核心实现源码素材

来源：`research/QTT-GRAPH-1.0/qtt/core.py`
Commit：远端 main `a735a3b`（PR #6 已合并）/ 本地内容等价 `8b53e17`
行号对应该文件在上述 commit 的实际位置。所有片段为逐字摘录（省略处用 `...` 标注）。

---

## S1 — StaticCache 预分配（图所需稳定张量地址）

`qtt/core.py:308-313`（`TalkerStepRunner.__init__`）

```python
self.cache = StaticCache(config=talker.model.config, max_batch_size=1, max_cache_len=self.cap,
                         device=dev, dtype=dt)
mcfg = talker.model.config                      # allocate now: `begin()` may run before any
self.cache.early_initialization(                # `update()` and the buffers must exist outside capture
    1, mcfg.num_key_value_heads, getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads),
    dt, dev)
```

配套静态缓冲区（同函数 `qtt/core.py:315-328`）：

```python
self.ctrl = torch.zeros(2, dtype=torch.long, device=dev)      # [token, cache_position]
self.l0 = torch.zeros(1, dtype=torch.long, device=dev)
self.trail = torch.zeros(TRAIL_CAP, 1, H, dtype=dt, device=dev)
self.hidden = torch.zeros(1, 1, H, dtype=dt, device=dev)
self.kp = torch.arange(self.cap, device=dev)
self.zero = torch.zeros((), dtype=dt, device=dev)
self.neg = torch.full((), torch.finfo(dt).min, dtype=dt, device=dev)
```

要点：容量固定（bucket），K/V 与控制量都是**设备端常驻张量**，地址在图生命周期内不变——
这是 capture 的前提。官方 DynamicCache 每步追加/重分配，形状与地址都不稳定，无法进图。

---

## S2 — 设备端 4D 加性掩码（替代 eager_mask 的 H2D）

`qtt/core.py:353`（`step` 内，同式在 `step_eager` `qtt/core.py:385`）

```python
mask = torch.where(self.kp <= pos, self.zero, self.neg).view(1, 1, 1, self.cap)
```

要点：掩码由**设备端**比较 `kp <= pos`（`kp`=缓存容量索引张量，`pos`=cache_position）就地生成，
零 host 参与。历史 H2D 问题：官方 `masking_utils.eager_mask` 用
`torch.tensor(0.0, device=cuda)` 做 H2D 拷贝（模块 docstring `qtt/core.py:13-17` 明确记录
"whose torch.tensor(0.0, device=cuda) H2D copy makes capture impossible"）。
 transformers 4.57.3 对已是 4D 的掩码直接透传，从而绕过 eager_mask 且不改 transformers。

---

## S3 — Predictor 15 步官方循环（图内逐位一致采样）

`qtt/core.py:222-245`（`PredictorRunner.frame`，节选）

```python
for s in range(self.n_steps):
    if s == 0:
        out = pred(inputs_embeds=inputs_embeds, past_key_values=cache, cache_position=self.cp[0],
                   position_ids=self.cp[0].view(1, -1), attention_mask=self.am[0], ...)
    else:
        out = pred(input_ids=tok, past_key_values=cache, cache_position=self.cp[s], ...)
    logits = out.logits[:, -1, :]
    scores = self.processors(input_ids, logits.to(copy=True, dtype=torch.float32))
    if forced is not None:
        next_tokens = forced[s:s + 1]
    elif self.do_sample:
        next_tokens = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1).squeeze(1)
    else:
        next_tokens = torch.argmax(scores, dim=-1)
    input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
    tok = input_ids[:, -1:]
```

要点：不是重写模型，而是把官方 `_sample` 循环**原样展开**——官方前向、官方 logits
processors、官方 multinomial 采样顺序。图安全处理器白名单见 `qtt/core.py:160-164`。

---

## S4 — 图捕获（侧流预热 + fork_rng 保护 RNG 流）

`qtt/core.py:108-132`（`capture_graph`）

```python
dev = torch.cuda.current_device()
with torch.random.fork_rng(devices=[dev]):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            if reset is not None:
                reset()
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    if reset is not None:
        reset()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
```

要点：`fork_rng` 保证捕获/预热期间图内 multinomial 消耗的 RNG 不扰动外层 eager 采样流
（QGC15 修复，见 `RNG_CACHE_FALLBACK_CORRECTNESS.md`）。

---

## S5 — 每帧主回放（F4：一次 replay = 一帧）

`qtt/core.py:731-758`（`GraphRuntime._loop`，节选）

```python
# ---- graph step ----
if l0 + k >= runner.cap:                                   # bucket exhausted -> grow
    new = self._runner(self._capacity(...), runner.pred)
    new.copy_state_from(runner, l0 + k, k)
    runner = new
    self.stats["grows"] += 1
...
runner.ctrl[0] = int(next_tokens[0])                      # host-visible token
runner.ctrl[1] = l0 + k
if self.backend == "static_eager":                        # F1 control: same step, NO graph
    with runner.attention():
        runner.step_eager()
    self.stats["eager_frames"] += 1
else:
    runner.graph.replay()
    self.stats["replays"] += 1
    self.stats["graph_frames"] += 1
self.stats["frames_by_attention"][runner.attn] += 1
frames.append((((runner.hid[k],), runner.codes[k:k + 1])))
out = _StepOut(runner.logits, None)
k += 1
```

要点：图外的每帧工作只剩：外层采样 `_draw`（官方 logits processors + multinomial）、
EOS 停止检查、控制量写入、（必要时）bucket 增长。图内：predictor 15 步 + talker 一步。

---

## S6 — 图的安装与卸载（实例级拦截，OPEN-1 防叠加）

`qtt/core.py:560-591`（`GraphRuntime.install`，节选）与生产入口
`runtime/qtt_runtime/select.py` 的 `graph_backend(tts, backend="auto")`：

```python
pred, tk = self.talker.code_predictor, self.talker
if self.backend in ("pred_graph", "hybrid"):
    orig = pred.generate
    ...
    pred.generate = generate
    self._installed.append((pred, "generate", orig))
if self.backend != "pred_graph":
    orig = GenerationMixin.generate
    ...
    tk.generate = generate
```

要点：只在实例上临时替换 `generate` 入口，不修改 site-packages；同一实例禁止叠加第二个
runtime（OPEN-1 防护，`qtt/core.py:563-570`）。

---

## 生产调用入口（用户侧完整调用）

`runtime/qtt_runtime/__init__.py`（docstring，原文）：

```python
from qtt_runtime import graph_backend
with graph_backend(tts, backend="auto") as sel:
    print(sel.backend, sel.reason)     # e.g. rocm_graph / verified platform: ...
    wavs, sr = tts.generate_voice_design(text=spoken_text, instruct=voice_description)
```
