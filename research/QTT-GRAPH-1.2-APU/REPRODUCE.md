# 从原始记录复算与复测

从仓库根目录用 PowerShell 7，Python 3.12.13。统计仅需 NumPy 2.2.6。关闭 Python 优化，保留 assert。

```powershell
$a = "research/QTT-GRAPH-1.2-APU"
$py = (Get-Command python).Source
$env:PYTHONUTF8 = 1
$env:PYTHONPATH = "$PWD"
$env:HF_HUB_OFFLINE = 1
& $py "$a/scripts/seal.py"
& $py "$a/scripts/rebuild.py"
& $py "$a/scripts/compare.py"
& $py "$a/scripts/animation.py"
& $py "$a/scripts/seal.py"
```

第一步核对本目录 SHA256、账本与源记录。重建会覆盖派生结果。统计从两个 raw 目录分别产生 manifest、summary 和 CI。示例验证使用四份原生 NPZ 与 WAV 哈希。重新渲染图表另需 Playwright、Chromium 和中文字体，脚本为 charts.py，可设 CHROMIUM 指向本地 headless shell。浏览器与字体会影响 PNG 字节。脚本会读取相邻 1.0 与 1.1-S 的历史数据，请保留完整仓库。

## 原机复验

使用独立干净克隆，依赖和本地模型哈希见 [环境指纹](evidence/environment.json)。仓库 models/ 下放置 Qwen3-TTS-12Hz-1.7B-VoiceDesign 和 Qwen3-TTS-12Hz-1.7B-Base 两个本地目录或 junction，包含 speech_tokenizer。另需 soundfile。使用相同电源模式，避免竞争 GPU。每次使用空的外部输出目录。先做诊断，查看日志和逐位结果，再运行下一阶段。禁止将测试输出写回历史证据。

```powershell
$env:QTT_DATA = "$HOME/QTT-retest-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $env:QTT_DATA
Start-Process dxdiag.exe -ArgumentList "/whql:off /t `"$env:QTT_DATA\dx.txt`"" -WindowStyle Hidden -Wait
& $py "$a/scripts/environment.py"
& $py "$a/scripts/sequence.py" baseline profile verify
& $py "$a/scripts/sequence.py" formal
& $py "$a/scripts/bands.py"
& $py "$a/scripts/sequence.py" narrow
& $py "$a/scripts/check_qualified.py" stream
& $py "$a/scripts/narrow_checks.py"
& $py "$a/scripts/supplement.py" default
foreach ($kind in 'vd','base') {
    & $py "$a/scripts/phases.py" $kind
    & $py "$a/scripts/check_qualified.py" $kind
    & $py "$a/scripts/matched.py" $kind
    & $py "$a/scripts/supplement.py" $kind
}
& $py research/QTT-GRAPH-1.1/tests/test_select_gate.py
```

每个正式进程由 sequence.py 单独启动。baseline 先用 B2 生成工程参考，再测 Base。B3/B4 是强制单后端诊断，失败记录保留。profile 的真实 Trace 由 measure.py 同步生成 gzip 副本。verify 用独立输出位置运行 T1–T9。不要将 B3/B4 失败、固定上限、同进程消融或带探针请求计入正式矩阵。formal 为 F2，narrow 为限定分桶 F4。复验出现差异时停止对应资格推断，保留失败样本。生成新证据需在单独副本中运行 archive.py → rebuild.py → compare.py → charts.py → animation.py，核查新输出、隐私及报告后再封存。archive.py 会复制指定目录的日志与 JSON，仅对纯实验目录使用。

## 研究入口和溯源

从根目录把本研究 scripts 加入 sys.path，导入 qualified.research_model。使用 `with research_model("voice-design") as (model, runtime):` 或别名 base，作用域内调用官方单请求 API。runtime 为 None 表示走官方路径。完整示例与拒绝测试见 [check_qualified.py](scripts/check_qualified.py)。F4 仅在 [formal.py](scripts/formal.py) 通过 narrow_runtime 显式使用。

PR #6 封存 cf1dfb2f6d16b2d4ffeb875fe140bf9d532a9949，合入 main 后基线 a735a3b694c43640d3587aa1ac55ee4674da2cce，Git tree 同为 f94b68fc36b4a6f0657ec281f9042a307d58064c。合并前的诊断提交保存在原机 pre-main.bundle。正式 F2 使用 52e1793，修正 F4 使用 31618cf。每个进程 JSON 的 sources、weights、commit、status 和 utc 是运行时记录。最终整理脚本的提交不回填到原始实验。

[实验账本](EXPERIMENT_LEDGER.jsonl) 按 UTC 索引 Study 请求，source 指向含原始元数据的 JSON。独立的固定轨迹、宽度扫描、系统查询和加载器断言分别见 evidence/verify_sdpa_math.json、width.json、bands.json、environment.json 和 logs/。原机 C:\Users\rocm\QTT-data12 的原始数组、WAV、Trace、日志、源码快照和工程参考按 [清单](evidence/local_manifest.json) 核对。使用 `& $py "$a/scripts/seal.py" --raw "$HOME/QTT-data12"`。本地 manifest 仅记录文件名、长度与 SHA256。工程参考、完整 dxdiag、模型和大批音频留在本机。

## 早期诊断快照

最早的诊断在工作树存在未提交文件时执行，记录了当时源码 SHA256。归档时补回四个未自动留存的字节快照。select.py 对应 75fe19e 的 CRLF 版，run.py 与 verify.py 对应 5c66a9d 与 6a05965 的末行 CRLF 版，environment.py 对应 948edab 中 powercfg 解码仍使用 gbk 的版本。全部匹配原记录 SHA256。后续正式工作进程均在干净提交上自动保存源码字节。

补充无图对照和默认长文使用 6f32477，修正固定轨迹和锁定指纹的加载测试使用 523a34c。直接运行额外脚本时可使用 PowerShell 重定向保存 stdout 与 stderr。各阶段的附加探针和失败回放不影响正式样本。
