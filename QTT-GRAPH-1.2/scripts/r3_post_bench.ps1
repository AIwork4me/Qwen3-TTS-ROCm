# r3_post_bench.ps1 - QTT-GRAPH-1.2: structural + timeline + capture-retry sequence.
# Run with:  powershell -NoProfile -ExecutionPolicy Bypass -File r3_post_bench.ps1
$ErrorActionPreference = 'Continue'
$Repo = 'C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm'
$Py = Join-Path $Repo '.venv\Scripts\python.exe'
$S = Join-Path $Repo 'research\QTT-GRAPH-1.2\scripts'
function Step($name) { Write-Output ('=== ' + $name + ' ===') }

Step 'graph nodes (F4 replay structure)'
& $Py (Join-Path $S 'r3_structure.py') graphnodes --bucket 256

foreach ($b in @('official','static_eager','pred_graph','full_graph')) {
  Step ('cpu ops ' + $b)
  & $Py (Join-Path $S 'r3_structure.py') cpuops --backend $b --max-new-tokens 12
}

foreach ($b in @('official','static_eager','pred_graph','full_graph')) {
  Step ('frame timeline ' + $b)
  & $Py (Join-Path $S 'r3_frame_timeline.py') --backend $b --tag t1 --reps 1
}

Step 'RGP capture retries'
Get-Process RadeonGPUProfiler,RadeonDeveloperPanel,RadeonDeveloperService -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 5
foreach ($spec in @(
    @('b_early_1', '0.5'),
    @('b_late_1', '13.0'),
    @('b_init_1', '0'))) {
  $tag = $spec[0]; $armat = $spec[1]
  for ($try = 1; $try -le 2; $try++) {
    Step ('capture ' + $tag + ' try ' + $try)
    & $Py (Join-Path $S 'r3_capture_driver.py') --tag $tag --variant B --mode barrier --arm-at-s $armat --window 2000 --sqtt high
    if ($LASTEXITCODE -ne 2) { break }
    Start-Sleep -Seconds 5
  }
}

Step 'capture index'
& $Py (Join-Path $S 'r3_capture_index.py')
Step 'F4 timeline artefacts'
& $Py (Join-Path $S 'r3_f4_timeline.py')
Step 'benchmark statistics'
& $Py (Join-Path $S 'r3_stats.py')
Step 'figures'
& $Py (Join-Path $S 'r3_figures.py')
Write-Output 'POST_BENCH DONE'
