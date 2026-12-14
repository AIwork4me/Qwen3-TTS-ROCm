# r2_capture.ps1 - one RGP dispatch-window capture of the large-graph probe.
# Watchdog: hard timeout, max trace size, CLI survivor cleanup. Also measures the
# EFFECTIVE arm time (when the CLI actually requests the trace) vs the requested
# --rgp-auto-capture-delay, which is what the original F4 harness assumed.
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [Parameter(Mandatory=$true)][int]$Nodes,
  [string]$Pattern='chain',
  [int]$Window=3000,
  [string]$Sqtt='high',
  [int]$SyncEvery=0,
  [int]$MemcpyEvery=0,
  [int]$DelayMs=60000,
  [int]$Silent=45,
  [int]$Steady=25,
  [int]$Settle=15,
  [int]$CloseTimeoutSec=90,
  [int]$MaxTraceMb=2048
)
$ErrorActionPreference='Continue'
$Repo='C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm'
$Py=Join-Path $Repo '.venv\Scripts\python.exe'
$R2='C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\research\QTT-GRAPH-1.1-RGP-R2'
$Suite='C:\Users\Rocm\Desktop\Qwen-TTS\rgp-suite-dl\extracted\RadeonDeveloperToolSuite-2026-10-02-1872'
$Caps=Join-Path $R2 'captures'; $Logs=Join-Path $R2 'logs'
New-Item -ItemType Directory -Force -Path $Caps,$Logs | Out-Null
$rgp=Join-Path $Caps ($Tag + '.rgp')
$cliLog=Join-Path $Logs ($Tag + '_cli.log')
$pyLog=Join-Path $Logs ($Tag + '_target.log')
$pyJson=Join-Path $Logs ($Tag + '_probe.json')
function Kill-Survivors {
  foreach ($n in @('RadeonDeveloperService','RadeonGPUProfiler','RadeonDeveloperPanelCLI','RadeonDeveloperPanel')) {
    Get-Process -Name $n -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
  }
  Start-Sleep -Milliseconds 500
  return (Get-Process -Name 'RadeonDeveloperPanelCLI','RadeonDeveloperService','RadeonGPUProfiler' -ErrorAction SilentlyContinue | Measure-Object).Count
}
$rec=[ordered]@{ tag=$Tag; nodes=$Nodes; pattern=$Pattern; window=$Window; sqtt=$Sqtt;
  sync_every=$SyncEvery; memcpy_every=$MemcpyEvery; delay_ms=$DelayMs; silent_s=$Silent; steady_s=$Steady; settle_s=$Settle;
  arm_offset_ms=$null; steady_begin_offset_ms=$null;
  started_at=(Get-Date).ToString('yyyy-MM-dd HH:mm:ss'); cli_args=''; cli_exit=$null;
  capture_file=''; capture_bytes=0; capture_sha256=''; capture_closed=$false;
  trace_over_cap=$false; cli_killed=$false; probe_json=''; probe_replays=$null;
  probe_ok=$false; survivors_after=0; verdict=''; cli_log_tail='' }
$surv=Kill-Survivors
if ($surv -ne 0) { Write-Output ('WARN survivors before start: ' + $surv) }
if (Test-Path $rgp) { Remove-Item $rgp -Force }
if (Test-Path $pyJson) { Remove-Item $pyJson -Force }
$cliArgs=@('--mode','profiling','--process','python','--rgp-capture-mode','dispatch',
  '--rgp-auto-capture',('dispatch:1:' + $Window),'--rgp-render-op-count',"$Window",
  '--rgp-auto-capture-delay',"$DelayMs",'--rgp-sqtt-buffer-size',$Sqtt,'--verbose','-o',$rgp)
$rec.cli_args=($cliArgs -join ' ')
Write-Output ('=== CAPTURE ' + $Tag + ' nodes=' + $Nodes + ' window=' + $Window + ' sqtt=' + $Sqtt + ' sync=' + $SyncEvery + ' steady=' + $Steady + ' delay=' + $DelayMs + ' ===')
$cli = Start-Process -FilePath (Join-Path $Suite 'RadeonDeveloperPanelCLI.exe') -ArgumentList $cliArgs -RedirectStandardOutput $cliLog -RedirectStandardError ($cliLog + '.err') -PassThru -WindowStyle Hidden
$t0=Get-Date
Start-Sleep -Seconds 3
$env:QWEN3_TTS_ROCM_MODELS_DIR = Join-Path $Repo 'models'
$pyArgs=@((Join-Path $R2 'scripts\large_graph_capture_probe.py'),'--nodes',"$Nodes",'--pattern',$Pattern,'--sync-every',"$SyncEvery",'--memcpy-every',"$MemcpyEvery",'--silent',"$Silent",'--settle',"$Settle",'--duration',"$Steady",'--out',$pyJson)
if ($Steady -le 0) { $pyArgs += @('--iters', '5') }
$p = Start-Process -FilePath $Py -ArgumentList $pyArgs -RedirectStandardOutput $pyLog -RedirectStandardError ($pyLog + '.err') -PassThru -WindowStyle Hidden
$deadline=(Get-Date).AddSeconds(10 + $Silent + $Steady + $Settle + $CloseTimeoutSec + 30)
$armed=$false
while (-not $p.HasExited) {
  Start-Sleep -Milliseconds 200
  if (-not $armed) {
    $txt=''
    try { $txt=[System.IO.File]::ReadAllText($cliLog) } catch {}
    if ($txt -match 'Successfully requested trace') { $armed=$true; $rec.arm_offset_ms=[int]((Get-Date)-$t0).TotalMilliseconds }
  }
  if ((Get-Date) -gt $deadline) { $rec.cli_killed=$true; break }
  if (Test-Path $rgp) { if ((Get-Item $rgp).Length -gt ($MaxTraceMb*1MB)) { $rec.trace_over_cap=$true; break } }
}
Write-Output ('  target exited=' + $p.HasExited + ' armed=' + $armed + ' arm_offset_ms=' + $rec.arm_offset_ms)
$waitUntil=(Get-Date).AddSeconds($CloseTimeoutSec)
while ((Get-Date) -lt $waitUntil) {
  if (Test-Path $rgp) { Start-Sleep -Seconds 2; break }
  if ($cli.HasExited) { break }
  Start-Sleep -Seconds 1
}
if (Test-Path $rgp) {
  Start-Sleep -Seconds 2
  $fi=Get-Item $rgp
  $rec.capture_file=$rgp; $rec.capture_bytes=$fi.Length
  $rec.capture_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $rgp).Hash.ToLower()
  $rec.capture_closed=$true
}
if (-not $cli.HasExited) { Stop-Process -Id $cli.Id -Force -ErrorAction SilentlyContinue; $rec.cli_killed=$true; Start-Sleep -Seconds 1 }
else { $rec.cli_exit=$cli.ExitCode }
$rec.survivors_after=Kill-Survivors
if (Test-Path $pyJson) {
  $rec.probe_json=$pyJson
  try { $j=Get-Content $pyJson -Raw | ConvertFrom-Json; $rec.probe_replays=$j.replays; $rec.probe_ok=$true } catch { $rec.probe_ok=$false }
}
if (Test-Path $cliLog) { $rec.cli_log_tail=((Get-Content $cliLog -Tail 6) -join ' | ') }
if ($rec.capture_closed) { $rec.verdict='CAPTURED' }
elseif ($rec.trace_over_cap) { $rec.verdict='OVER_CAP' }
elseif ($rec.probe_ok) { $rec.verdict='WINDOW_NOT_CLOSED' }
else { $rec.verdict='TARGET_FAILED' }
($rec | ConvertTo-Json -Compress -Depth 6) | Add-Content -Path (Join-Path $R2 'logs\capture_matrix.jsonl') -Encoding utf8
Write-Output ('  VERDICT=' + $rec.verdict + ' bytes=' + $rec.capture_bytes + ' probe_replays=' + $rec.probe_replays)
