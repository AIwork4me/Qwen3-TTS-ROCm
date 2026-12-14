# r2_run_reference.ps1 - R2-01: every backend in >=2 independent fresh processes, sequential.
param([string[]]$Backends = @('official','static_eager','pred_graph','full_graph'),
      [string[]]$Tags = @('c01','c02'))
$ErrorActionPreference = 'Continue'
$Repo = 'C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm'
$Py   = Join-Path $Repo '.venv\Scripts\python.exe'
$R2   = 'C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\research\QTT-GRAPH-1.1-RGP-R2'
$Log  = Join-Path $R2 'logs'
New-Item -ItemType Directory -Force -Path $Log | Out-Null
foreach ($b in $Backends) {
  foreach ($t in $Tags) {
    $mark = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Write-Output "=== RUN $b/$t start=$mark ==="
    $out = Join-Path $Log (('ref_' + $b + '_' + $t) + '.log')
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $Py (Join-Path $R2 'scripts\r2_reference_check.py') --backend $b --tag $t *> $out
    $code = $LASTEXITCODE
    $sw.Stop()
    Write-Output "=== RUN $b/$t exit=$code elapsed=$([math]::Round($sw.Elapsed.TotalSeconds,1))s log=$out ==="
    Get-Content $out -Tail 5 | ForEach-Object { "    $_" }
  }
}
Write-Output "=== ALL DONE ==="
