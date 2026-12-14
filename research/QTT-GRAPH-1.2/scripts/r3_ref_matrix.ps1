# r3_ref_matrix.ps1 - R3-01: 4 backends x 3 independent cold processes, sequential.
param([int]$Reps=3, [string]$TagPrefix='r')
$ErrorActionPreference='Continue'
$Repo='C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm'
$Py=Join-Path $Repo '.venv\Scripts\python.exe'
$Script=Join-Path $Repo 'research\QTT-GRAPH-1.2\scripts\r3_ref_run.py'
$LogDir=Join-Path $Repo 'research\QTT-GRAPH-1.2\logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$backends=@('official','static_eager','pred_graph','full_graph')
foreach($rep in 1..$Reps){
  foreach($b in $backends){
    $tag = $TagPrefix + $rep
    $log = Join-Path $LogDir ('ref_' + $b + '_' + $tag + '.log')
    Write-Output ('=== RUN ' + $b + ' ' + $tag + ' ===')
    & $Py $Script --backend $b --tag $tag --dump *>&1 | Out-File -FilePath $log -Encoding utf8
    $line = (Select-String -Path $log -Pattern 'GEN_RESULT' | Select-Object -Last 1).Line
    Write-Output ($b + ' ' + $tag + ' -> ' + $line)
  }
}
Write-Output 'MATRIX DONE'
