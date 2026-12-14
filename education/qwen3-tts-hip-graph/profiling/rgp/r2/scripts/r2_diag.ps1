# r2_diag.ps1 - R2-01 bounded diagnostics. ONE variable per fresh process.
$ErrorActionPreference='Continue'
$Repo='C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm'
$Py=Join-Path $Repo '.venv\Scripts\python.exe'
$R2='C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\research\QTT-GRAPH-1.1-RGP-R2'
$Log=Join-Path $R2 'logs'
$Db="$env:USERPROFILE\.cache\miopen"

Write-Output '=== DEVICE PROPERTIES ==='
& $Py -c "import torch;p=torch.cuda.get_device_properties(0);print('name',p.name);print('mp_count',p.multi_processor_count);print('total_mem_gb',round(p.total_memory/2**30,2));print('gcn',getattr(p,'gcnArchName','n/a'));print('warp',p.warp_size);print('max_threads_per_mp',p.max_threads_per_multi_processor)" 2>&1

function Run-One([string]$tag, [hashtable]$envs, [switch]$restoreDb) {
  Write-Output "=== DIAG $tag ==="
  if ($restoreDb) {
    New-Item -ItemType Directory -Force -Path $Db | Out-Null
    Copy-Item 'C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\research\QTT-GRAPH-1.1-RGP\miopen352_backup_125230\gfx1100_48.ukdb' (Join-Path $Db 'gfx1100_48.ukdb') -Force
    Write-Output "  restored ukdb -> $Db"
  }
  $saved=@{}
  foreach ($k in $envs.Keys) { $saved[$k]=[Environment]::GetEnvironmentVariable($k,'Process'); [Environment]::SetEnvironmentVariable($k,$envs[$k],'Process'); Write-Output "  env $k=$($envs[$k])" }
  $out=Join-Path $Log (("diag_" + $tag) + '.log')
  & $Py (Join-Path $R2 'scripts\r2_reference_check.py') --backend static_eager --tag $tag *> $out
  Get-Content $out -Tail 3 | ForEach-Object { "    $_" }
  foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k,$saved[$k],'Process') }
  if ($restoreDb) { Remove-Item -Recurse -Force $Db -ErrorAction SilentlyContinue; Write-Output '  removed restored ukdb (isolate next variable)' }
}

# D1: restore the pre-clearing MIOpen user DB only
Run-One 'D1_miopen_db_restored' @{} -restoreDb
# D2: remove the hipRTC include shim env var only
$e2=@{'HIPRTC_COMPILE_OPTIONS_APPEND'=''}; Run-One 'D2_no_hiprtc_shim' $e2
# D3: MIOpen immediate find (benchmarks solvers)
$e3=@{'MIOPEN_FIND_MODE'='IMMEDIATE'}; Run-One 'D3_find_immediate' $e3
# D4: MIOpen cache fully disabled
$e4=@{'MIOPEN_DISABLE_CACHE'='1'}; Run-One 'D4_cache_disabled' $e4
Write-Output '=== DIAG DONE ==='
