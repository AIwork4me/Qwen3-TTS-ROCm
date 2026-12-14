# r2_backup.ps1 — R2-00 preservation: backups, git bundle, SHA256 inventory, env baseline.
$ErrorActionPreference = 'Stop'
$Repo    = 'C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm'
$WorkPub = 'C:\Users\Rocm\Desktop\Qwen-TTS\QTT-PUB'
$Stamp   = Get-Date -Format 'yyyyMMdd_HHmmss'
$Root    = "C:\Users\Rocm\Desktop\Qwen-TTS\_R2_BACKUP\$Stamp"
New-Item -ItemType Directory -Force -Path $Root | Out-Null
Write-Output "BACKUP_ROOT=$Root"

# 1) RGP research assets (captures, logs, pack, extracted, scripts, screenshots)
$src = Join-Path $Repo 'research\QTT-GRAPH-1.1-RGP'
$dst = Join-Path $Root 'QTT-GRAPH-1.1-RGP'
robocopy $src $dst /E /R:1 /W:1 /NFL /NDL /NJH /NP | Out-Null
Write-Output "ROBOCOPY_RGP_EXIT=$LASTEXITCODE"

# 2) committed RGP pack from the publication worktree
$src2 = Join-Path $WorkPub 'research\QTT-GRAPH-1.1\profiling\rgp'
if (Test-Path $src2) {
  robocopy $src2 (Join-Path $Root 'profiling_rgp_committed') /E /R:1 /W:1 /NFL /NDL /NJH /NP | Out-Null
  Write-Output "ROBOCOPY_PACK_EXIT=$LASTEXITCODE"
}

# 3) full git history of every branch/ref as a portable bundle
$bundle = Join-Path $Root 'Qwen3-TTS-ROCm_allrefs.bundle'
git -C $Repo bundle create $bundle --all 2>&1 | Out-String | Write-Output
Write-Output "BUNDLE_EXISTS=$(Test-Path $bundle)"
if (Test-Path $bundle) { Write-Output ("BUNDLE_BYTES=" + (Get-Item $bundle).Length) }

# 4) git workspace state
$state = Join-Path $Root 'git_state.txt'
& {
  "=== worktree list ==="; git -C $Repo worktree list
  "=== branches -vv ==="; git -C $Repo branch -vv
  "=== HEAD (main worktree) ==="; git -C $Repo rev-parse HEAD
  "=== HEAD (QTT-PUB) ==="; git -C $WorkPub rev-parse HEAD
  "=== status main ==="; git -C $Repo status --porcelain
  "=== status QTT-PUB ==="; git -C $WorkPub status --porcelain
  "=== stash ==="; git -C $Repo stash list
  "=== remotes ==="; git -C $Repo remote -v
} 2>&1 | Out-File -Encoding utf8 $state
Write-Output "GIT_STATE=$state"

# 5) SHA256 inventory of every preserved file (backup copy + live originals)
$inv = Join-Path $Root 'SHA256SUMS_backup.txt'
Get-ChildItem -Recurse -File $Root | Where-Object { $_.Name -notlike 'SHA256SUMS_backup.txt' } |
  ForEach-Object {
    $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower()
    $rel = $_.FullName.Substring($Root.Length + 1)
    "$h  $rel"
  } | Out-File -Encoding ascii $inv
Write-Output "INVENTORY=$inv LINES=$((Get-Content $inv).Count)"

# 6) environment baseline after reboot
$envf = Join-Path $Root 'ENV_BASELINE.txt'
& {
  "=== captured ==="; Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff K'
  "=== boot ==="; (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss')
  "=== uptime ==="; ((Get-Date) - (Get-CimInstance Win32_OperatingSystem).LastBootUpTime).ToString()
  "=== video controllers ==="; Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) | $($_.DriverVersion) | $($_.DriverDate) | $($_.PNPDeviceID)" }
  "=== tdr registry ==="; Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' | Select-Object * | Out-String
  "=== env (filtered) ==="; Get-ChildItem Env: | Where-Object { $_.Name -match 'HIP|ROCM|MIOPEN|HSA|AMD|TORCH|RGP|RDP|PYTORCH|PATH' } | ForEach-Object { "$($_.Name)=$($_.Value)" }
} 2>&1 | Out-File -Encoding utf8 $envf
Write-Output "ENV_FILE=$envf"
Write-Output "DONE"
