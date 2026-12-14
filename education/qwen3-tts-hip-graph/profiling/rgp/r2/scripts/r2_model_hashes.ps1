# r2_model_hashes.ps1 - SHA256 of the model snapshot (R2-00 evidence).
$ErrorActionPreference='Stop'
$Repo = 'C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm'
$Out  = 'C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\research\QTT-GRAPH-1.1-RGP-R2\logs\model_hashes.txt'
$lines = @()
Get-ChildItem -Recurse -File (Join-Path $Repo 'models') | Where-Object { $_.Length -gt 0 } | Sort-Object FullName | ForEach-Object {
  $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower()
  $rel = $_.FullName.Substring($Repo.Length + 1)
  $lines += ($h + '  ' + $rel + '  ' + $_.Length)
}
$lines | Out-File -Encoding ascii $Out
Write-Output ('hashed ' + $lines.Count + ' files -> ' + $Out)
