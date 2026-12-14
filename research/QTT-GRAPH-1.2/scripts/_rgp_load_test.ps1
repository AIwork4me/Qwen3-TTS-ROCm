$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$exe='C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872/RadeonGPUProfiler.exe'
$cap='C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/capture/raw/b_mid_1.rgp'
Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
$t0=Get-Date
$p = Start-Process -FilePath $exe -ArgumentList @($cap) -PassThru
for ($i=0; $i -lt 9; $i++) {
  Start-Sleep -Seconds 10
  $p.Refresh()
  $root = [System.Windows.Automation.AutomationElement]::RootElement
  $cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
  $win = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond)
  $t = ''
  if ($win) { $t = $win.Current.Name }
  Write-Output (((Get-Date)-$t0).TotalSeconds.ToString('0') + 's cpu=' + $p.CPU + ' ws=' + [int]($p.WorkingSet64/1MB) + 'MB title=' + $t)
}
Write-Output '--- recently modified files under LOCALAPPDATA AMD ---'
Get-ChildItem "$env:LOCALAPPDATA\AMD" -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -gt $t0 } | Select-Object -First 15 FullName,Length,LastWriteTime
Write-Output '--- temp rgp files ---'
Get-ChildItem "$env:TEMP" -Filter '*rgp*' -ErrorAction SilentlyContinue | Select-Object -First 10 Name,Length,LastWriteTime
