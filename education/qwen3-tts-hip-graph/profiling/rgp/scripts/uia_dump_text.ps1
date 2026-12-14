# uia_dump_text.ps1 — dump all text-bearing UIA elements of the RGP window (name+value)
# usage: powershell -File uia_dump_text.ps1 [title-substring]
param([string]$Title = "Radeon GPU Profiler")
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::RootElement
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
$target = $null
foreach ($w in $wins) { if ($w.Current.Name -like "*$Title*") { $target = $w; break } }
if ($null -eq $target) { Write-Host "WINDOW_NOT_FOUND"; exit 2 }
Write-Host "WINDOW: $($target.Current.Name)"
$els = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
Write-Host "ELEMENTS: $($els.Count)"
foreach ($e in $els) {
  $c = $e.Current
  $txt = $c.Name
  if ($txt -and $txt.Trim().Length -gt 0) {
    $ct = $c.ControlType.ProgrammaticName -replace 'ControlType.',''
    Write-Host "$ct`t$txt"
  }
}
