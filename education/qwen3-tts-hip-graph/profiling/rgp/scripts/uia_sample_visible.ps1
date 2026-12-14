# uia_sample_visible.ps1 — select each visible TreeItem row and read its detail-pane
# Duration/Start/End texts. Requires EVENTS > Event timing pane open.
# usage: powershell -File uia_sample_visible.ps1 <outtxt> [title-substring]
param(
  [Parameter(Mandatory=$true)][string]$Out,
  [string]$TitleSub = ".rgp"
)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::RootElement
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
$target = $null
foreach ($w in $wins) { if ($w.Current.Name -like "*$TitleSub*") { $target = $w; break } }
if ($null -eq $target) { Write-Host "WINDOW_NOT_FOUND"; exit 2 }
$tiCond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TreeItem)
$items = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tiCond)
$txtCond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Text)
$lines = New-Object System.Collections.Generic.List[string]
$selPat = [System.Windows.Automation.SelectionItemPattern]::Pattern
$i = 0
foreach ($it in $items) {
  $n = $it.Current.Name
  if (-not $n -or $n -notmatch '^(\d+) ') { continue }
  try {
    ($it.GetCurrentPattern($selPat)).Select()
    Start-Sleep -Milliseconds 260
    $txts = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, $txtCond)
    $vals = @()
    foreach ($t in $txts) {
      $v = $t.Current.Name
      if ($v) { $vals += $v }
      if ($vals.Count -ge 40) { break }
    }
    # detail pane order: selection header, Launched from..., Duration, duration, GPUTime?, Start time, start, End time, end ...
    $lines.Add(($n -replace "`t", " ") + " ||DETAIL|| " + ($vals -join " | "))
  } catch { $lines.Add(($n -replace "`t"," ") + " ||SELECT_FAILED||") }
  $i++
}
$lines | Set-Content -Encoding UTF8 $Out
Write-Host "sampled $($i) rows -> $Out"
