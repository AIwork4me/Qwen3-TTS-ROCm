$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$p = Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Select-Object -First 1
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$win = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond)
Write-Output ('title=' + $win.Current.Name)
$all = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
foreach ($e in $all) {
  $n=''; try { $n = $e.Current.Name } catch {}
  if ($n -eq 'OVERVIEW') { try { $e.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select(); Write-Output 'selected OVERVIEW' } catch {} }
}
Start-Sleep -Seconds 6
$texts = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Text)))
foreach ($t in $texts) { if ($t.Current.Name) { Write-Output ('TEXT: ' + $t.Current.Name) } }
Write-Output '--- rgp logs ---'
Get-ChildItem "$env:APPDATA\AMD" -Recurse -Filter '*.log' -ErrorAction SilentlyContinue | Select-Object -First 10 FullName,Length
Get-ChildItem "$env:LOCALAPPDATA\AMD" -Recurse -Filter '*.log' -ErrorAction SilentlyContinue | Select-Object -First 10 FullName,Length
Get-ChildItem "$env:APPDATA\Radeon Developer Tool Suite" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 10 FullName
