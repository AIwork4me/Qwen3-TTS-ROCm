param([string]$Name, [string]$Shot = "", [string]$Title = "Radeon GPU Profiler")
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::RootElement
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
$target = $null
foreach ($w in $wins) { if ($w.Current.Name -like "*$Title*") { $target = $w; break } }
if ($null -eq $target) { Write-Host "WINDOW_NOT_FOUND"; exit 2 }
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TabItem)
$tabs = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
foreach ($t in $tabs) { Write-Host "TAB: $($t.Current.Name)" }
$el = $null
foreach ($t in $tabs) { if ($t.Current.Name -eq $Name) { $el = $t; break } }
if ($null -eq $el) { Write-Host "TAB_NOT_FOUND"; exit 3 }
($el.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern)).Select()
Write-Host "SELECTED $($el.Current.Name)"
Start-Sleep -Seconds 5
