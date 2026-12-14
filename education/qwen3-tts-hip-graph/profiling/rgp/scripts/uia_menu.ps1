# uia_menu.ps1 — enumerate RGP menu bar items via UIAutomation
param([string]$Title = "Radeon GPU Profiler", [string]$MenuName = "File", [switch]$Expand)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::NameProperty, $null)
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
$target = $null
foreach ($w in $wins) {
  if ($w.Current.Name -like "*$Title*") { $target = $w; break }
}
if ($null -eq $target) { Write-Host "WINDOW_NOT_FOUND"; exit 2 }
Write-Host "WINDOW: $($target.Current.Name)"

$menus = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::MenuItem)))
foreach ($m in $menus) {
  Write-Host "MENUITEM: $($m.Current.Name)  [id=$($m.Current.AutomationId)]"
}
if ($Expand) {
  $file = $menus | Where-Object { $_.Current.Name -eq $MenuName } | Select-Object -First 1
  if ($null -ne $file) {
    $ec = $file.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern)
    $ec.Expand()
    Start-Sleep -Milliseconds 1500
    Write-Host "--- children of $MenuName ---"
    $kids = $file.FindAll([System.Windows.Automation.TreeScope]::Descendants, (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::MenuItem)))
    foreach ($k in $kids) { Write-Host "ITEM: $($k.Current.Name) [id=$($k.Current.AutomationId)]" }
  }
}
