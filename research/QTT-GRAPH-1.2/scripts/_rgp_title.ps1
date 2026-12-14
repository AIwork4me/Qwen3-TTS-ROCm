Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$p = Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $p) { Write-Output 'gone'; exit }
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$win = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond)
Write-Output ('title=' + $win.Current.Name + ' cpu=' + $p.CPU + ' wsGB=' + [math]::Round($p.WorkingSet64/1GB,2))
$loading = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::AutomationIdProperty,'MainWindow.file_loading_widget_')))
Write-Output ('loading widgets=' + $loading.Count)
foreach ($l in $loading) { Write-Output ('  offscreen=' + $l.Current.IsOffscreen + ' rect=' + $l.Current.BoundingRectangle) }
