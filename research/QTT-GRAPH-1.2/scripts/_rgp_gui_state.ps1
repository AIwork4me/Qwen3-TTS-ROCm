$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName System.Windows.Forms
Write-Output ('UserInteractive=' + [System.Windows.Forms.SystemInformation]::UserInteractive)
Write-Output ('SessionId=' + (Get-Process -Id $PID).SessionId)
$p = Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Select-Object -First 1
Write-Output ('rgp pid=' + $p.Id + ' session=' + $p.SessionId + ' mainwin=' + $p.MainWindowHandle)
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, $cond)
Write-Output ('top windows=' + $wins.Count)
foreach ($w in $wins) {
  Write-Output ('  name=' + $w.Current.Name + ' cls=' + $w.Current.ClassName + ' offscreen=' + $w.Current.IsOffscreen + ' rect=' + $w.Current.BoundingRectangle)
}
$win = $wins[0]
$texts = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Text)))
Write-Output ('text elements=' + $texts.Count)
foreach ($t in $texts) { Write-Output ('  TEXT: ' + $t.Current.Name) }
$all = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
$named = @()
foreach ($e in $all) { if ($e.Current.Name) { $named += ($e.Current.ControlType.ProgrammaticName + ' :: ' + $e.Current.Name) } }
Write-Output ('named elements=' + $named.Count)
$named | Select-Object -Unique | Select-Object -First 40
Write-Output '--- top-level desktops ---'
Write-Output ([System.Windows.Automation.AutomationElement]::RootElement.Current.Name)
