$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$p = Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Select-Object -First 1
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$win = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond)
$all = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
foreach ($e in $all) {
  $aid=''; try { $aid = $e.Current.AutomationId } catch {}
  if ($aid -match 'export') {
    $pats=''; try { $pats = ($e.GetSupportedPatterns() | ForEach-Object { $_.ProgrammaticName }) -join ',' } catch {}
    Write-Output ('aid=' + $aid)
    Write-Output ('   cls=' + $e.Current.ClassName + ' name=' + $e.Current.Name + ' enabled=' + $e.Current.IsEnabled + ' offscreen=' + $e.Current.IsOffscreen + ' rect=' + $e.Current.BoundingRectangle)
    Write-Output ('   pats=' + $pats)
  }
}
Write-Output ('total descendants=' + $all.Count)
