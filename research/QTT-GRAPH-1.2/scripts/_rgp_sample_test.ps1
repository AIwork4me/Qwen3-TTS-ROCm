$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$exe='C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872/RadeonGPUProfiler.exe'
$sample='C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872/samples/sample_profile.rgp'
Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
$p = Start-Process -FilePath $exe -ArgumentList @($sample) -PassThru
Write-Output ('pid=' + $p.Id)
Start-Sleep -Seconds 30
Write-Output ('cpu=' + $p.CPU + ' ws=' + [int]($p.WorkingSet64/1MB) + 'MB')
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$win = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond)
Write-Output ('title=' + $win.Current.Name)
$texts = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Text)))
$vals = @(); foreach ($t in $texts) { if ($t.Current.Name) { $vals += $t.Current.Name } }
Write-Output ('text count=' + $vals.Count)
Write-Output (($vals | Select-Object -First 25) -join ' | ')
