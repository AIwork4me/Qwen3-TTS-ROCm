param([string]$RgpFile, [string]$Out, [int]$WaitSec=25)
$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$exe='C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872/RadeonGPUProfiler.exe'
Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1
$p = Start-Process -FilePath $exe -ArgumentList @($RgpFile) -PassThru
Write-Output ('started pid=' + $p.Id)
Start-Sleep -Seconds $WaitSec
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, $cond)
Write-Output ('top windows=' + $wins.Count)
$sb = New-Object System.Text.StringBuilder
function Dump($el, $depth, $maxdepth) {
  if ($depth -gt $maxdepth) { return }
  $name = ''
  $aid = ''
  $cls = ''
  $ct = ''
  try { $name = $el.Current.Name } catch {}
  try { $aid = $el.Current.AutomationId } catch {}
  try { $cls = $el.Current.ClassName } catch {}
  try { $ct = $el.Current.ControlType.ProgrammaticName } catch {}
  [void]$sb.AppendLine(('  ' * $depth) + $ct + ' | name=' + $name + ' | aid=' + $aid + ' | cls=' + $cls)
  $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
  $c = $walker.GetFirstChild($el)
  $n = 0
  while ($c -ne $null -and $n -lt 80) {
    Dump $c ($depth+1) $maxdepth
    $c = $walker.GetNextSibling($c)
    $n++
  }
}
foreach ($w in $wins) { Dump $w 0 4 }
$sb.ToString() | Out-File -Encoding utf8 $Out
Write-Output ('written ' + $Out)
Write-Output ('proc alive=' + (-not $p.HasExited))
