param([string]$RgpFile='', [string]$Out, [string]$Shot='', [int]$WaitSec=45, [switch]$Reuse)
$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName System.Drawing
$exe='C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872/RadeonGPUProfiler.exe'
if (-not $Reuse) {
  Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 1
  if ($RgpFile) { $p = Start-Process -FilePath $exe -ArgumentList @($RgpFile) -PassThru } else { $p = Start-Process -FilePath $exe -PassThru }
  Write-Output ('started pid=' + $p.Id)
} else {
  $p = Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $p) { Write-Output 'no running RGP'; exit 1 }
  Write-Output ('reusing pid=' + $p.Id)
}
Start-Sleep -Seconds $WaitSec
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$win = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond)
if (-not $win) { Write-Output 'no window'; exit 1 }
Write-Output ('window name=' + $win.Current.Name)
$sb = New-Object System.Text.StringBuilder
function Dump($el, $depth, $maxdepth) {
  if ($depth -gt $maxdepth) { return }
  $name=''; $aid=''; $cls=''; $ct=''
  try { $name = $el.Current.Name } catch {}
  try { $aid = $el.Current.AutomationId } catch {}
  try { $cls = $el.Current.ClassName } catch {}
  try { $ct = $el.Current.ControlType.ProgrammaticName } catch {}
  [void]$sb.AppendLine(('  ' * $depth) + $ct + ' | name=' + $name + ' | aid=' + $aid + ' | cls=' + $cls)
  $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
  $c = $walker.GetFirstChild($el); $n = 0
  while ($c -ne $null -and $n -lt 120) { Dump $c ($depth+1) $maxdepth; $c = $walker.GetNextSibling($c); $n++ }
}
$all = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
Write-Output ('descendants=' + $all.Count)
foreach ($e in $all) {
  $n=''; try { $n = $e.Current.Name } catch {}
  if ($n -eq 'EVENTS' -or $n -eq 'OVERVIEW') {
    try {
      $sp = $e.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern)
      $sp.Select()
      Write-Output ('selected tab ' + $n)
      Start-Sleep -Seconds 4
    } catch { Write-Output ('tab select failed ' + $n + ': ' + $_.Exception.Message) }
  }
}
Dump $win 0 9
$sb.ToString() | Out-File -Encoding utf8 $Out
Write-Output ('tree lines=' + $sb.ToString().Split([char]10).Count)
if ($Shot) {
  try {
    $r = $win.Current.BoundingRectangle
    $bmp = New-Object System.Drawing.Bitmap([int]$r.Width, [int]$r.Height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen([int]$r.X, [int]$r.Y, 0, 0, $bmp.Size)
    $bmp.Save($Shot, [System.Drawing.Imaging.ImageFormat]::Png)
    Write-Output ('screenshot ' + $Shot)
  } catch { Write-Output ('shot failed: ' + $_.Exception.Message) }
}
