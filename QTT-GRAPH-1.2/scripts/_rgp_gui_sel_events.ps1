param([string]$Out='C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\research\QTT-GRAPH-1.2\logs\rgp_gui_tree3.txt')
$ErrorActionPreference='Continue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$p = Get-Process RadeonGPUProfiler -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $p) { Write-Output 'no RGP running'; exit 1 }
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $p.Id)
$win = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $cond)
$all = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
foreach ($e in $all) {
  $n=''; try { $n = $e.Current.Name } catch {}
  if ($n -eq 'Event timing') {
    try { $e.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select(); Write-Output 'selected Event timing' } catch { Write-Output ('sel fail ' + $_.Exception.Message) }
  }
}
Start-Sleep -Seconds 5
$sb = New-Object System.Text.StringBuilder
$all2 = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
Write-Output ('descendants=' + $all2.Count)
foreach ($e in $all2) {
  $aid=''; $n=''; $ct=''; $cls=''; $en=''
  try { $aid = $e.Current.AutomationId } catch {}
  try { $n = $e.Current.Name } catch {}
  try { $ct = $e.Current.ControlType.ProgrammaticName } catch {}
  try { $cls = $e.Current.ClassName } catch {}
  try { $en = $e.Current.IsEnabled } catch {}
  $pats = ''
  try { $pats = ($e.GetSupportedPatterns() | ForEach-Object { $_.ProgrammaticName }) -join ',' } catch {}
  [void]$sb.AppendLine($ct + ' | name=' + $n + ' | aid=' + $aid + ' | cls=' + $cls + ' | enabled=' + $en + ' | pats=' + $pats)
}
$sb.ToString() | Out-File -Encoding utf8 $Out
Write-Output ('written ' + $Out)
Write-Output ('lines=' + $sb.ToString().Split([char]10).Count)
