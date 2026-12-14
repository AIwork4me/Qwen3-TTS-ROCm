# shot_printwindow.ps1 — capture a window's contents via PrintWindow (PW_RENDERFULLCONTENT)
# usage: powershell -File shot_printwindow.ps1 <out.png> <title-substring>
param(
  [Parameter(Mandatory=$true)][string]$Out,
  [Parameter(Mandatory=$true)][string]$Title
)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public struct PRECT { public int Left, Top, Right, Bottom; }
public class PWin {
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out PRECT rect);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hWnd, IntPtr hdcBlt, uint nFlags);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
}
"@
$p = Get-Process | Where-Object { $_.MainWindowTitle -like "*$Title*" } | Select-Object -First 1
if ($null -eq $p) { Write-Error "window not found: $Title"; exit 2 }
[PWin]::SetForegroundWindow($p.MainWindowHandle) | Out-Null
Start-Sleep -Milliseconds 800
$r = New-Object PRECT
[PWin]::GetWindowRect($p.MainWindowHandle, [ref]$r) | Out-Null
$w = $r.Right - $r.Left; $h = $r.Bottom - $r.Top
Write-Host "rect=$($r.Left),$($r.Top) ${w}x${h}"
if ($w -le 0 -or $h -le 0) { Write-Error "bad rect"; exit 3 }
$bmp = New-Object System.Drawing.Bitmap($w, $h)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$hdc = $g.GetHdc()
$ok = [PWin]::PrintWindow($p.MainWindowHandle, $hdc, 2)  # 2 = PW_RENDERFULLCONTENT
$g.ReleaseHdc($hdc)
$g.Dispose()
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
Write-Host "printwindow=$ok saved $Out"
