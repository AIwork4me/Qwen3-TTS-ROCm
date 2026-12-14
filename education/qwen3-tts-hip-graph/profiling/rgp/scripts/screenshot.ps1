# screenshot.ps1 — capture a window (by title substring) or full virtual screen to PNG
# usage: powershell -File screenshot.ps1 <out.png> [title-substring]
param(
  [Parameter(Mandatory=$true)][string]$Out,
  [string]$Title = ""
)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Win32Shot {
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
  public struct RECT { public int Left, Top, Right, Bottom; }
}
"@
$bmp = $null
$all = [System.Windows.Forms.SystemInformation]::VirtualScreen
if ($Title -ne "") {
  $p = Get-Process | Where-Object { $_.MainWindowTitle -like "*$Title*" } | Select-Object -First 1
  if ($null -eq $p) { Write-Error "window not found: $Title"; exit 2 }
  [Win32Shot]::ShowWindow($p.MainWindowHandle, 3) | Out-Null  # maximize
  [Win32Shot]::SetForegroundWindow($p.MainWindowHandle) | Out-Null
  Start-Sleep -Milliseconds 1200
  $r = New-Object Win32Shot+RECT
  [Win32Shot]::GetWindowRect($p.MainWindowHandle, [ref]$r) | Out-Null
  $w = $r.Right - $r.Left; $h = $r.Bottom - $r.Top
  $bmp = New-Object System.Drawing.Bitmap($w, $h)
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.CopyFromScreen($r.Left, $r.Top, 0, 0, (New-Object System.Drawing.Size($w, $h)))
} else {
  $bmp = New-Object System.Drawing.Bitmap($all.Width, $all.Height)
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.CopyFromScreen($all.X, $all.Y, 0, 0, (New-Object System.Drawing.Size($all.Width, $all.Height)))
}
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
Write-Output "saved $Out"
