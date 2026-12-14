# r2_sweep.ps1 - R2-03 experiment phases (one variable per session).
param([Parameter(Mandatory=$true)][string]$Phase)
$ErrorActionPreference='Continue'
$R2='C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\research\QTT-GRAPH-1.1-RGP-R2'
$Cap=Join-Path $R2 'scripts\r2_capture.ps1'
switch ($Phase) {
  'E1' { $cfgs=@(
      @{Tag='e1_00512_w3000';Nodes=512;Window=3000;Sqtt='high'},
      @{Tag='e1_01024_w3000';Nodes=1024;Window=3000;Sqtt='high'},
      @{Tag='e1_02048_w3000';Nodes=2048;Window=3000;Sqtt='high'},
      @{Tag='e1_04096_w3000';Nodes=4096;Window=3000;Sqtt='high'},
      @{Tag='e1_08192_w3000';Nodes=8192;Window=3000;Sqtt='high'},
      @{Tag='e1_00128_w3000';Nodes=128;Window=3000;Sqtt='high'} ) }
  'E2' { $cfgs=@(
      @{Tag='e2_08192_w08192';Nodes=8192;Window=8192;Sqtt='high'},
      @{Tag='e2_08192_w16384';Nodes=8192;Window=16384;Sqtt='high'},
      @{Tag='e2_08192_w1024';Nodes=8192;Window=1024;Sqtt='high'} ) }
  'E3' { $cfgs=@(
      @{Tag='e3_08192_w3000_sqttdef';Nodes=8192;Window=3000;Sqtt='default'},
      @{Tag='e3_08192_w3000_sqttmax';Nodes=8192;Window=3000;Sqtt='maximum'},
      @{Tag='e3_02048_w3000_sqttdef';Nodes=2048;Window=3000;Sqtt='default'} ) }
  'E4' { $cfgs=@(
      @{Tag='e4_08192_w3000_sync1';Nodes=8192;Window=3000;Sqtt='high';SyncEvery=1},
      @{Tag='e4_02048_w3000_sync1';Nodes=2048;Window=3000;Sqtt='high';SyncEvery=1} ) }
  'E5' { $cfgs=@(
      @{Tag='e5_16384_w3000';Nodes=16384;Window=3000;Sqtt='high'},
      @{Tag='e5_32768_w3000';Nodes=32768;Window=3000;Sqtt='high'} ) }
  'E6' { $cfgs=@(
      @{Tag='e6_08192_w3000_memcpy8';Nodes=8192;Window=3000;Sqtt='high';MemcpyEvery=8},
      @{Tag='e6_32768_w3000_memcpy8';Nodes=32768;Window=3000;Sqtt='high';MemcpyEvery=8} ) }
  'E7' { $cfgs=@(
      @{Tag='e7_unsat_w10000000';Nodes=128;Window=10000000;Sqtt='high';Steady=8},
      @{Tag='e7_control_w100000';Nodes=128;Window=100000;Sqtt='high';Steady=8} ) }
  default { Write-Output ('unknown phase ' + $Phase); exit 2 }
}
foreach ($c in $cfgs) {
  $a=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$Cap,'-Tag',$c.Tag,'-Nodes',$c.Nodes,'-Window',$c.Window,'-Sqtt',$c.Sqtt)
  if ($c.ContainsKey('SyncEvery')) { $a += @('-SyncEvery',"$($c.SyncEvery)") }
  if ($c.ContainsKey('MemcpyEvery')) { $a += @('-MemcpyEvery',"$($c.MemcpyEvery)") }
  if ($c.ContainsKey('Steady')) { $a += @('-Steady',"$($c.Steady)") }
  & powershell.exe @a
  Start-Sleep -Seconds 3
}
Write-Output ('=== PHASE ' + $Phase + ' DONE ===')