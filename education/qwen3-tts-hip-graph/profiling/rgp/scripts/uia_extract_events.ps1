# uia_extract_events.ps1 — extract the ordered Event-timing sequence + sampled timings
# from the open RGP trace. Paging works via ScrollItemPattern.ScrollIntoView on the last
# visible row (RGP's tree has no ScrollPattern). Requires the EVENTS > Event timing pane
# to be already selected (scripts/uia_tab.ps1 "EVENTS", then "Event timing").
# usage: powershell -File uia_extract_events.ps1 <outdir> [sample_every] [title-substring]
param(
  [Parameter(Mandatory=$true)][string]$OutDir,
  [int]$SampleEvery = 150,
  [string]$TitleSub = ".rgp"
)
$ErrorActionPreference = "Continue"
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$root = [System.Windows.Automation.AutomationElement]::RootElement
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
$target = $null
foreach ($w in $wins) { if ($w.Current.Name -like "*$TitleSub*") { $target = $w; break } }
if ($null -eq $target) { Write-Host "WINDOW_NOT_FOUND"; exit 2 }
Write-Host "WINDOW: $($target.Current.Name)"

$tiCond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TreeItem)
$items = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tiCond)
if ($items.Count -eq 0) { Write-Host "NO_TREEITEMS"; exit 3 }

$seen = @{}
$seq = New-Object System.Collections.Generic.List[string]
$detail = New-Object System.Collections.Generic.List[string]
$minIdxSeen = -1; $maxIdxSeen = -1; $stalls = 0; $pages = 0
$selPat = [System.Windows.Automation.SelectionItemPattern]::Pattern

function Scrape-Page([System.Windows.Automation.AutomationElement]$target, $tiCond, $seen, $seq, $detail, $selPat, [int]$sampleEvery, [ref]$rMax, [ref]$rMin) {
  $items = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tiCond)
  $first = $true
  foreach ($it in $items) {
    $n = $it.Current.Name
    if ($n -match '^(\d+) ') {
      $idx = [int]$Matches[1]
      if (-not $seen.ContainsKey($idx)) { $seen[$idx] = $n; $seq.Add(($idx.ToString("000000")) + " " + $n) }
      if ($idx -gt $rMax.Value) { $rMax.Value = $idx }
      if ($rMin.Value -lt 0 -or $idx -lt $rMin.Value) { $rMin.Value = $idx }
      if ($first -and ($idx % $sampleEvery) -eq 0 -and -not $seen.ContainsKey("t$idx")) {
        $seen["t$idx"] = 1
        try {
          ($it.GetCurrentPattern($selPat)).Select()
          Start-Sleep -Milliseconds 220
          $txts = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Text)))
          $vals = @(); $grab = $false
          foreach ($t in $txts) {
            $v = $t.Current.Name
            if ($v -match '^(Duration|Start time|End time)$') { $grab = $true }
            if ($grab -and $vals.Count -lt 24) { $vals += $v }
            if ($vals.Count -ge 24) { break }
          }
          $detail.Add("IDX $idx :: " + ($vals -join " | "))
        } catch { $detail.Add("IDX $idx :: SELECT_FAILED") }
      }
      $first = $false
    }
  }
  return $items
}

# initial page
$maxR = -1; $minR = -1
$items = Scrape-Page $target $tiCond $seen $seq $detail $selPat $SampleEvery ([ref]$maxR) ([ref]$minR)
Write-Host "page 0: rows=$($items.Count) maxIdx=$maxR"
# page forward: scroll last visible row into view
while ($stalls -lt 6 -and $pages -lt 200) {
  $items = $target.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tiCond)
  if ($items.Count -eq 0) { break }
  $last = $items[$items.Count - 1]
  try { ($last.GetCurrentPattern([System.Windows.Automation.ScrollItemPattern]::Pattern)).ScrollIntoView() } catch { Write-Host "scrollitem failed"; break }
  Start-Sleep -Milliseconds 320
  $prevMax = $maxR
  $null = Scrape-Page $target $tiCond $seen $seq $detail $selPat $SampleEvery ([ref]$maxR) ([ref]$minR)
  $pages++
  if ($maxR -le $prevMax) { $stalls++ } else { $stalls = 0 }
}
Write-Host "paging done: pages=$pages unique=$($seq.Count) idxRange=$minR..$maxR"
$seq | Set-Content -Encoding UTF8 (Join-Path $OutDir "event_sequence.txt")
$detail | Set-Content -Encoding UTF8 (Join-Path $OutDir "event_timing_samples.txt")
Write-Host "DONE"
