# Watchdog for run_maple_random.mpl (symbolic Spline on the random set) (PowerShell).  Starts command-line Maple, watches the output file, and when
# it has not grown for $timeout seconds kills Maple and restarts it after the last problem in the file.
# Usage: right-click > "Run with PowerShell", or in PowerShell:  powershell -ExecutionPolicy Bypass -File run_random_symbolic.ps1
$maple   = "C:\Program Files\Maple 2025\bin.X86_64_WINDOWS\cmaple.exe"   # adjust to the Maple installation
$dir     = $PSScriptRoot
$timeout = 15                                                           # = the 10 s budget per spline + startup; longer counts as failed
$out     = Join-Path $dir "maple_random_01.txt"
$done    = Join-Path $dir "maple_random_done.txt"
$script  = (Join-Path $dir "run_maple_random.mpl") -replace '\\', '/'
$hangs   = 0
if (-not (Test-Path $maple)) { Write-Host "cmaple.exe not found at $maple - edit the first line"; exit 1 }
while (-not (Test-Path $done)) {
    $start = 0
    if (Test-Path $out) {
        $last = Get-Content $out | Where-Object { $_.Trim() -ne "" } | Select-Object -Last 1
        if ($last) { $start = [int]($last.Trim().Split(" ")[0]) + 1 }
    }
    Set-Content -Path (Join-Path $dir "start_sym.mpl") -Value "start := $($start):" -Encoding ascii
    Write-Host "$(Get-Date -Format T)  starting Maple at problem $start  (hangs so far: $hangs)"
    $p = Start-Process -FilePath $maple -ArgumentList "-q", "`"$script`"" -PassThru -NoNewWindow
    $size = -1; $idle = 0
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 5
        $s = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
        if ($s -eq $size) { $idle += 5 } else { $idle = 0; $size = $s }
        if ($idle -ge $timeout) {
            Write-Host "$(Get-Date -Format T)  no progress for $timeout s: killing Maple"
            taskkill /PID $p.Id /T /F | Out-Null        # this Maple and its kernel only (other Maple sessions keep running)
            $hangs++
            break
        }
    }
}
Write-Host "finished; $hangs hangs"
