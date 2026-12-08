$procs = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*MatAnyone-E*server.py*" -or $_.CommandLine -like "*MatAnyone-E*app.py*" }
foreach ($p in $procs) {
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    Write-Output "Stopped MatAnyone-E Studio (PID $($p.ProcessId))"
}
