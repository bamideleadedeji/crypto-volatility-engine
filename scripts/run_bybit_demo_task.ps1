$repo = "$env:USERPROFILE\crypto-volatility-engine"
Set-Location $repo
Get-Content "$repo\.env.bybit_demo" | ForEach-Object {
    if ($_ -match '^\s*([^#=]+)=(.+)$') {
        [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
    }
}

# Wait up to 90s for DNS/Internet connectivity after laptop wake
for ($w = 1; $w -le 9; $w++) {
    if (Test-Connection -ComputerName "1.1.1.1" -Count 1 -Quiet -ErrorAction SilentlyContinue) { break }
    Start-Sleep -Seconds 10
}

# Run with up to 3 automatic retries on transient DNS/network hiccups
for ($attempt = 1; $attempt -le 3; $attempt++) {
    & "C:\Users\user\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\python.exe" "$repo\scripts\bybit_demo_engine.py" *>> "$repo\bybit_demo_scheduler.log"
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 15
}

git add bybit_demo_state.json bybit_demo_trade_log.csv 2>$null
git commit -m "chore(bybit-demo): sync 4h GJR-GARCH demo cycle telemetry" 2>$null
git push origin master 2>$null
