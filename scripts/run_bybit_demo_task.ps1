$repo = "$env:USERPROFILE\crypto-volatility-engine"
Set-Location $repo
Get-Content "$repo\.env.bybit_demo" | ForEach-Object {
    if ($_ -match '^\s*([^#=]+)=(.+)$') {
        [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
    }
}
python "$repo\scripts\bybit_demo_engine.py"
git add bybit_demo_state.json bybit_demo_trade_log.csv 2>$null
git commit -m "chore(bybit-demo): sync 4h GJR-GARCH demo cycle telemetry" 2>$null
git push origin master 2>$null
