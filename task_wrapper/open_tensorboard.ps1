param([string]$RunName = 'ppo_pass_simple_scratch_seed7_1m_20261130', [int]$Port = 6023)
$ErrorActionPreference = 'Stop'
$dashboardRoot = Split-Path $PSScriptRoot -Parent
$dashboardUrl = "http://127.0.0.1:$Port/live"
$dashboardPython = Join-Path $dashboardRoot '.tensorboard-venv/Scripts/python.exe'
$launchRoot = Join-Path $PSScriptRoot "results/launches/$RunName"
New-Item -ItemType Directory -Path $launchRoot -Force | Out-Null
$dashboardReady = $false
try {
    $response = Invoke-WebRequest -Uri $dashboardUrl -UseBasicParsing -TimeoutSec 2
    $dashboardReady = $response.StatusCode -eq 200
} catch { }
if (-not $dashboardReady) {
    $dashboardArguments = @('-B', '-u', 'monitor_training.py', '--port', "$Port",
        '--ppo-logdir', "task_wrapper/results/$RunName", '--latest', '1')
    $dashboardProcess = Start-Process -FilePath $dashboardPython -ArgumentList $dashboardArguments `
        -WorkingDirectory $dashboardRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $launchRoot 'tensorboard_stdout.log') `
        -RedirectStandardError (Join-Path $launchRoot 'tensorboard_stderr.log')
    $dashboardProcess.Id | Set-Content -LiteralPath (Join-Path $launchRoot 'tensorboard.pid')
    for ($attempt = 0; $attempt -lt 45; $attempt++) {
        Start-Sleep -Seconds 1
        try {
            $response = Invoke-WebRequest -Uri $dashboardUrl -UseBasicParsing -TimeoutSec 1
            if ($response.StatusCode -eq 200) { $dashboardReady = $true; break }
        } catch { }
        if ($dashboardProcess.HasExited) { throw 'TensorBoard exited; inspect its logs.' }
    }
}
if (-not $dashboardReady) { throw 'TensorBoard has not responded yet; inspect its logs.' }
Write-Output "TensorBoard ready: $dashboardUrl"
Start-Process $dashboardUrl
