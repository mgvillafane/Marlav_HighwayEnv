param(
    [string]$RunName = 'ppo_pass_simple_scratch_seed7_1m_20261130',
    [int]$Timesteps = 1000000,
    [string]$PythonPath = 'task_wrapper/.venv/Scripts/python.exe'
)
$ErrorActionPreference = 'Stop'
$experimentRoot = Split-Path $PSScriptRoot -Parent
$experimentPython = Join-Path $experimentRoot $PythonPath
$launchRoot = Join-Path $PSScriptRoot "results/launches/$RunName"
if ($RunName -notmatch '^[a-zA-Z0-9_-]+$') { throw 'RunName must be a single directory name.' }
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot "results/$RunName")) {
    throw 'This run already exists. Choose a different RunName.'
}
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot "models/$RunName.zip")) {
    throw 'This model already exists. Choose a different RunName.'
}
if (-not (Test-Path -LiteralPath $experimentPython)) { throw "Python environment missing: $experimentPython" }
New-Item -ItemType Directory -Path (Join-Path $launchRoot 'source') -Force | Out-Null
Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.py' -File | Copy-Item -Destination (Join-Path $launchRoot 'source')
$configurationSource = Join-Path $PSScriptRoot 'models/ppo_pass_stable_seed7_1m.json'
Copy-Item -LiteralPath $configurationSource -Destination (Join-Path $launchRoot 'configuration_source.json')
$configurationRelative = "task_wrapper/results/launches/$RunName/configuration_source.json"
$experimentArguments = @('-B', '-u', '-m', 'task_wrapper.train', '--run-name', $RunName,
    '--from-scratch', '--config-from', $configurationRelative,
    '--plan', 'pass', '--hyperparameters', 'conservative', '--timesteps', "$Timesteps",
    '--num-envs', '4', '--rollout-steps', '1000', '--seed', '7',
    '--eval-episodes', '100', '--eval-every', '250000')
$experimentProcess = Start-Process -FilePath $experimentPython -ArgumentList $experimentArguments `
    -WorkingDirectory $experimentRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $launchRoot 'training_stdout.log') `
    -RedirectStandardError (Join-Path $launchRoot 'training_stderr.log')
[ordered]@{
    run_name = $RunName
    process_id = $experimentProcess.Id
    arguments = $experimentArguments
    python = $experimentPython
    launched_utc = [DateTime]::UtcNow.ToString('o')
    tensorboard = 'http://127.0.0.1:6023/live'
    initialization = 'Random actor and critic, fresh optimizer, zero previous timesteps; JSON settings only'
    plan = 'BACK -> LEFT/RIGHT -> PASS on selected side with at least 15 m lead -> FRONT'
    scenario = 'One constant-speed traffic car; three lanes; randomized legal lanes and 12-18 m/s traffic; 60-second deadline'
    requested_timesteps = $Timesteps
    hyperparameters = 'LR 3e-5 to 1e-5, rollout 4000, batch 500, 3 epochs, clip 0.1, target KL 0.01, dropout 0'
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $launchRoot 'launch.json') -Encoding UTF8
Get-Content -LiteralPath (Join-Path $launchRoot 'launch.json')
