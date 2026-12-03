param(
    [string]$RunName = 'ppo_random6_scratch_seed7_4m',
    [int]$Timesteps = 4000000
)
$ErrorActionPreference = 'Stop'
$experimentRoot = Split-Path $PSScriptRoot -Parent
if ($RunName -notmatch '^[a-zA-Z0-9_-]+$') { throw 'RunName must be a single directory name.' }
if ($Timesteps -le 0 -or $Timesteps % 4000 -ne 0) { throw 'Timesteps must be positive and divisible by the 4,000-transition rollout.' }
$launchRoot = Join-Path $PSScriptRoot "results/launches/$RunName"
if ((Test-Path -LiteralPath (Join-Path $PSScriptRoot "results/$RunName")) -or
    (Test-Path -LiteralPath (Join-Path $PSScriptRoot "models/$RunName.zip")) -or
    (Test-Path -LiteralPath (Join-Path $launchRoot 'launch.json'))) { throw 'This run already exists. Choose another name.' }
$trainingPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $trainingPython)) { throw 'Task Wrapper Python environment is missing.' }
New-Item -ItemType Directory -Path (Join-Path $launchRoot 'source') -Force | Out-Null
Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.py' -File | Copy-Item -Destination (Join-Path $launchRoot 'source')
Copy-Item -LiteralPath $PSCommandPath -Destination (Join-Path $launchRoot 'source/launch_random_scratch_training.ps1')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'requirements-training.txt') -Destination (Join-Path $launchRoot 'requirements-training.txt')
# Read only JSON settings from the completed run. No model archive is an input.
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'models/ppo_pass_simple_continue_seed7_2m.json') `
    -Destination (Join-Path $launchRoot 'configuration_source.json')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'sampled_tasks.json') -Destination (Join-Path $launchRoot 'task_distribution.json')
$settings = Get-Content -LiteralPath (Join-Path $launchRoot 'task_distribution.json') -Raw | ConvertFrom-Json
if ($settings.tasks_per_episode -ne 6 -or $settings.task_timeout_seconds -ne 20) {
    throw 'This requested experiment requires six independent draws and a 20-second deadline per task.'
}
Push-Location -LiteralPath $experimentRoot
try {
    & $trainingPython -B -m task_wrapper.check_task_reachability `
        --source-metadata (Join-Path $launchRoot 'configuration_source.json') `
        --settings (Join-Path $launchRoot 'task_distribution.json') `
        --output (Join-Path $launchRoot 'reachability.json')
    if ($LASTEXITCODE -ne 0) { throw 'Reachability checks failed; training was not launched.' }
} finally { Pop-Location }
$trainingArguments = @('-B', '-u', '-m', 'task_wrapper.train', '--run-name', $RunName,
    '--from-scratch', '--config-from', "task_wrapper/results/launches/$RunName/configuration_source.json",
    '--task-distribution', "task_wrapper/results/launches/$RunName/task_distribution.json",
    '--hyperparameters', 'conservative', '--timesteps', "$Timesteps", '--num-envs', '4',
    '--rollout-steps', '1000', '--seed', '7', '--eval-episodes', '100', '--eval-every', '250000')
$trainingProcess = Start-Process -FilePath $trainingPython -ArgumentList $trainingArguments `
    -WorkingDirectory $experimentRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $launchRoot 'training_stdout.log') `
    -RedirectStandardError (Join-Path $launchRoot 'training_stderr.log')
[ordered]@{
    run_name = $RunName
    process_id = $trainingProcess.Id
    launched_utc = [DateTime]::UtcNow.ToString('o')
    python = $trainingPython
    arguments = $trainingArguments
    initialization = 'Random actor, critic and task embeddings; fresh optimizer; no model weights loaded'
    prior_training_steps = 0
    requested_training_steps = $Timesteps
    task_sampling = 'Uniform independent draws with replacement from all six tasks; draw next after success'
    tasks_per_episode = 6
    task_timeout_seconds = 20
    embedding_dimension = 8
    observation_features = 86
    hyperparameters = 'LR 3e-5 to 1e-5 over 4M steps, rollout 4000, batch 500, 3 epochs, clip 0.1, target KL 0.01, dropout 0'
    tensorboard = 'http://127.0.0.1:6025/live'
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $launchRoot 'launch.json') -Encoding UTF8
Get-Content -LiteralPath (Join-Path $launchRoot 'launch.json')
