param([switch]$SampledTasks, [string]$RunName = '')
$ErrorActionPreference = 'Stop'
$experimentRoot = Split-Path $PSScriptRoot -Parent
if (-not $RunName) {
    $RunName = if ($SampledTasks) { 'ppo_random6_tasks_embeddings_seed7_2m' } else { 'ppo_pass_simple_continue_seed7_2m' }
}
if ($RunName -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Invalid run name.' }
if ((Test-Path -LiteralPath (Join-Path $PSScriptRoot "results/$RunName")) -or
    (Test-Path -LiteralPath (Join-Path $PSScriptRoot "models/$RunName.zip"))) { throw 'Run already exists.' }
$launchRoot = Join-Path $PSScriptRoot "results/launches/$RunName"
$trainingPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
New-Item -ItemType Directory -Path (Join-Path $launchRoot 'source') -Force | Out-Null
Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.py' -File | Copy-Item -Destination (Join-Path $launchRoot 'source')
$trainingArguments = @('-B', '-u', '-m', 'task_wrapper.train', '--run-name', $RunName,
    '--init-model', 'task_wrapper/models/ppo_pass_simple_scratch_seed7_1m_20261130.zip',
    '--plan', 'pass', '--hyperparameters', 'conservative', '--timesteps', '2000000',
    '--num-envs', '4', '--rollout-steps', '1000', '--seed', '7', '--eval-episodes', '100', '--eval-every', '250000')
if ($SampledTasks) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'sampled_tasks.json') -Destination (Join-Path $launchRoot 'task_distribution.json')
    $trainingArguments += @('--task-distribution', "task_wrapper/results/launches/$RunName/task_distribution.json")
    Push-Location -LiteralPath $experimentRoot
    try {
        & $trainingPython -B -m task_wrapper.check_task_reachability `
            --settings (Join-Path $launchRoot 'task_distribution.json') `
            --output (Join-Path $launchRoot 'reachability.json')
        if ($LASTEXITCODE -ne 0) { throw 'Random-task reachability verification failed. Training was not launched.' }
    } finally { Pop-Location }
}
$trainingProcess = Start-Process -FilePath $trainingPython -ArgumentList $trainingArguments `
    -WorkingDirectory $experimentRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $launchRoot 'training_stdout.log') `
    -RedirectStandardError (Join-Path $launchRoot 'training_stderr.log')
[ordered]@{run_name=$RunName; process_id=$trainingProcess.Id; arguments=$trainingArguments;
    launched_utc=[DateTime]::UtcNow.ToString('o'); additional_steps=2000000; source_lifetime_steps=1000000;
    expected_lifetime_steps=3000000; sampled_tasks=[bool]$SampledTasks;
    tasks_per_episode=$(if ($SampledTasks) {6} else {$null});
    task_timeout_seconds=$(if ($SampledTasks) {20} else {$null});
    initialization='Previous final actor/critic retained; optimizer reset; LR schedule restarted at 3e-5';
    tensorboard_port=$(if ($SampledTasks) {6025} else {6024})} |
    ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $launchRoot 'launch.json') -Encoding UTF8
Get-Content -LiteralPath (Join-Path $launchRoot 'launch.json')
