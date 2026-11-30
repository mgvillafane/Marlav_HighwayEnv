$ErrorActionPreference = 'Stop'
$experimentRoot = Split-Path $PSScriptRoot -Parent
$experimentName = 'ppo_pass_stable_seed7_1m'
$experimentPython = Join-Path $experimentRoot 'baseline_waypoint/.venv/Scripts/python.exe'
$launchRoot = Join-Path $PSScriptRoot "results/launches/$experimentName"
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot "results/$experimentName")) {
    throw 'This run already exists. Preserve it and choose a different run name.'
}
New-Item -ItemType Directory -Path (Join-Path $launchRoot 'source') -Force | Out-Null
Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.py' -File | Copy-Item -Destination (Join-Path $launchRoot 'source')
$experimentArguments = @('-B', '-u', '-m', 'task_wrapper.train', '--run-name', $experimentName,
    '--plan', 'pass', '--hyperparameters', 'conservative', '--timesteps', '1000000',
    '--num-envs', '4', '--rollout-steps', '1000', '--seed', '7',
    '--init-model', 'task_wrapper/models/ppo_sequence_overtake_seed7_1m_best.zip',
    '--eval-episodes', '100', '--eval-every', '250000')
$experimentProcess = Start-Process -FilePath $experimentPython -ArgumentList $experimentArguments `
    -WorkingDirectory $experimentRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $launchRoot 'training_stdout.log') `
    -RedirectStandardError (Join-Path $launchRoot 'training_stderr.log')
[ordered]@{run_name=$experimentName; process_id=$experimentProcess.Id; arguments=$experimentArguments;
    launched_utc=[DateTime]::UtcNow.ToString('o'); tensorboard='http://127.0.0.1:6022/live';
    initialization='Best 750k sequence checkpoint; semantic input expansion 73 -> 76; optimizer reset';
    plan='BACK -> SIDE -> PASS on chosen side with >=15 m lead -> FRONT';
    hyperparameters='LR 3e-5 to 1e-5, rollout 4000, batch 500, 3 epochs, clip 0.1, target KL 0.01, dropout 0'} |
    ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $launchRoot 'launch.json') -Encoding UTF8
Get-Content -LiteralPath (Join-Path $launchRoot 'launch.json')
