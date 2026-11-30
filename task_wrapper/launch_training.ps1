$ErrorActionPreference = 'Stop'
$experimentRoot = Split-Path $PSScriptRoot -Parent
$experimentName = 'ppo_sequence_overtake_seed7_1m'
$experimentPython = Join-Path $experimentRoot 'baseline_waypoint/.venv/Scripts/python.exe'
$launchRoot = Join-Path $PSScriptRoot "results/launches/$experimentName"
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot "results/$experimentName")) {
    throw 'The training run already exists; preserve it and choose another run name.'
}
New-Item -ItemType Directory -Path (Join-Path $launchRoot 'source') -Force | Out-Null
foreach ($source in @('train.py', 'experiment.py', 'evaluate.py', 'wrapper.py', 'demo.py')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $source) -Destination (Join-Path $launchRoot "source/$source")
}
$experimentArguments = @('-B', '-u', '-m', 'task_wrapper.train',
    '--run-name', $experimentName, '--timesteps', '1000000', '--num-envs', '4',
    '--rollout-steps', '250', '--seed', '7', '--eval-episodes', '100', '--eval-every', '250000')
$experimentProcess = Start-Process -FilePath $experimentPython -ArgumentList $experimentArguments `
    -WorkingDirectory $experimentRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $launchRoot 'training_stdout.log') `
    -RedirectStandardError (Join-Path $launchRoot 'training_stderr.log')
$launch = [ordered]@{
    run_name = $experimentName
    process_id = $experimentProcess.Id
    launched_utc = [DateTime]::UtcNow.ToString('o')
    python = $experimentPython
    arguments = $experimentArguments
    initialization = '2M full-guidance PPO actor and critic; 4 zero-initialized task-progress inputs added; optimizer reset'
    additional_training_steps = 1000000
    sequence = 'BACK -> uniformly sampled legal LEFT/RIGHT -> FRONT of car #1'
    tensorboard = 'http://127.0.0.1:6021/live'
}
$launch | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $launchRoot 'launch.json') -Encoding UTF8
$launch | ConvertTo-Json -Depth 5
