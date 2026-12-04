param(
    [string]$RunName = 'ppo_mixed_static20_dynamic80_seed7_4m',
    [int]$Timesteps = 4000000,
    [string]$InitModel = '',
    [switch]$Resume,
    [double]$LearningRate = 0.0001,
    [double]$FinalLearningRate = 0.00003,
    [int]$TensorboardPort = 6026
)
$ErrorActionPreference = 'Stop'
if ($RunName -notmatch '^[A-Za-z0-9_-]+$') { throw 'Use a single safe run name.' }
if ($Timesteps -le 0 -or $Timesteps % 4000 -ne 0) { throw 'Timesteps must be positive and divisible by 4000.' }
$experimentRoot = Split-Path $PSScriptRoot -Parent
$launchRoot = Join-Path $PSScriptRoot "results/launches/$RunName"
if ($Resume -and -not $InitModel) { throw '-Resume requires -InitModel.' }
$sourceModel = if ($InitModel) { (Resolve-Path -LiteralPath $InitModel).Path } else {
    Join-Path $PSScriptRoot 'models/ppo_random6_scratch_seed7_4m_best.zip'
}
$sourceMetadata = [IO.Path]::ChangeExtension($sourceModel, '.json')
$trainingPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if ((Test-Path -LiteralPath (Join-Path $PSScriptRoot "results/$RunName")) -or
    (Test-Path -LiteralPath (Join-Path $PSScriptRoot "models/$RunName.zip")) -or
    (Test-Path -LiteralPath (Join-Path $launchRoot 'launch.json'))) {
    throw 'This run already exists. Choose another name.'
}
foreach ($requiredPath in @($sourceModel, $sourceMetadata, $trainingPython)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) { throw "Missing required input: $requiredPath" }
}
$sourceSettings = Get-Content -LiteralPath $sourceMetadata -Raw | ConvertFrom-Json
if ($Resume) {
    if (-not $PSBoundParameters.ContainsKey('LearningRate')) {
        $LearningRate = $sourceSettings.ppo_config.learning_rate_schedule.final
        if (-not $LearningRate) { $LearningRate = $sourceSettings.ppo_config.learning_rate }
    }
    if (-not $PSBoundParameters.ContainsKey('FinalLearningRate')) { $FinalLearningRate = 0.00001 }
}
New-Item -ItemType Directory -Path (Join-Path $launchRoot 'source') -Force | Out-Null
Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.py' -File | Copy-Item -Destination (Join-Path $launchRoot 'source')
Copy-Item -LiteralPath $PSCommandPath -Destination (Join-Path $launchRoot 'source/launch_mixed_training.ps1')
Copy-Item -LiteralPath $sourceMetadata -Destination (Join-Path $launchRoot 'configuration_source.json')
if ($Resume) {
    $sourceSettings.environment.goal_config.task_distribution | ConvertTo-Json -Depth 12 |
        Set-Content -LiteralPath (Join-Path $launchRoot 'task_distribution.json') -Encoding UTF8
} else {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'mixed_tasks.json') -Destination (Join-Path $launchRoot 'task_distribution.json')
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'requirements-training.txt') -Destination (Join-Path $launchRoot 'requirements-training.txt')
Push-Location -LiteralPath $experimentRoot
try {
    & $trainingPython -B -m task_wrapper.check_mixed_reachability `
        --source-metadata (Join-Path $launchRoot 'configuration_source.json') `
        --settings (Join-Path $launchRoot 'task_distribution.json') `
        --output (Join-Path $launchRoot 'reachability.json')
    if ($LASTEXITCODE -ne 0) { throw 'Mixed-goal feasibility checks failed; training was not launched.' }
} finally { Pop-Location }
$initializationArgument = if ($Resume) { '--resume-model' } else { '--init-model' }
$resumeGamma = if ($Resume) { $sourceSettings.ppo_config.gamma } else { 0.995 }
$invariantCulture = [Globalization.CultureInfo]::InvariantCulture
$trainingArguments = @('-B', '-u', '-m', 'task_wrapper.train', '--run-name', $RunName,
    $initializationArgument, $sourceModel, '--task-distribution', "task_wrapper/results/launches/$RunName/task_distribution.json",
    '--hyperparameters', 'conservative', '--learning-rate', $LearningRate.ToString($invariantCulture),
    '--final-learning-rate', $FinalLearningRate.ToString($invariantCulture),
    '--gamma', $resumeGamma.ToString($invariantCulture), '--timesteps', "$Timesteps", '--num-envs', '4', '--rollout-steps', '1000',
    '--seed', '7', '--eval-episodes', '100', '--eval-every', '250000',
    '--holdout-episodes', '300', '--goal-type-eval-episodes', '100')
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
    source_model = $sourceModel
    source_sha256 = (Get-FileHash -LiteralPath $sourceModel -Algorithm SHA256).Hash.ToLowerInvariant()
    prior_training_steps = $sourceSettings.actual_timesteps
    source_lifetime_steps = $sourceSettings.total_lifetime_timesteps
    requested_additional_steps = $Timesteps
    initialization = $(if ($Resume) { 'Continue saved policy, embeddings and Adam optimizer without resetting learned state' }
                       else { 'Fine-tune checkpoint; preserve dynamic policy and value outputs; fresh optimizer' })
    expected_inputs = 88
    previous_inputs = $sourceSettings.random_tasks.total_inputs
    learning_rate_initial = $LearningRate
    learning_rate_final = $FinalLearningRate
    static_probability_per_task = 0.2
    dynamic_probability_per_task = 0.8
    dynamic_sampling = 'Uniform independent draws with replacement from all six dynamic tasks'
    static_completion = 'Fixed world point 60-90 m ahead in a sampled road lane; drive through; no stop or hold'
    tasks_per_episode = 6
    task_timeout_seconds = 20
    rationale = $(if ($Resume) { 'Additional user-requested training from the final mixed-goal checkpoint with unchanged task and reward settings; learning rate continues from the prior endpoint' }
                  else { 'Prior 4M run: 13% final monitored six-task success, 66% timeouts; late KL about 0.00002 and zero clipping. Increase learning rate while retaining PPO clipping/KL safeguards; gamma 0.995 covers a longer horizon.' })
    final_tests = '300 independent mixed episodes plus 100 static-only and 100 dynamic-only episodes; not used for checkpoint selection'
    tensorboard = "http://127.0.0.1:$TensorboardPort/live"
} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $launchRoot 'launch.json') -Encoding UTF8
Get-Content -LiteralPath (Join-Path $launchRoot 'launch.json')
