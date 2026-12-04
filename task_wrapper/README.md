# Goals relative to cars

## Three-million-step mixed-goal continuation

`ppo_mixed_static20_dynamic80_continue_seed7_3m` continues the final checkpoint
of the completed 4M mixed-goal run for **3,000,000 additional steps**, bringing
mixed-goal training to 7M steps (10.528M lifetime including earlier dynamic tasks).
[Run status](results/ppo_mixed_static20_dynamic80_continue_seed7_3m/run.json),
[live TensorBoard](http://127.0.0.1:6027/live).

The 20% static / 80% dynamic draws, 88 policy features, rewards, six-task episode
and 20-second deadlines are retained. Native checkpoint loading restores the
actor, critic, all task embeddings and Adam optimizer state. Learning rate
continues from 3e-5 and declines to 1e-5 over the additional 3M steps. PPO rollout,
batch, epochs, gamma and clipping settings must match the saved checkpoint.
Only the new training budget is counted toward the 3M target.

The source model achieved 49.3% all-six success on 300 mixed held-out episodes;
static-only and dynamic-only episode success were 31% and 58%. The continuation
retains periodic monitoring and automatically repeats the final 300 mixed,
100 static-only and 100 dynamic-only episode evaluations.

```powershell
& ./task_wrapper/launch_mixed_training.ps1 -RunName ppo_mixed_continue_repeat_seed7_3m -Timesteps 3000000 -Resume -InitModel task_wrapper/models/ppo_mixed_static20_dynamic80_seed7_4m.zip -TensorboardPort 6027
```

## Mixed static and dynamic goals (December 3, 2026)

The new run is `ppo_mixed_static20_dynamic80_seed7_4m`: **4M additional steps**
fine-tuning the previous random-task run's best monitoring checkpoint (3.528M
prior steps). [Configuration and status](results/ppo_mixed_static20_dynamic80_seed7_4m/run.json),
[live TensorBoard](http://127.0.0.1:6026/live).

Each task draw independently chooses a **static waypoint with probability 20%**,
otherwise one of the six dynamic tasks uniformly (13.33% each overall). This
ratio applies to draws, not timesteps or a fixed quota per episode. Keep six
completions per episode and a 20-second deadline for each task, with one traffic
car in the middle of a three-lane road. No car or simulator reset occurs between goals.

A static waypoint is sampled 60-90 m ahead of ego, in a uniformly sampled road
lane. Its world position stays fixed throughout that task. Driving through the
box within ±5 m longitudinally and ±1.8 m laterally of it completes it in one decision; there is no
speed matching, stopping, or hold. The moving traffic car remains an obstacle.
Dynamic goals retain their existing holds and passing constraints. Progress
potentials are rebased at every handoff, including static goals.

[Sampling settings](mixed_tasks.json) and [implementation](mixed_goals.py) add
a fifth `slot` one-hot entry for STATIC and a sixth `task_progress` entry.
STATIC is appended to the task-token vocabulary; every old task ID is retained.
The learned embedding remains eight-dimensional. PPO expands from **86 to 88
features**, copies actor/critic columns by feature name, initializes new one-hot
columns to zero, and retains all seven old embedding rows. Dynamic action
probabilities and value predictions are verified before training; the new
static embedding is trainable. Existing 86-feature archives still load normally.

The previous run's late KL was about 0.00002 with zero clipping, and timeouts
remained common. The new learning rate is **1e-4 -> 3e-5**, with **gamma 0.995**
(about a 20-second discount horizon at 10 Hz, versus about 10 seconds before).
Keep four environments, 4,000 transitions per update, batch 500, three epochs,
clip 0.1, target KL 0.01, entropy 0.01, zero dropout and the existing reward weights.
These are experiment choices; improved performance has not yet been established.

Monitoring uses the same 100 seeds before training and roughly every 250k steps.
After training, automatically evaluate the final model on 300 independent mixed
episodes, 100 static-only episodes and 100 dynamic-only episodes. Tests report
both all-six episode outcomes and per-drawn-task rates for static/dynamic goals;
these independent sets do not select the best checkpoint.

```powershell
& ./task_wrapper/launch_mixed_training.ps1 -RunName ppo_mixed_repeat_seed7_4m
```

The launcher snapshots code/settings and checks native-action feasibility for
72 dynamic -> static -> dynamic cases before starting. These are tested-state
witnesses, not a guarantee for every possible state. The separate diagnostic
controllers are never used to drive PPO training. Focused simulator, sampling,
transfer, learning/reload and test-output checks are in `test_mixed_goals.py`.

## Completed random-task scratch experiment

The 4M-step run finished in 11,114 seconds (about 3.09 hours). Its final 100
monitoring episodes achieved 13% all-six success, 21% collisions, 66% timeouts
and 2.38 completed tasks per episode. The best monitoring checkpoint at 3.528M
achieved 15% success and 19% collisions. Monitoring seeds select checkpoints
and are not an independent test.

On December 3, both checkpoints were evaluated on the same 300 new episode seeds
(20000-20299). [Raw results and comparison](results/ppo_random6_scratch_seed7_4m/independent_20261203/comparison.json):

| Checkpoint | All-six success | Collisions | Timeouts | Mean tasks / 6 |
| --- | ---: | ---: | ---: | ---: |
| Final, 4M | 14.7% (44/300) | 25.0% | 60.3% | 2.38 |
| Monitoring-selected, 3.528M | 10.3% (31/300) | 21.7% | 68.0% | 2.15 |

The final model's per-drawn-task success rates were FRONT 71.9%, BACK 37.5%,
LEFT 92.7%, RIGHT 51.4%, PASS LEFT 86.5%, PASS RIGHT 98.2%. These conditional
task-attempt rates are distinct from completing the entire six-task episode.
BACK and RIGHT remain weaknesses. The last 100 stochastic training episodes
had 39% success and 60% collisions; this is not the deterministic test result.
The mixed run's source was chosen using monitoring results before this new test.

### Original scratch-run configuration

`ppo_random6_scratch_seed7_4m` trains a new PPO for **4,000,000 steps from random
weights**, including a fresh actor, critic, task embeddings and optimizer.
[Live TensorBoard](http://127.0.0.1:6025/live),
[configuration/status](results/ppo_random6_scratch_seed7_4m/run.json).
It uses six independent uniform task draws per episode, a 20-second deadline
per task, and the 86-feature current-task embedding policy described below.
The previous model's JSON supplies settings only; no checkpoint is loaded.

Four environments collect 4,000 transitions per rollout. PPO uses batch size
500, three epochs, gamma 0.99, clip 0.1, target KL 0.01, dropout zero, and a linear
learning rate of 3e-5 to 1e-5 over the 4M-step run. Checkpoints are saved every
100k steps; 100 fixed monitoring seeds are evaluated before training, roughly
every 250k steps at rollout boundaries, and at the end. Launch logs, source and
configuration snapshots, and the repeated 216-case reachability check are under
`results/launches/ppo_random6_scratch_seed7_4m/`.

To repeat with a new run name:

```powershell
& ./task_wrapper/launch_random_scratch_training.ps1 -RunName ppo_random6_scratch_repeat_seed7_4m
```

The previous final model's [PDF results](results/ppo_pass_simple_continue_seed7_2m/analysis_20261130/results_report.pdf)
and [video index](results/ppo_pass_simple_continue_seed7_2m/analysis_20261130/videos.json)
include independent evaluations: 600/600 successes on the original sequence,
66/600 all-six successes on random tasks, 533 collisions and one task timeout.
Those random-task results use frozen original weights without the newly trained
embedding inputs; the scratch run above trains those inputs from the start.

## Online random-task experiment

The prepared experiment is now `ppo_random6_tasks_embeddings_seed7_2m`.
The previous three plan templates and future-plan token inputs have been removed.
At reset, draw one task uniformly from FRONT, BACK, LEFT, RIGHT, PASS LEFT,
and PASS RIGHT. Draw again only after success, independently and with replacement.
Complete **six tasks** to finish an episode successfully. Repeats are allowed;
there is no required first task, route order, or preselected future task list.

Each task gets **20 seconds of simulation time** (200 decisions at 10 Hz).
Its timer resets when the next task is drawn. A task timeout immediately truncates
the whole episode and applies the existing timeout penalty once. Collision,
target loss or a PASS route violation also ends the episode. Success on the
deadline counts. Holds remain 0.5 seconds for slot goals and 0.1 seconds for PASS;
each completion keeps its +50 bonus. Only one task can complete per decision.
The physical episode and both car identities continue across task changes.

The [settings](sampled_tasks.json) define the six draws and the 20-second timeout.
To make every task available after every other task in this simple scenario:

- Keep the one constant-speed target in the center lane of the three-lane road.
  Ego's initial lane and traffic speeds remain randomized.
- Extend the uniformly spaced ego target-speed grid to 5-25 m/s. This allows
  returning behind the slowest 12 m/s target within the time budget.
- PASS includes approaching the selected adjacent lane. Its lane constraint
  starts at first entry and resets with each newly drawn task.
- Complete PASS with a 15-25 m lead in the selected lane. The bounded success
  region ensures the following BACK task does not start arbitrarily far away.
- Allow up to 120 seconds for six tasks, with a one-tick native safety margin.
  The individual deadline, rather than the old 60-second episode cap, governs failure.

The policy observes a learned 8-dimensional embedding of the **current** task,
completed-task fraction and remaining task time. There are no future-task
embeddings. Existing compatibility inputs encode the current goal category and
side; they have no sequence-position meaning. The resulting extractor has
86 features (76 inherited plus 10 added). New actor/critic input columns start at
zero, preserving the source policy's initial predictions on the supplied inputs.

[Simulator reachability checks](check_task_reachability.py) exercise all 36
directed task pairs at both traffic-speed endpoints, from task centers and
longitudinal goal boundaries, including high-speed PASS completions.
The driver supplies test witnesses using ordinary simulator actions; it is never
used during policy training. Positions are set only for initial test fixtures.
[Saved verification](results/random6_reachability.json) includes action traces and
the exact coverage. This checks physical feasibility, not learned-policy success.

Launch the prepared experiment with:

```powershell
& ./task_wrapper/launch_continuation_training.ps1 -SampledTasks
& ./task_wrapper/open_tensorboard.ps1 -RunName ppo_random6_tasks_embeddings_seed7_2m -Port 6025
```

The launcher reruns reachability checks before starting the 2M additional-step
run from the final 1M checkpoint. Source snapshots, copied sampling settings,
verification and launch logs are saved together. This separate 2M warm-start
continuation was not launched; the completed 4M scratch run and the new mixed-goal
training are described above.

TensorBoard records per-task draw counts, completions, completion times,
timeouts, six-task episode success, reward and PPO losses. Individual task draws
and completions are retained in `task_events.jsonl`.
Monitoring uses the same episode seeds 10000-10099 before, during and after
training; next-task draws are online, so successful policies encounter longer
prefixes of each seed's task stream.

After training, the prepared independent comparison uses 600 episode seeds
starting at 20000 and reports per-task attempts, success, timeouts, collisions and
route violations as well as all-six episode success:

```powershell
.\task_wrapper\.venv\Scripts\python.exe -B -m task_wrapper.evaluate_task_experiment --control-model task_wrapper/models/ppo_pass_simple_continue_seed7_2m.zip
```

It evaluates the source policy, fixed continuation and random-task continuation
on the same new task definitions and traffic conditions. The experiment changes
task sampling, embeddings and reachability settings together; its results do not
isolate the embedding's contribution.

## Existing fixed-sequence continuation

`ppo_pass_simple_continue_seed7_2m` continues the final scratch-trained 1M model
for 2M additional decisions (3M lifetime) using its original passing sequence.
[Live TensorBoard](http://127.0.0.1:6024/live).
That separate run retains its launch-time source and environment settings.

Fresh run (November 30, 2026): `ppo_pass_simple_scratch_seed7_1m_20261130`
trains for **1,000,000 steps from random weights**, with zero previous training
steps and no checkpoint loading. [Live TensorBoard](http://127.0.0.1:6023/live),
[configuration/status](results/ppo_pass_simple_scratch_seed7_1m_20261130/run.json),
[configuration verification](results/ppo_pass_simple_scratch_seed7_1m_20261130/configuration_verification.json).

It retains the previous strict-passing setup: one constant-speed traffic car,
three lanes, randomized legal lanes and 12-18 m/s traffic speeds, a 60-second
deadline, and BACK -> LEFT/RIGHT -> PASS (15 m clearance) -> FRONT. The PPO
settings match `ppo_pass_stable_seed7_1m`: four environments, 1,000 steps per
environment per rollout, minibatches of 500, three epochs, LR 3e-5 -> 1e-5,
clip 0.1, target KL 0.01, and dropout zero. TensorBoard includes
`progress/total_timesteps`, `progress/fraction_complete`, rewards, success rates,
stage completion, evaluations, and PPO losses, with environment steps on the x-axis.

Use the new Python 3.13 environment at `task_wrapper/.venv`; package versions are
pinned to the previous environment in `requirements-training.txt`. To repeat,
choose a new run name:

```powershell
& ./task_wrapper/launch_scratch_training.ps1 -RunName ppo_pass_simple_scratch_repeat_seed7_1m
& ./task_wrapper/open_tensorboard.ps1 -RunName ppo_pass_simple_scratch_repeat_seed7_1m -Port 6023
```

Model cleanup removed 30 unused pilot, smoke-test, and periodic model archives
and their JSON metadata (59 MiB); both previous experiments' final and best
models remain. [Deletion manifest](results/model_cleanup_20261130.json).

New strict-passing experiment: `ppo_pass_stable_seed7_1m` adds explicit PASS LEFT
and PASS RIGHT stages. [Live TensorBoard](http://127.0.0.1:6022/live),
[configuration/status](results/ppo_pass_stable_seed7_1m/run.json),
[report](results/ppo_pass_stable_seed7_1m/TRAINING_REPORT.md).

The four-stage plan is **BACK → LEFT/RIGHT → PASS LEFT/RIGHT → FRONT** of the same
car. PASS requires a 15 m lead in the selected adjacent lane. Returning to the
target's lane before completing PASS ends the episode with a -50 route-violation
penalty, reported separately from collisions. Actions are never masked. PASS
permits overtaking speed and needs one 0.1-second decision beyond the clearance;
the other stages retain their position, speed and hold requirements. It earns
one normal +50 stage bonus, so four completed stages earn four bonuses.

`RelativeTask(1, "pass_left", pass_clearance=15.0)` and `pass_right` use
`task_wrapper.passing.PassingManeuverEnv`; `PassingSequenceEnv` supplies balanced,
legal randomized plans. The new policy has 76 inputs: 69 inherited inputs, five
stage entries and two persistent passing-side entries. During PASS the positional
target is ahead in the selected side lane; FRONT activates only after clearance.

The conservative settings are a linear learning rate of 3e-5 → 1e-5, 4,000 rollout
transitions, minibatches of 500, three epochs, clip range 0.1, target KL 0.01 and
dropout zero. Controlled 20k pilots compare this bundle with the old parameters
on identical strict tasks and initial weights. The first pilot pair used FRONT
conditioning during PASS and failed; its metadata records that representation.
The corrected pair uses side-lane conditioning and is retained separately under
`ppo_pass_pilot_*_side_seed7_20k`. Pilot results do not establish multi-seed robustness.

Latest training result (November 22, 2026): the requested **1,000,000 additional
steps** completed in 29.3 minutes. The final model reached **55% success on the
100 monitoring cases** and **61% on 100 independent cases**. The saved best
checkpoint at 750k reached **78% on both sets with zero collisions**; the final
model regressed on LEFT sequences. [Full report](results/ppo_sequence_overtake_seed7_1m/TRAINING_REPORT.md),
[plots](results/ppo_sequence_overtake_seed7_1m/training_summary.png),
[final model](models/ppo_sequence_overtake_seed7_1m.zip),
[best checkpoint](models/ppo_sequence_overtake_seed7_1m_best.zip).

New examples: [RIGHT using the final 1M model (12 s)](results/ppo_sequence_overtake_seed7_1m/videos/right/sequence.mp4),
[BACK -> LEFT -> FRONT using the best 750k checkpoint (14 s)](results/ppo_sequence_overtake_seed7_1m/videos/best_left/sequence.mp4).
The [final model's LEFT timeout](results/ppo_sequence_overtake_seed7_1m/videos/left/sequence.mp4) is also retained.

Passing-side limitation: LEFT/RIGHT in these results identifies the required side-slot
visit. The later FRONT task allows either passing route. Inspection of the fixed
750k LEFT example shows that it visits LEFT, returns behind the target, then passes
on RIGHT. Its sequence success does not demonstrate a left-side overtake. The
[policy diagnostic](results/ppo_sequence_overtake_seed7_1m/left_policy_diagnosis.json)
also compares each model's actual LEFT-to-FRONT handoff with its reflected RIGHT state.

`SequentialTaskWrapper` changes the active goal when the previous one succeeds:

```text
BACK of car #1  ->  LEFT or RIGHT of car #1  ->  FRONT of car #1  ->  SUCCESS
```

The same highway episode continues across every arrow. No car is repositioned,
the clock keeps running, and the policy still chooses the original five driving
actions. This enforces an ordered task curriculum; it does not supply the driving
actions or guarantee that an existing policy has learned every handoff.

## Use the wrapper

```python
from baseline_dynamic_waypoint.single_car import SingleCarWaypointEnv
from task_wrapper import RelativeTask, SequentialTaskWrapper

env = SequentialTaskWrapper(
    SingleCarWaypointEnv(),
    [
        RelativeTask(car_id=1, slot="back"),
        RelativeTask(car_id=1, slot="left_or_right"),
        RelativeTask(car_id=1, slot="front"),
    ],
)
observation, info = env.reset(seed=7)
print(info["vehicle_registry"])
```

Tasks can also be dictionaries, for example `{"car_id": 1, "slot": "back"}`.
The sequence may refer to different cars when the underlying environment contains
multiple traffic cars:

```python
tasks = [RelativeTask(1, "back"), RelativeTask(1, "left_or_right"),
         RelativeTask(1, "front"), RelativeTask(2, "back")]
```

IDs are the indices of `road.vehicles` **at reset**, including ego (normally #0).
The wrapper binds each ID to its vehicle object for the entire episode, even if
the road's vehicle list is reordered. IDs are not nearest-car observation rows,
and their physical identities are not persistent across different resets. Ego
and unknown IDs are rejected. A disappeared car cannot be replaced by a new
vehicle that happens to occupy its old list index.

`left` and `right` are relative to the target car's lane. `left_or_right` selects
the nearest on-road, enabled side **when that task activates**, with LEFT winning
ties. It does not assess whether the lane is clear. Use an explicit side when the
route must use that side. Off-road or disabled tasks are rejected at reset; a
target that becomes unavailable later ends the sequence without success.

## Completion, observations and rewards

Each stage inherits the wrapped environment's completion checks: slot position,
hold duration, optional speed tolerance, and settled lane changes for the
committed-lane environment. Override the hold duration for one task with
`RelativeTask(1, "back", hold_seconds=1.0)`. Only one stage can complete in a
`step` call. Entering a future goal cannot skip a preceding stage.

- Intermediate success activates the next goal immediately and returns
  `terminated=False`, `is_success=False`, and `task_completed=True`.
- Final success returns `terminated=True`, `is_success=True`, and
  `sequence_success=True`.
- Collision terminates; target loss or the original episode deadline truncates.
  Collision and active-target loss cannot count as stage success. If an intermediate goal succeeds exactly at the
  deadline, the stage is recorded but the unfinished sequence still times out.
- `info["active_task"]` describes the returned observation's goal.
  `info["completed_task"]` describes the goal completed by that action, including
  its car ID, resolved side, time, positions, and hold count. `task_history` retains
  all completion events. `completed_tasks` is the number completed.
- The reward belongs to the physical action on the **previous** goal; the
  observation after a handoff belongs to the **new** goal. Each completed goal
  keeps its usual success bonus (normally +50, up to +150 for three stages).
  Episode reward totals remain cumulative. Progress potentials and hold counters
  are rebased at handoffs, so changing targets does not itself earn progress.
- By default `task_progress` is an additional one-hot observation of length
  `len(tasks) + 1`, indicating the active stage or final completion. Use it when
  training so the policy can distinguish stages. With
  `include_task_context=False`, the existing policy input layout is preserved.

Wrap a `DynamicGoalHighwayEnv`, `SingleCarWaypointEnv`, `ManeuverGuidanceEnv`,
or `CommittedLaneEnv` directly. Put `Monitor`, vector environments and auto-reset
wrappers **outside** the sequence wrapper. The wrapper relies on the existing
moving-slot environment's retargeting internals; it is not a wrapper for arbitrary
Gymnasium environments. Like the original task, it freezes lane changes on the
active target. The underlying environment still generates the initial traffic.

## Training

The wrapper is an ordinary Gymnasium environment and works with PPO's dictionary
policy. Starting with the `env` above:

```python
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

model = PPO("MultiInputPolicy", Monitor(env), n_steps=256, batch_size=256,
            learning_rate=3e-4, device="cpu", seed=7)
model.learn(total_timesteps=1_000_000)
model.save("task_wrapper/sequence_ppo")
env.close()
```

This is an example training call, not a new training result. A short PPO learning
smoke check is included in the tests. To reuse an existing policy immediately,
disable the added task context and keep that checkpoint's environment configuration.

The actual 1M-step continuation uses `task_wrapper.train`: the final 2M full-guidance
checkpoint supplies the actor and critic, four zero-initialized stage inputs expand
the observation from 69 to 73, and the optimizer is reset. Initial action probabilities
and value predictions are checked against the source checkpoint before training.
LEFT/RIGHT plans are sampled uniformly, followed by a legal target lane and randomized
ego lanes and traffic speeds, with a shared 60-second episode deadline. Fast kinematics
assembly is verified against the native observations and transitions in the tests.

The run is `ppo_sequence_overtake_seed7_1m`:
[TensorBoard](http://127.0.0.1:6021/live),
[configuration and live status](results/ppo_sequence_overtake_seed7_1m/run.json),
[training report](results/ppo_sequence_overtake_seed7_1m/TRAINING_REPORT.md).
Checkpoints are saved every 100k decisions; deterministic monitoring evaluation
uses the same 100 scenarios before training, at 250k/500k/750k, and at the final 1M.
An additional 100 paired scenarios starting at seed 20000 are evaluated only after
training and do not select the best checkpoint. Each evaluation has equal LEFT/RIGHT plans.

```powershell
# Use a new run name to reproduce without overwriting existing measurements.
.\baseline_waypoint\.venv\Scripts\python.exe -B -u -m task_wrapper.train --run-name ppo_sequence_repeat_seed7_1m --timesteps 1000000 --num-envs 4 --rollout-steps 250 --seed 7
.\baseline_waypoint\.venv\Scripts\python.exe -B -m task_wrapper.report --run ppo_sequence_overtake_seed7_1m
.\baseline_waypoint\.venv\Scripts\python.exe -B -m task_wrapper.demo --model task_wrapper/models/ppo_sequence_overtake_seed7_1m.zip --side right --output task_wrapper/results/ppo_sequence_overtake_seed7_1m/videos/right
```

The detached launch and browser-opening scripts are `launch_training.ps1` and
`open_tensorboard.ps1`. Launch logs and a source snapshot are preserved under
`results/launches/ppo_sequence_overtake_seed7_1m/`.

## Original example before sequence training

[Watch BACK -> RIGHT -> FRONT](results/right/sequence.mp4).
[Trace and completion events](results/right/episode.json).

The video reuses the **final 2M full-guidance PPO** checkpoint, with deterministic
actions and no new training, scripted actions, or reflection. It is a fixed
demonstration scenario: seed 7, ego and car #1 in lane 1, car #1 initially 35 m
ahead at a constant 15 m/s, and a shared 60-second deadline for the entire plan.
The original completion checks (including 0.5-second holds) are retained.
Every simulation tick is recorded at 10 FPS, with a two-second final freeze.
The active slot, ordered plan, stable IDs and completion count appear in the video.

The default nearest-side choice takes LEFT in this symmetric starting scenario.
The existing policy reaches BACK and LEFT but collides shortly after the FRONT
handoff. That [failed replay](results/left_or_right/sequence.mp4) and its
[trace](results/left_or_right/episode.json) are retained. RIGHT is the explicitly
selected successful example; it is not a claim of reliable performance for both
sides or across traffic scenarios. The new handoff states need to be included
when training a robust sequential policy.

[Controller checks](results/controller_checks.json) disclose the same left/right
scenario for three existing PPO checkpoints and the old scripted reference.
The default final model and the no-tracking final model succeed on RIGHT; all
three PPO models collide after the LEFT handoff. The best monitored full-guidance
checkpoint times out on RIGHT. The old scripted driver completes no stage in
this scenario. These checks are demonstrations, not a held-out benchmark.

From the repository root in PowerShell, using the existing environment:

```powershell
.\baseline_waypoint\.venv\Scripts\python.exe -B -m unittest task_wrapper.test_wrapper -v
.\baseline_waypoint\.venv\Scripts\python.exe -B -m task_wrapper.demo --side right
.\baseline_waypoint\.venv\Scripts\python.exe -B -m task_wrapper.demo --side left_or_right
.\baseline_waypoint\.venv\Scripts\python.exe -B -m task_wrapper.audit_controllers
```

The recorder verifies continuous road/vehicle identities, per-step and cumulative
reward accounting, and encoded frame counts. Rendering and video encoding use the
repository's installed pygame and imageio/FFmpeg dependencies.
