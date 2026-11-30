# Sequential goals relative to cars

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
