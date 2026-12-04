# Marlav_HighwayEnv: repository documentation

*The repository was called HighwayEnv-Automaton until it was renamed on GitHub in December 2026.*

*Written 2026-12-04 from the git history (33 commits from 2026-09-30 to 2026-12-03, and 5 more on 2026-12-04), each folder's README,
`config.py` files and saved `run.json` / evaluation files. Numbers are copied from those files; where a
number comes from work that was not committed when this was written, it says so.*

**Contents**

1. [What this repository is](#1-what-this-repository-is)
2. [Where we propose to converge: the shared baseline](#2-where-we-propose-to-converge-the-shared-baseline)
3. [Repository map](#3-repository-map)
4. [Timeline](#4-timeline)
5. [How the environment parameters changed](#5-how-the-environment-parameters-changed)
6. [How the reward changed](#6-how-the-reward-changed)
7. [Results by stage](#7-results-by-stage)
8. [Current state (2026-12-04)](#8-current-state-2026-12-04)
9. [Open issues](#9-open-issues)
10. [Glossary](#10-glossary)

---

## 1. What this repository is

The capstone goal is **one driving policy that follows a sequence of tasks given by an automaton (DFA)**,
without resetting between tasks. Tasks are stated relative to other cars ("get behind car A", "pass car A
on the left", "get in front of car A") or as fixed points on the road.

The repository got there in three movements:

1. **Symbolic layer (Sep 30 to Oct 26).** A `highway-env` simulator with a vocabulary of state predicates,
   a task DFA and 15 scripted scenarios with live DFAs. No learning. Now in [`DFA_research/`](../DFA_research/).
2. **Learning single goals (Nov 2 to Nov 22; the reach study ran on to Dec 3).** RL baselines: DQN on the native task, PPO to a fixed
   waypoint, then PPO to a *dynamic waypoint* (a slot that moves with a traffic car). Two lines ran in
   parallel: Henry's multi-car **reach study** and Marcos's **single-car** line.
3. **Learning task sequences (Nov 22 to now).** Marcos's `task_wrapper/` chains goals inside one episode:
   first fixed plans (BACK → SIDE → PASS → FRONT), then six random tasks per episode, then a 20/80 mix of
   static and dynamic goals. On 2026-12-03 Henry proposed this line as the **shared baseline**
   ([`SHARED_BASELINE.md`](../SHARED_BASELINE.md)).

**How the DFA enters today.** It does not yet. The V3 and V4 automata in `DFA_research/` are over driving
primitives (switch lane, accelerate, follow, brake, cruise), while the RL tasks are slot goals (FRONT, BACK,
LEFT, RIGHT, PASS LEFT, PASS RIGHT, STATIC). What carried over is the idea of a task sequence and the
vocabulary of regions around a car. In `task_wrapper/` a random sampler stands in for the automaton: it draws
six tasks per episode, and the policy sees only the current task and its progress through the list. Two next
steps are planned but not started: generating task sequences from a DFA, and conditioning the policy on the
automaton's state (Step 10f in
[`baseline_dynamic_reach/STEP10_PLAN.md`](../baseline_dynamic_reach/STEP10_PLAN.md)).

Contributors: **Marcos Gómez Villafañe** (repository owner; simulator, DFA, baselines, single-car line,
`task_wrapper/`) and **Henry He** (GitHub `fyatto` / `Fyatto-He`; dynamic waypoint, reach study, shared
baseline proposal). The root [`README.md`](../README.md) lists every stage with its folder, status and best
result.

## 2. Where we propose to converge: the shared baseline

The document that states the end point is [`SHARED_BASELINE.md`](../SHARED_BASELINE.md) (PR #5, merged
2026-12-03). Its status line still reads *"Status: proposed by Henry on 2026-12-03, not agreed yet."*: each numbered decision waits for an
*agree* or *change*. In short:

> Use the `task_wrapper/` line on `main` as the single baseline for every Track A and Track B run: its
> environment, task sampling, observation and log files. Run it under the reach study's comparison rules.

### 2.1 The proposed environment

| Part | Proposed setting | Source |
|---|---|---|
| Environment code | `task_wrapper/` (`task_distribution.py`, `mixed_goals.py`) on top of `baseline_dynamic_waypoint/` | Decision 1.2 |
| Task distribution | `task_wrapper/mixed_tasks.json`: uniform draws with replacement over FRONT, BACK, LEFT, RIGHT, PASS LEFT, PASS RIGHT; **STATIC in 20% of draws**; 6 tasks per episode; 20 s per task | Decision 2.1 |
| Traffic | 1 constant-speed car in the centre lane of a 3-lane road, 12–18 m/s; no reset between tasks | Current `run.json`; no decision covers it yet |
| Ego | Starts at 20 m/s in a random lane; target speeds 5–25 m/s in 2.5 m/s steps; 10 decisions per second | Current `run.json`; no decision covers it yet |
| Observation | **88 inputs**: 80 numbers plus an 8-number learned embedding of the current task's ID. STATIC is the 5th entry of the `slot` one-hot | Decisions 3.1, 3.2 |
| Reward | The current reward (section 6.6) | Current runs; no decision covers it yet |
| Python | `task_wrapper/.venv` from `task_wrapper/requirements-training.txt` | Decision 1.3 |

### 2.2 The proposed experiment rules

| # | Rule |
|---|---|
| 1.1 | Work starts on a branch from `main` and returns by PR |
| 1.4 | **5 training seeds per arm** (3 if compute is short), the same seeds in every arm; report paired differences with a 95% interval |
| 1.5 | **One change per comparison**, recorded in `run.json` as `iv`, `iv_value`, `control_run` |
| 1.6 | Monitoring every 250k steps on seeds 10,000–10,099; for checkpoints and curves only |
| 1.7 | **Final test: 300 episodes on a fresh seed range, used once**, logged in the seed registry; the final checkpoint is the headline |
| 1.8 | One plotting script for both tracks: all-six success, per-task success, collision, timeout, mean tasks completed |
| 1.9 | Files per run: `run.json`, `training_episodes.csv`, `task_events.jsonl`, TensorBoard |
| 2.3 | Per-episode feasibility labels on each final test set (adapting `baseline_dynamic_reach/feasibility.py`) |
| 3.3 | Loading pretrained weights: match inputs by name, new columns start at zero, check action probabilities and values are unchanged (`task_wrapper/transfer.py`) |
| 3.4 | Track B's "progress conditioning" ablation = `task_budget` input as is vs zeroed from the start. **Marcos to confirm** |

**What is frozen:** the reach study (`baseline_dynamic_reach/`). Its findings go into the design doc; its
`feasibility.py` and paired-seed statistics (`grid.py`) are reused.
**What comes later (next semester):** real traffic (for example 8 IDM cars) as one change on this baseline.

### 2.3 How far the current runs are from these rules

| Rule | Current practice (`task_wrapper/` runs) |
|---|---|
| 5 paired seeds | 1 seed (7) per run |
| One change per comparison | The 4M mixed run changed three things at once against the random-task run: the static mix (0 → 20%), the learning-rate schedule (3e-5 → 1e-5 became 1e-4 → 3e-5) and gamma (0.99 → 0.995) |
| Fresh test seeds used once | The 3M continuation reused the 4M run's held-out seeds (30,000–30,299 and 31,000–31,099), and the 4M run's range had itself been used on 2026-11-30 (30,000–30,599, see section 8) |
| Seed registry | The mixed-run row is still *"Marcos to fill in"*; section 8 lists the ranges used |
| Feasibility labels | Launch-time pair checks only (72 or 216 cases), no per-episode labels yet |

## 3. Repository map

| Folder / file | Stage | Owner | Status |
|---|---|---|---|
| `DFA_research/` | V1–V4: `main.py` (random actions), `mainV2.py` (53 state predicates), `mainV3.py` with `task_dfa.py`, `live_dfa.py`, `overtake.py` (guarded tasks, 11-state task DFA), `mainV4.py` with `simulator_dashboard.py` (15 scenarios with live DFAs); their READMEs, `TASK_DFA.md/.dot` and tests | Marcos | Finished; moved here from the root on 2026-12-04 |
| `baseline_DQN/` | DQN on native `highway-fast-v0` | Marcos | Finished |
| `baseline_waypoint/` | PPO to a fixed waypoint (`GoalHighwayEnv`) | Marcos | Finished; its `.venv` is shared by older folders |
| `baseline_simple_waypoint/` | One traffic car, four slots | Marcos | Finished; superseded by `single_car.py` |
| `baseline_dynamic_waypoint/` | PPO to a moving slot (`DynamicGoalHighwayEnv`), multi-car then single-car | Henry, then Marcos | **Base environment of every later line** |
| `baseline_dynamic_reach/` | Reach study, Steps 1–10c | Henry | **Frozen** since PR #4 |
| `task_wrapper/` | Task sequences, random tasks, mixed static/dynamic goals | Marcos | **Proposed shared baseline** |
| `SHARED_BASELINE.md` | The convergence proposal | Henry | Merged, decisions pending |
| `TENSORBOARD.md`, `monitor_training.py` | Live TensorBoard for all runs (kept at the root; several folders call them) | Marcos | In use |
| `record_experiment_episodes.py`, `NEW_EXPERIMENT_EPISODES.md` | Episode videos of the DQN and dynamic-waypoint runs (kept at the root; video scripts import it) | Marcos | Kept |
| `archive/` | Unused checkpoints moved out on 2026-11-22, with manifest and restore script | Marcos | Kept |
| `reports/` | `technical_setup_core_experiments/`: technical-setup PDF and its build script. `marlav_reward_analysis/` (MetaDrive reward analysis, a nested clone) | Marcos | PDF in git; reward analysis **not in git** |

## 4. Timeline

| Date | Commit | Who | What changed |
|---|---|---|---|
| 2026-09-30 | `7eed745f` | Marcos | Initial publish: `main.py`, a random-action `highway-v0` simulator |
| 2026-10-03 | `20f92bcb` | Marcos | **V2**: interactive viewer and a 135-entry state-predicate registry |
| 2026-10-04 | `71d7313e` | Marcos | V2 alphabet trimmed to 53 predicates |
| 2026-10-10 | `fdf61906` | Marcos | **V3**: six guarded tasks, an 11-state task DFA, an Overtake tree of four task DFAs, live DFAs for traffic cars |
| (2026-10-26) | in `d511d422` | Marcos | **V4**: 15 scenarios with live DFAs and geometric car predicates (files dated Oct 26, committed Nov 2) |
| 2026-11-02 | `d511d422` | Marcos | **RL baselines**: `baseline_DQN/` and `baseline_waypoint/` (PPO, fixed waypoint) |
| 2026-11-02 | `6e305347` | Henry | **Dynamic waypoint**: goal = FRONT/BACK/LEFT/RIGHT slot of a moving car, with a hold time. PPO 0–2%, scripted driver 76% |
| 2026-11-02 | `08732c5a` | Henry | `slot_error` input and lane/speed shaping: 52–56% success at 1M |
| 2026-11-02 | `888897ac` | Henry | FRONT overtake shaping: FRONT 2–4/15, but collisions 28–36% |
| 2026-11-04 | `8b2c911c` | Marcos | PR #1 merged |
| 2026-11-08 | `af36c9e3` | Henry | **Reach study** starts: one change per arm, B0–B3 |
| 2026-11-09 | `e69f2ae3`, PR #2, #3 | Henry | Diagnosis of BACK/LEFT/RIGHT failures, B3m, B4, first report |
| 2026-11-15 | `f1acc9b3` | Marcos | **Single-car scenario** (one traffic car, ego): `baseline_simple_waypoint/`, `single_car.py`; maneuver runs (69 inputs): 95–96% success on four slots |
| 2026-11-15 | `5fd362ff`, `097ec14a` | both | Merges: single-car work and reach study kept side by side |
| 2026-11-15 | `ddea4058` | Henry | Reach Step 7: training audit, reward scaled 1/50, passing practice P1–P6 |
| (2026-11-16) | in `d8739d8b` | Marcos | Lateral-route single-car run: 80% |
| 2026-11-22 | `d8739d8b` | Marcos | Unused checkpoints archived |
| 2026-11-22 | `4c4b9bc2`, `a973c833` | Henry | Reach Step 8: 363-run recipe grid; adopted recipe O_c1w0t4 at 256 wide |
| 2026-11-23 | `9e846015`, `97c48313`, `b7719fc5` | Henry | Step 8g/9: FRONT-crash diagnosis, consecutive goals break; report and meeting deck |
| 2026-11-30 | `8613da1b` | Marcos | **`task_wrapper/`**: sequences BACK → SIDE → FRONT, then strict PASS LEFT/RIGHT stages |
| 2026-12-01 | `986b919a` | Henry | Step 10 plan from the team meeting |
| 2026-12-03 | `932ff0a2` | Marcos | **Random task sampling** (6 per episode) and **mixed static/dynamic goals** |
| 2026-12-03 | `94c2f89b`, `80d30889`, PR #4 | Henry | Step 10a–10c: fair sampling, feasibility checker, 1 s hold from scratch vs fine-tune |
| 2026-12-03 | `9199e525`, PR #5 | Henry → Marcos | **`SHARED_BASELINE.md`**: convergence proposal; reach study frozen |
| 2026-12-04 | `98fbd1cd` | Marcos | 3M continuation of the mixed run; launcher gains `-Resume`; this documentation |
| 2026-12-04 | `6865109b`, `a1fbda0b`, then one more | Marcos | V1–V4 moved into `DFA_research/`; root `README.md` becomes the progress index; pushed to `main`. The next commit applies fact-check and review fixes to the docs and deck |

```text
Sep 30 ─ V1 simulator
Oct 03 ─ V2 predicates ── Oct 10 ─ V3 task DFA ── Oct 26 ─ V4 scenarios
Nov 02 ─ DQN, static waypoint PPO, dynamic waypoint (multi-car)
Nov 08 ─────────── reach study (Henry, multi-car) ─────────────────── Dec 03 frozen
Nov 15 ─── single-car line (Marcos) ── Nov 22/30 ── task_wrapper: sequences → random → mixed
Dec 03 ─ SHARED_BASELINE.md: converge on task_wrapper + reach-study rules
```

## 5. How the environment parameters changed

All stages use Farama `highway-env` 1.12.1 (`highway-v0`, or `highway-fast-v0` for DQN), a straight road,
and the five discrete meta-actions `LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER`. `FASTER`/`SLOWER` move the
target speed one step on the grid **from the current speed**, so the grid spacing also limits braking.

### 5.1 Road, traffic and timing

| Stage | Lanes | Traffic cars | Traffic speed | Sim / policy Hz | Episode limit |
|---|---:|---:|---|---|---|
| V1 simulator | 3 | 10 | highway-env default | 15 / 5 | 120 s |
| V2 | 4 | 20 (density 0.7) | default | 15 / 5 | 120 s |
| V3 | 4 | 20 (density 0.7) | 18–32 m/s, randomized | 60 / 30 (labels 5 Hz) | 120 s |
| V4 | 3 | scripted cars per scene | scripted | 30 / 30 | 60 s |
| DQN quickstart | 3 | `highway-fast-v0` defaults | native | native | native (30 s) |
| DQN slow-traffic | 3 | 20 | 15–20 m/s, lead 35 m ahead | 5 / 1 | 30 s |
| Static waypoint | 3 | 8 (density 0.7), IDM + MOBIL | 12–17 m/s, lead 12 m/s 35 m ahead | 10 / 10 | 18 s |
| Dynamic waypoint (multi-car) | 3 | 8, IDM + MOBIL; anchor lane changes off | 12–17 m/s | 10 / 10 | 25 s |
| Reach study | 3 | 8, as above | 12–17 m/s | 10 / 10 | 25 s |
| Simple waypoint | 3 | **1**, constant speed | 15 m/s (randomized run: 12–18) | 10 / 10 | 15 s |
| Single-car (flexible) | 3 | 1, constant speed, random lane | 12–18 m/s | 10 / 10 | 30 s |
| Task sequences | 3 | 1, constant speed | 12–18 m/s | 10 / 10 | 60 s per plan |
| Random tasks / mixed (current) | 3 | 1, constant speed, **centre lane** | 12–18 m/s | 10 / 10 | **20 s per task**, 6 tasks (120.1 s cap) |

### 5.2 Ego, goal and success test

| Stage | Ego target speeds | Goal | Success test | Hold |
|---|---|---|---|---|
| Static waypoint | 15, 20, 25 m/s; starts at 20 | Fixed point 110–170 m ahead, random lane | Ego centre within **2.5 m** of the point | — |
| Dynamic waypoint (Nov 2) | **10–25 m/s, 2.5 m/s steps** | Slot of an anchor car 30–120 m ahead: FRONT **35 m** ahead, BACK 15 m behind, LEFT/RIGHT beside | Box **±3 m** along × **±1.5 m** across | 1, 3 or 5 s |
| Dynamic waypoint (later default) | same | FRONT offset **20 m** | same | 1 s |
| Reach study | same | FRONT 35 m; Step 10a adds slot-first sampling (off by default) | ±3 m × ±1.5 m | **one decision** ("reach"); 1.0 s in Step 10c |
| Simple waypoint | 10–25, 2.5 steps | Anchor 30–40 m ahead, FRONT 20 m | ±3 m × ±1.5 m, speed within 0.5 m/s | 1.0 s |
| Single-car (flexible) | same | same | **±5 m × ±1.8 m**, speed within **2 m/s** | **0.5 s**, 0.3 s exit grace |
| Task sequences | same | BACK → LEFT/RIGHT → PASS → FRONT of car #1 | PASS: **15 m lead** in the chosen side lane; leaving that lane early = route violation | 0.5 s (slots), 0.1 s (PASS) |
| Random tasks | **5–25 m/s** (to fall back behind a 12 m/s car in time) | 6 uniform draws from FRONT, BACK, LEFT, RIGHT, PASS L/R | PASS completes at a 15–25 m lead | as above |
| Mixed (current) | 5–25 m/s | + **STATIC** in 20% of draws: fixed point 60–90 m ahead, random lane | STATIC: drive through a ±5 m × ±1.8 m box, no speed or hold | none for STATIC |

### 5.3 Observation

| Stage | Inputs | What was added |
|---|---:|---|
| Static waypoint | 41 | `vehicles` 7×5 (ego + 6 nearest, relative, normalized) + `achieved_goal`, `desired_goal`, `goal_delta` |
| Dynamic waypoint | 50 | + `anchor` (4), `slot` one-hot (4), `hold_progress` (1) |
| + `slot_error` | **53** | Slot error along/across the lane and speed mismatch at a local scale (the ±3 m box was ±0.015 of `goal_delta`) |
| Committed lanes | 57 | + `requested_lane` (3), `lane_change_in_progress` (1) |
| `lane_goal_v2` (experiment) | 54 | Lane IDs and lane differences instead of `slot`, `slot_error`; reverted |
| Maneuver guidance | 69 | The 53 legacy inputs + 16 `navigation` numbers (route errors, preferred speed, collision risk) |
| Task sequences | 73 → 76 | + 4-entry stage one-hot (73); + PASS stage entry and 2 passing-side entries (76) |
| Random tasks | 86 | Current-task 8-d learned embedding, `task_budget` (fraction done, time left) |
| **Mixed (current)** | **88** | STATIC as 5th `slot` entry, 6th `task_progress` entry |

Every widening copies the old actor/critic columns by input name, starts new columns at zero (73 → 76 copied the
stage columns by meaning) and checks that
action probabilities and values are unchanged before training (`transfer.py`).

### 5.4 PPO settings

| Stage | Network | Learning rate | Rollout | Batch / epochs | γ | Clip / KL |
|---|---|---|---|---|---|---|
| Static waypoint | 64-64 | 3e-4 | 4 × 256 | 256 / 5 | 0.99 | 0.2 / — |
| Dynamic waypoint, multi-car (Nov 2–4) | 64-64 | 3e-4 | 3 × 256 | 256 / 5 | 0.99 | 0.2 / — |
| Dynamic waypoint, FRONT 20 m runs (from Nov 12) | 256-256 | 1e-4 | 4 × 256 | 256 / 5 | 0.99 | 0.2 / — |
| Reach study (adopted) | 256-256 | 3e-4 | 3 × 256 | 256 / 5 | 0.99 | 0.2 / — |
| Single-car maneuver | 256-256, dropout 0.05 | 1e-4 | 4 × 250 | 250 / 5 | 0.99 | 0.2 / — |
| PASS sequences and random tasks ("conservative") | 256-256 | 3e-5 → 1e-5 linear | 4 × 1000 | 500 / 3 | 0.99 | 0.1 / 0.01 |
| **Mixed (current)** | 256-256 + 8-d task embedding | 1e-4 → 3e-5 (continuation 3e-5 → 1e-5) | 4 × 1000 | 500 / 3 | **0.995** | 0.1 / 0.01 |

The first sequence run (`ppo_sequence_overtake_seed7_1m`) still used the single-car settings (constant
lr 1e-4, batch 250, 5 epochs, clip 0.2, dropout 0.05).

DQN (quickstart): `[256, 256]` MLP, lr 5e-4, buffer 15,000, batch 32, target update every 50 steps,
20,000 steps; γ 0.8 in the official recipe, 0.9 and 0.95 in the later 200k-step runs.

## 6. How the reward changed

All waypoint rewards replace highway-env's native driving reward. Per-step amounts are per 0.1 s decision
unless stated.

### 6.1 Native highway-env reward (DQN, Nov 2)

Speed reward (0.4, scaled over 20–30 m/s), right-lane reward (0.1), collision −1, normalized to [0, 1].
Unchanged from highway-env.

### 6.2 Static waypoint (Nov 2)

```text
r = 50·success − 50·collision + 0.1·(d_prev − d) − 0.05
```

`d` is the Euclidean distance to the goal. Progress is a difference, so it telescopes.

### 6.3 Dynamic waypoint, multi-car (Nov 2–4)

```text
r = 50·success − 50·collision + 0.1·(d_prev − d) − 0.05 + 0.2·in_slot
    + w_lane·(lat_err_prev − lat_err)
    + w_speed·(speed_err_prev − speed_err)
    + w_overtake·(lead − lead_prev)          # FRONT only
```

- `in_slot` pays 0.2 per decision inside the box (2 points per second of holding).
- `lane` and `speed_match` were added after PPO never moved into a LEFT/RIGHT lane; `speed_err` fades in
  over the last 30 m.
- `overtake` (FRONT only, weight 0.3) pays per metre of lead over the anchor, capped at the slot offset. It
  also paid for closing in on the anchor in its own lane, which explains about half of the FRONT crashes (5 of 11
  in the traced run); overall crashes rose to 28–36%.
- The current default sets `lane`, `speed_match`, `overtake` to 0. Named profiles keep the variants:
  `guided` (1.0 / 0.1 / 0.5), `guided_approach`, `timeout25`, `timeout10`.

### 6.4 Reach study (Nov 8 to Dec 3)

Built one term at a time, each arm a parent plus one change:

| Arm | Reward | Outcome |
|---|---|---|
| B0 | 50·success | 55%, crashes 44%; FRONT reached once (one seed of three) |
| B1 | + crash −50, from scratch | **Collapse**: 1% success, 98% timeouts (giving up is optimal) |
| B2 | B1 from B0's policy | No collapse; crashes 16% only by abandoning FRONT |
| B3 | + potential-based progress 0.1·(0.99Φ′ − Φ), Φ = −distance | 56%; FRONT still 0 |
| B4 | crash −150 | Crashes unchanged; the critic prices them, the policy does not brake |
| B5 | everything × 0.02 (goal = +1) | Fixes gradient-clip throttling; same outcomes |

**Adopted recipe (O_c1w0t4, 256 wide, 6M)**, rounds 2 and 3:

```text
r_t = 0.02 · ( 50·[reached] − 50·[crash] − 0.2 )
```

Round 1 is success only (`0.02 · 50·[reached]`) on blocked "practice" episodes. Reaching = +1, crash = −1,
each decision −0.004. Progress shaping, hold bonus and the inherited progress term are off.

### 6.5 Single-car line (Nov 15–22)

- `timeout25`, `timeout10`: −25 or −10 once on timeout.
- **`maneuver10`** (69-input runs), the reward the task wrapper inherits:

```text
r = 50·success − 50·collision − 10·timeout − 0.05 + 0.2·in_slot
    + 0.1·(d_prev − d)
    + 0.5·(route_cost_prev − route_cost)
    − 0.05·tracking_error

route_cost     = |longitudinal error| + 2·|navigation lateral error| + |preferred_speed − ego_speed|
preferred_speed = clip(anchor_speed + clip(0.25·longitudinal, ±5), min speed, max speed)
tracking_error = 0.4·min(1, |lat|/8) + 0.25·min(1, |long|/60) + 0.25·min(1, |speed err|/10)
                 + 0.1·collision_risk            # 1 − TTC/5 s when closing on the anchor
```

  For FRONT, the lateral target is the passing lane until ego leads the anchor by 10 m, then blends to the
  goal lane by 20 m.
- `maneuver_side10`: tracking weight 0, plus **+10 once** when ego first reaches the anchor's side on a
  FRONT task.
- `maneuver_lateral_side10`: route cost keeps only the lateral part, with the goal lane as target.

### 6.6 Task wrapper: the current reward (Nov 22 to now)

The `maneuver10` weights are kept for every task. What changed is the episode around them:

```text
r = 50·[task completed] − 50·[collision] − 10·[task timeout] − 50·[PASS route violation]
    − 0.05 + 0.2·[in valid slot]
    + 0.1·(d_prev − d) + 0.5·(route_cost_prev − route_cost) − 0.05·tracking_error
```

- Every completed task earns +50, so an all-six episode earns six bonuses.
- A task timeout (20 s) ends the whole episode and charges −10 once.
- Leaving the chosen side lane before a PASS completes ends the episode at −50 (a route violation, counted
  apart from collisions).
- Progress potentials and hold counters are **rebased at each handoff**, so switching goals earns nothing.
- STATIC goals use the same terms; they complete in one decision inside the box.

### 6.7 Reward summary

| Stage | Success | Crash | Timeout | Time / decision | Dense terms |
|---|---:|---:|---:|---:|---|
| Static waypoint | +50 | −50 | 0 | −0.05 | 0.1·progress |
| Dynamic waypoint | +50 | −50 | 0 | −0.05 | progress, +0.2 hold, optional lane / speed / overtake |
| Reach study, adopted | +1 | −1 | 0 | −0.004 | none |
| Single-car `maneuver10` | +50 | −50 | −10 | −0.05 | progress, hold, 0.5·route, −0.05·tracking |
| Task wrapper (current) | +50 per task | −50 | −10 | −0.05 | same, rebased per task; −50 route violation |

Two lessons recur. A crash cost from fresh weights makes giving up optimal (reach B1, P1–P3); success-first
training avoids it. And shaping alone did not teach FRONT: passing came from practice episodes (reach
study) or from route guidance with a staged lateral target (single-car line).

## 7. Results by stage

### 7.1 Before learning (V1–V4)

V4's 15 scenes all accept under `mainV4.py --verify`: overtakes, cancelled-then-completed passes, merges,
work-zone detours, two-waypoint routes. These are scripted controllers with live DFA monitors, not policies.

### 7.2 DQN and static waypoint

| Run | Result |
|---|---|
| DQN quickstart, 5 seeds × 20k steps | 62.8% survive 30 s (46–80%), random 8% |
| Static waypoint PPO, original traffic | 94% success, random 34% |
| Static waypoint PPO, slower traffic | 80% success, 20% collisions; random 22% / 78% |

### 7.3 Dynamic waypoint, multi-car (Nov 2–4)

| Change | Success |
|---|---|
| Plain reward, 300k | 0–2% (scripted driver 76%) |
| 1M, plain | 2% |
| + `slot_error` | 8–12% |
| + lane/speed shaping | 52–56%; FRONT 0/15 |
| + overtake shaping | FRONT 2–4/15; collisions 28–36% |

### 7.4 Reach study (Nov 8 to Dec 3)

- **Adopted recipe** (500 fresh episodes, 8 seeds): score +0.791, reached 89.5%, crash 10.4%; scripted
  driver +0.758 (78.2%, 2.4%). Level with the scripted driver (p 0.16).
- **Consecutive goals (Step 9):** later goals score about 0.4 lower than the first. The policy passes
  through a slot at 25 m/s and crashes right after the switch.
- **Step 10c (1 s hold):** fine-tune 89.3%, scratch 85.5% (inconclusive, p 0.41). 97% of chained goals are
  feasible, so the chain failure is the policy's.

### 7.5 Single-car line (Nov 15–22)

| Run | Success | Collisions | FRONT |
|---|---:|---:|---|
| Simple waypoint, randomized (200k) | 10% → 27% | 25% → 6% | 0 |
| Flexible hold (30 s, ±5 m, 0.5 s) | 26% → 60% | 26% → 6% | 0 |
| Committed lanes, 57 inputs | 46% → 55% | 7% | 0 |
| `maneuver10`, 69 inputs, 2M | **95%** | 0% | 14/18 |
| `maneuver_side10`, 1.5M | **96%** | 4% | 14/18 |
| `maneuver_lateral_side10`, 1M | 80% | 2% | 0/18 |

### 7.6 Task wrapper (Nov 22 to Dec 4)

| Run | Task | Result |
|---|---|---|
| `ppo_sequence_overtake_seed7_1m` | BACK → LEFT/RIGHT → FRONT | 61% (independent), best checkpoint 78% |
| `ppo_pass_stable_seed7_1m` | + strict PASS stage | 100% on the 100 monitoring cases (checkpoint selection, not a final test) |
| `ppo_pass_simple_scratch_seed7_1m_20261130` | Same plan, from scratch | 51% |
| `ppo_pass_simple_continue_seed7_2m` | Continue 2M | 100%; 600/600 on the original plan; **66/600** on random tasks (weights not retrained) |
| `ppo_random6_scratch_seed7_4m` | 6 random tasks, from scratch | **14.7%** all-six (300 eps, 20,000–20,299); per task FRONT 72%, BACK 38%, LEFT 93%, RIGHT 51%, PASS L 87%, PASS R 98% |
| `ppo_mixed_static20_dynamic80_seed7_4m` | 20/80 mixed, 4M steps fine-tuned from the random-task run's monitoring-selected 3.528M checkpoint | **49.3%** all-six (mixed), 31% static-only, 58% dynamic-only |
| `ppo_mixed_static20_dynamic80_continue_seed7_3m` | Continue 3M | **54.7%** mixed, 40% static-only, 58% dynamic-only |

Test sets: the mixed runs' "mixed" figure is 300 episodes on seeds 30,000–30,299 with STATIC in 20% of draws.
*Static-only* is 100 episodes whose six tasks are all STATIC, and *dynamic-only* 100 episodes with no STATIC
task, both on seeds 31,000–31,099. The 3M continuation reused all three sets from its 4M source.

In the latest run's mixed test, episodes fail mostly by collision (41%), not timeout (4.3%). Success per
attempted task (source: `task_wrapper/results/ppo_mixed_static20_dynamic80_continue_seed7_3m/holdout_mixed.json`):

| FRONT | BACK | LEFT | RIGHT | PASS LEFT | PASS RIGHT | STATIC | All dynamic |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 97.3% | 93.9% | **69.5%** | 89.7% | 96.9% | 91.9% | 94.2% | 89.9% |

LEFT is the weakest task: 30.5% of its attempts end in a collision. In the static-only test, a STATIC task
succeeds 85.3% of the time (12.5% of attempts crash), and six in a row gives 0.853⁶ ≈ 0.39, close to the 40%
measured; static-only episodes also end in a collision 51% of the time.

## 8. Current state (2026-12-04)

- **Branch:** `main`. This documentation, `-Resume` support in `launch_mixed_training.ps1` and `train.py`,
  and the models and results of the last four `task_wrapper` runs (276 model files: 138 checkpoints with JSON sidecars, about 301 MB) were pushed
  to `main` on 2026-12-04 as a fast-forward of `docs/repo-timeline`, without a separate PR.
- **Lifetime of the latest model:** 10.528M steps (3.528M random-task + 4M mixed + 3M continuation).
- **Seed ranges used by `task_wrapper` tests** (for the registry in `SHARED_BASELINE.md`):

| Seeds | Use | Runs |
|---|---|---|
| 10,000–10,099 | Monitoring | All `task_wrapper` runs |
| 20,000–20,099 | Held-out sets of the first sequence runs | `ppo_sequence_overtake_seed7_1m`, `ppo_pass_stable_seed7_1m` |
| 20,000–20,599 | Fixed-plan test, 600 episodes | `ppo_pass_simple_continue_seed7_2m` (2026-11-30) |
| 30,000–30,599 | Random-task test of the fixed-plan model, 600 episodes (the 66/600) | `ppo_pass_simple_continue_seed7_2m` (2026-11-30) |
| 20,000–20,299 | Random-task final vs monitoring-selected | `ppo_random6_scratch_seed7_4m` (2026-12-03) |
| 30,000–30,299 | Mixed held-out, 300 episodes | 4M mixed run and its 3M continuation |
| 31,000–31,099 | Static-only and dynamic-only held-out, 100 each | Both mixed runs (the same range for both sets) |

## 9. Open issues

1. **Shared baseline decisions** are proposed, not agreed. Decision 3.4 waits on Marcos.
2. **Remote URL.** The repository was renamed to `mgvillafane/Marlav_HighwayEnv`, the name decision 1.1
   uses. Checkouts made before the rename still point at `mgvillafane/HighwayEnv-Automaton-`; GitHub
   redirects them, and `git remote set-url origin https://github.com/mgvillafane/Marlav_HighwayEnv.git`
   updates one.
3. **Two old failing tests** in `baseline_dynamic_waypoint/test_environment.py`
   (`test_scripted_driver_can_hold_every_slot_for_five_seconds`, `test_shaping_terms_telescope_and_sum_to_the_reward`).
4. **Collisions dominate failures** in the mixed runs (41% of episodes). LEFT is the weakest task in the latest
   run (69.5% per attempt, 30.5% of attempts crash); BACK was the weakest in the random-task run (38%).
5. **Single seed** for every `task_wrapper` run; no paired comparison yet.
6. **Traffic** is one car; 8-car traffic is planned for next semester.
7. **The DFA is not yet an input.** `task_progress` and `task_budget` describe position in the task list;
   conditioning on an automaton state (Step 10f) is a design item.

## 10. Glossary

| Term | Meaning |
|---|---|
| Anchor / target car | The traffic car a dynamic goal is attached to; its lane changes are switched off |
| Slot | FRONT, BACK, LEFT or RIGHT of the anchor; recomputed every step in the anchor's lane frame |
| STATIC | A fixed world point 60–90 m ahead, completed by driving through it |
| PASS LEFT / RIGHT | Overtake the anchor on that side, reaching a 15 m lead without leaving the side lane |
| Reach vs hold | Reach = one decision in the box; hold = stay in it for a set time |
| All-six success | Completing all six drawn tasks of an episode |
| Scripted driver | `baseline_dynamic_waypoint/scripted.py`, a rule-based reference that reads the true state |
| Arm | One training configuration in a comparison |
| Monitoring seeds | 10,000–10,099; used to pick checkpoints, never a final result |
| Track A / Track B | The two work tracks of the team's task-split plan; Track A is the `task_wrapper/` line, Track B runs the cross-checks and ablations on it |
| Held-out / final test | Episodes on a seed range not used for training or checkpoint selection |
| Static-only / dynamic-only | Test episodes whose six tasks are all STATIC, or none STATIC |
| Lifetime steps | Training steps of a model counted across every run it was trained in |
| Monitoring-selected checkpoint | The checkpoint that scored best on the monitoring seeds; `*_best.zip` |
| Handoff, rebased | The switch from one task to the next in an episode; progress terms restart from the new goal there, so switching earns nothing by itself |
| Score (reach study) | Reached rate minus crash rate on a test set |
| B0–B5, P1–P6, O_c1w0t4 | Reach-study arm names: B = reward arms, P = passing-practice arms. Step 8 recipes read order_crash/progress/time: O_c1w0t4 = original training order (P4 → P5 → P6), crash cost 1, no progress shaping, time cost 0.004 per decision; N = no practice. See `baseline_dynamic_reach/EXPERIMENT_NOTES.md` |
| Step 7–10f | Numbered steps of the reach study's plan; Step 10f is conditioning on progress or a DFA state |
| IDM / MOBIL | highway-env's longitudinal (Intelligent Driver Model) and lane-change models for traffic cars |
