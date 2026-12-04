# DFA research (Phase 1: symbolic layer, Sep 30 – Oct 26, 2026)

This folder holds the four simulator versions that came before the reinforcement-learning baselines. They build
the symbolic side of the project: a state alphabet over `highway-v0`, guarded driving tasks, and task automata
(DFAs) over driving primitives (switch lane, accelerate, follow, brake, cruise). No policy is trained here.
What carried into the RL work is the idea of a task sequence and the vocabulary of regions around a car; the
RL tasks themselves are slot goals (FRONT, BACK, LEFT, RIGHT, PASS, STATIC).

**Result:** `mainV4.py --verify` accepts all 15 scenarios, and the V2–V4 test suites (63 tests) pass from this
folder.

The scripts import one another by file name (`import mainV2 as v2`, `from task_dfa import TaskDFA`), so they must
stay together in this folder and be run from it.

## Versions

| Version | Date | Entry point | What it adds | Docs |
|---|---|---|---|---|
| V1 | 2026-09-30 | `main.py` | Random-action `highway-v0` simulator with one ego car | [README_V1.md](README_V1.md) |
| V2 | 2026-10-03 – 10-04 | `mainV2.py` | Interactive viewer that labels the full state with 53 predicates | [README_V2.md](README_V2.md) |
| V3 | 2026-10-10 | `mainV3.py` | Six guarded tasks, an 11-state task DFA, an Overtake tree of four task DFAs, live DFAs for three traffic cars | [README_V3.md](README_V3.md), [TASK_DFA.md](TASK_DFA.md) |
| V4 | 2026-10-26 (committed 11-02) | `mainV4.py` | Fifteen scenarios, each checked by a live DFA over geometric car predicates | [README_V4.md](README_V4.md) |

## Files

| File | Used by | Role |
|---|---|---|
| `main.py` | V1 | Random-action loop |
| `mainV2.py` | V2, V3, V4 | Simulator setup, the 53 state predicates, geometry, role binding, camera |
| `mainV3.py` | V3 | Task layer and Pygame controls |
| `task_dfa.py` | V3 | The 11-state task DFA (`TaskDFA`, `transition`, `ALPHABET`) |
| `live_dfa.py` | V3 | Infers traffic cars' modes and drives their DFAs |
| `overtake.py` | V3 | Overtake controller built from four task DFAs |
| `task_examples.py` | V3 | Deterministic overtake and brake demos that issue only guarded tasks |
| `simulator_dashboard.py` | V3, V4 | Dashboard showing each car's enabled DFA transitions; shared colors |
| `mainV4.py` | V4 | The fifteen scenarios and their verifier |
| `TASK_DFA.md`, `TASK_DFA.dot` | V3 | The DFA explained, and its full graph in DOT |
| `PROMPT_MAINV3.md` | V3 | The coding-agent prompt V3 was built from |
| `test_mainV2.py`, `test_mainV3.py`, `test_mainV4.py` | V2–V4 | Regression tests (real highway-env dynamics, dummy SDL for the UI) |
| `requirements.txt` | V1–V4 | highway-env, gymnasium, pygame, numpy |

## Run

From the repository root, using the virtual environment at `.venv` (create it once if it does not exist):

```powershell
cd DFA_research
py -m venv ..\.venv
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe mainV4.py
```

Tests:

```powershell
..\.venv\Scripts\python.exe -B -m unittest test_mainV2 test_mainV3 test_mainV4
```

## Where it led

The region vocabulary and the task-sequence idea carried into the RL work: `baseline_dynamic_waypoint/`
(goal = a slot of a moving car), then `task_wrapper/`, which feeds the current task of a sequence to one
policy. The automaton itself is not yet an input to that policy. See the
[repository README](../README.md) for the full progress table and
[docs/REPO_DOCUMENTATION.md](../docs/REPO_DOCUMENTATION.md) for the timeline.
