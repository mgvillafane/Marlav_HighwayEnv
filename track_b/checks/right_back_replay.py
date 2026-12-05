"""BACK right after RIGHT: replay a run's test episodes to the switch, then compare the policy with plain braking.

    python -B track_b/checks/right_back_replay.py trackb_b2_r2_seed207

For the first 6 test episodes (seeds 41,000+) in which BACK follows RIGHT, the episode is replayed with the
deterministic policy up to the switch; from there a copy continues with the policy, one with SLOWER only and one
with IDLE only, for 4 s. Prints where ego is at the switch and what each continuation does. Read-only.
"""
import copy, json, sys
from pathlib import Path
from stable_baselines3 import PPO
from task_wrapper.experiment import make_sequence_env

ROOT = Path(__file__).resolve().parent.parent.parent
NAMES = {0: "LEFT", 1: "IDLE", 2: "RIGHT", 3: "FASTER", 4: "SLOWER"}
run = sys.argv[1]
cfg = json.loads((ROOT / f"task_wrapper/results/{run}/run.json").read_text())["environment"]
model = PPO.load(ROOT / f"task_wrapper/models/{run}.zip", device="cpu")
rows = json.loads((ROOT / f"task_wrapper/results/{run}/test_41000_task_attempts.json").read_text())
task = lambda a: "static" if a["goal_type"] == "static" else a["slot"]
seeds = sorted({a["seed"] for i, a in enumerate(rows) if task(a) == "back" and a["task_index"] > 0
                and task(rows[i-1]) == "right" and rows[i-1]["seed"] == a["seed"]})[:6]
env = make_sequence_env(cfg)

def rollout(e, obs, actions_fn, seconds=4.0):
    for t in range(int(seconds * 10)):
        a = actions_fn(obs)
        obs, r, term, trunc, info = e.step(a)
        if info["is_collision"]:
            return f"collision at {0.1*(t+1):.1f} s"
        if term or trunc:
            return f"ended ({info.get('termination_reason')}) at {0.1*(t+1):.1f} s"
        if info.get("task_sampled"):
            return f"BACK completed at {0.1*(t+1):.1f} s"
    return "no collision in 4 s"

for seed in seeds:
    obs, info = env.reset(seed=seed)
    prev = None
    while True:
        a = int(model.predict(obs, deterministic=True)[0])
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            print(seed, "episode ended before the switch"); break
        if info.get("task_sampled") and info["task_kind"] == "back" and info["completed_task"]["slot"] == "right":
            b, ego = env.base, env.base.highway.vehicle
            lane = b.highway.road.network.get_lane(b.anchor.lane_index)
            dx = lane.local_coordinates(ego.position)[0] - lane.local_coordinates(b.anchor.position)[0]
            state = (f"ego lane {ego.lane_index[2]} (target {ego.target_lane_index[2]}), car lane {b.anchor.lane_index[2]}, "
                     f"ego ahead of car by {dx:+.1f} m, ego {ego.speed:.1f} m/s, car {b.anchor.speed:.1f} m/s, heading {ego.heading:+.3f}")
            policy_actions = []
            def pol(o):
                act = int(model.predict(o, deterministic=True)[0]); policy_actions.append(NAMES[act]); return act
            outcomes = {"policy": rollout(copy.deepcopy(env), obs, pol)}
            for name, act in (("SLOWER", 4), ("IDLE", 1)):
                outcomes[name] = rollout(copy.deepcopy(env), obs, lambda o, act=act: act)
            print(seed, state); print("   ", outcomes, "policy's first actions:", policy_actions[:6]); break
