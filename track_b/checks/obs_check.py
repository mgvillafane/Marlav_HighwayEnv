"""Read-only check of Marcos's 88-input observation (nothing is saved to the repo or the model).

collect: rollouts of his latest model (stochastic actions, as in training) on his monitoring seeds 10,000+;
         every observation is saved to an .npz in the scratchpad.
analyse: per input: constant or not, range; exact duplicates; how well each input is predicted linearly from
         the others (R^2), greedy removal of inputs with R^2 > 0.999; effective rank; and which blocks the
         model relies on (shuffle one block across states, measure the change in action and value).
"""
from copy import deepcopy
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch

RUN = "ppo_mixed_static20_dynamic80_continue_seed7_3m"
ROOT = Path(".")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("obs.npz")


def config():
    return json.loads((ROOT / f"task_wrapper/results/{RUN}/run.json").read_text())["environment"]


def rollout(seeds):
    from stable_baselines3 import PPO
    from task_wrapper.experiment import make_sequence_env
    torch.set_num_threads(1)
    torch.manual_seed(seeds[0])
    env = make_sequence_env(deepcopy(config()))
    model = PPO.load(ROOT / f"task_wrapper/models/{RUN}.zip", device="cpu")
    rows = {k: [] for k in env.observation_space.spaces}
    rows.update(episode=[], step=[])
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        step = 0
        while True:
            for k in env.observation_space.spaces:
                rows[k].append(np.asarray(obs[k]).copy())
            rows["episode"].append(seed)
            rows["step"].append(step)
            action, _ = model.predict(obs, deterministic=False)
            obs, _, terminated, truncated, _ = env.step(int(action))
            step += 1
            if terminated or truncated:
                break
    env.close()
    return {k: np.stack(v) if k not in ("episode", "step") else np.array(v) for k, v in rows.items()}


def collect(episodes=200, workers=16):
    seeds = list(range(10_000, 10_000 + episodes))
    with Pool(workers) as pool:
        parts = pool.map(rollout, [seeds[i::workers] for i in range(workers)])
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(OUT, **data)
    print({k: v.shape for k, v in data.items()})


NAV = ("anchor_lane_minus_ego_lane", "goal_lane_minus_ego_lane", "requested_lane_minus_ego_lane",
       "requested_lane_lateral_error", "anchor_gap", "anchor_minus_ego_speed", "slot_longitudinal_error",
       "navigation_lateral_error", "preferred_minus_ego_speed", "preferred_speed", "front_merge_fraction",
       "front_pass_fraction", "front_merge_clearance", "left_lane_available", "right_lane_available",
       "collision_risk")
NAMES = {
    "vehicles": [f"car{r}_{f}" for r in range(7) for f in ("presence", "x", "y", "vx", "vy")],
    "anchor": ["anchor_x", "anchor_y", "anchor_vx", "anchor_vy"],
    "slot": ["slot_front", "slot_back", "slot_left", "slot_right", "slot_static"],
    "hold_progress": ["hold_progress"],
    "slot_error": ["slot_err_long", "slot_err_lat", "slot_err_speed"],
    "desired_goal": ["desired_x", "desired_y"],
    "achieved_goal": ["achieved_x", "achieved_y"],
    "goal_delta": ["goal_delta_x", "goal_delta_y"],
    "navigation": [f"nav_{n}" for n in NAV],
    "task_progress": [f"task_progress_{i}" for i in range(6)],
    "passing_route": ["route_left", "route_right"],
    "task_budget": ["budget_tasks_done", "budget_time_left"],
}


def load():
    data = dict(np.load(OUT))
    keys = [k for k in NAMES]
    cols, names, block = [], [], []
    for k in keys:
        x = data[k].reshape(len(data[k]), -1).astype(np.float64)
        cols.append(x)
        names += NAMES[k]
        block += [k] * x.shape[1]
    return data, np.concatenate(cols, 1), names, block


def embedding(tokens):
    from stable_baselines3 import PPO
    model = PPO.load(ROOT / f"task_wrapper/models/{RUN}.zip", device="cpu")
    with torch.no_grad():
        return model.policy.features_extractor.extractors["active_task_token"](
            torch.as_tensor(tokens)).numpy().astype(np.float64), model


def r2_on_others(X, j, cols):
    others = [c for c in cols if c != j]
    A = np.column_stack([X[:, others], np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
    resid = X[:, j] - A @ coef
    return 1 - resid.var() / X[:, j].var(), dict(zip(others, coef[:-1]))


def analyse():
    data, X, names, block = load()
    emb, model = embedding(data["active_task_token"])
    X = np.concatenate([X, emb], 1)
    names += [f"embed_{i}" for i in range(emb.shape[1])]
    block += ["token_embedding"] * emb.shape[1]
    n, d = X.shape
    out = {"states": int(n), "episodes": int(len(np.unique(data["episode"]))), "inputs": int(d)}

    sd = X.std(0)
    constant = [i for i in range(d) if sd[i] < 1e-9]
    out["constant"] = {names[i]: float(X[0, i]) for i in constant}
    out["ranges"] = {names[i]: [float(X[:, i].min()), float(X[:, i].max())] for i in range(d)}
    out["saturated_share"] = {names[i]: float(np.mean(np.abs(X[:, i]) >= 0.999)) for i in range(d)
                              if np.mean(np.abs(X[:, i]) >= 0.999) > 0.25 and i not in constant}
    live = [i for i in range(d) if i not in constant]

    # Exact duplicates up to scale and offset.
    C = np.corrcoef(X[:, live].T)
    dup = []
    for a in range(len(live)):
        for b in range(a + 1, len(live)):
            if abs(C[a, b]) > 0.999:
                dup.append([names[live[a]], names[live[b]], round(float(C[a, b]), 5)])
    out["near_duplicate_pairs"] = dup

    # Greedy removal: drop the input best explained by the rest while R^2 > 0.999.
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    keep = list(live)
    removed = []
    while True:
        best = None
        for j in keep:
            r2, coef = r2_on_others(Z, j, keep)
            if best is None or r2 > best[0]:
                best = (r2, j, coef)
        if best[0] < 0.999:
            break
        r2, j, coef = best
        top = sorted(coef.items(), key=lambda kv: -abs(kv[1]))[:3]
        removed.append({"input": names[j], "r2": round(float(r2), 6),
                        "explained_by": [names[c] for c, w in top if abs(w) > 0.05]})
        keep.remove(j)
    out["greedy_removed_r2_gt_0.999"] = removed
    out["left_after_removal"] = len(keep)
    s = np.linalg.svd(Z[:, live], compute_uv=False)
    out["effective_rank_1e-6"] = int((s > s[0] * 1e-6).sum())
    out["dims_for_99pct_variance"] = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), 0.99) + 1)
    # Per-block summary: inputs, constant, removed as redundant.
    removed_names = {r["input"] for r in removed}
    summary = {}
    for b in dict.fromkeys(block):
        idx = [i for i in range(d) if block[i] == b]
        summary[b] = {"inputs": len(idx), "constant": sum(i in constant for i in idx),
                      "linearly_redundant": sum(names[i] in removed_names for i in idx)}
    out["by_block"] = summary

    # Task identity: are the task blocks fixed functions of the token?
    tok = data["active_task_token"].reshape(-1)
    for b in ("slot", "task_progress", "passing_route"):
        x = data[b].reshape(n, -1)
        out.setdefault("function_of_token", {})[b] = bool(all(
            np.ptp(x[tok == t], axis=0).max() < 1e-9 for t in np.unique(tok)))
    out["tokens_seen"] = {int(t): int((tok == t).sum()) for t in np.unique(tok)}

    # Reliance: shuffle one block across states and measure the change in the policy and the value.
    rng = np.random.default_rng(0)
    sample = rng.choice(n, size=min(n, 20_000), replace=False)
    obs = {k: torch.as_tensor(data[k][sample]) for k in model.observation_space.spaces}

    def evaluate(o):
        with torch.no_grad():
            dist = model.policy.get_distribution(o).distribution.probs
            value = model.policy.predict_values(o).flatten()
        return dist, value

    p0, v0 = evaluate(obs)
    groups = dict(**{k: [k] for k in model.observation_space.spaces},
                  vehicles_ego_row=["vehicles", 0], vehicles_traffic_row=["vehicles", 1],
                  vehicles_padding_rows=["vehicles", slice(2, 7)],
                  task_identity_except_token=["slot", "task_progress", "passing_route"],
                  goal_positions=["desired_goal", "achieved_goal"])
    reliance = {}
    for name, spec in groups.items():
        o = {k: v.clone() for k, v in obs.items()}
        perm = torch.as_tensor(rng.permutation(len(sample)))
        if len(spec) == 2 and not isinstance(spec[1], str):
            key, rows = spec
            o[key][:, rows] = o[key][perm][:, rows]
        else:
            for key in spec:
                o[key] = o[key][perm]
        p, v = evaluate(o)
        reliance[name] = {"action_changed": round(float((p.argmax(1) != p0.argmax(1)).float().mean()), 4),
                          "total_variation": round(float(0.5 * (p - p0).abs().sum(1).mean()), 4),
                          "value_change_abs": round(float((v - v0).abs().mean()), 2)}
    out["reliance_shuffle_one_block"] = dict(sorted(reliance.items(), key=lambda kv: -kv[1]["total_variation"]))
    out["value_sd"] = float(v0.std())
    # How the unbounded goal positions grow with time in the episode.
    steps = data["step"]
    out["goal_positions_by_time"] = {
        f"{lo // 10}-{hi // 10}s": {k: float(np.abs(data[k][(steps >= lo) & (steps < hi)]).max())
                                     for k in ("desired_goal", "achieved_goal", "goal_delta")}
        for lo, hi in ((0, 100), (100, 300), (300, 600), (600, 1201)) if ((steps >= lo) & (steps < hi)).any()}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        result = analyse()
        Path(sys.argv[3]).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=1)[:12000])
