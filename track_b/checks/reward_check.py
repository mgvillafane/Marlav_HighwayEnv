"""Read-only checks of Marcos's latest task_wrapper model (nothing is saved to the repo or the model).

    probe:     one rollout with his PPO settings; per minibatch, the gradient norms of the policy loss and the value
               loss over ALL weights (his task embedding is shared), the factor SB3's single clip (0.5) scales them by,
               and the KL of one real update with and without the clip. Then the same with rewards x0.02 (B5's fix).
    breakdown: 50 deterministic episodes on his monitoring seeds; return split by reward term and by outcome.
"""
import copy
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from task_wrapper.experiment import make_sequence_env

RUN = "ppo_mixed_static20_dynamic80_continue_seed7_3m"
ROOT = Path(".")
CONFIG = json.loads((ROOT / f"task_wrapper/results/{RUN}/run.json").read_text())["environment"]
MODEL = ROOT / f"task_wrapper/models/{RUN}.zip"
SEED = 10_000  # His monitoring range: reused by design, not a test set.


def grad_norm(params):
    return float(torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None)))


def minibatch_norms(model):
    params = list(model.policy.parameters())
    extractor = list(model.policy.features_extractor.parameters()) if model.policy.share_features_extractor else []
    rows = []
    for data in model.rollout_buffer.get(model.batch_size):
        values, log_prob, entropy = model.policy.evaluate_actions(data.observations, data.actions.long().flatten())
        advantages = (data.advantages - data.advantages.mean()) / (data.advantages.std() + 1e-8)
        ratio = torch.exp(log_prob - data.old_log_prob)
        clip = model.clip_range(1.0)
        policy_loss = -torch.min(advantages * ratio, advantages * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
        policy_part = policy_loss - model.ent_coef * entropy.mean()
        value_part = model.vf_coef * torch.nn.functional.mse_loss(data.returns, values.flatten())
        out = {}
        for name, loss in (("policy", policy_part), ("value", value_part), ("total", policy_part + value_part)):
            model.policy.zero_grad()
            loss.backward(retain_graph=True)
            out[name] = grad_norm(params)
            if extractor:
                out[f"{name}_shared_embedding"] = grad_norm(extractor)
        out["clip_factor"] = min(1.0, model.max_grad_norm / (out["total"] + 1e-6))
        out["value_share"] = out["value"] ** 2 / (out["policy"] ** 2 + out["value"] ** 2)
        out["returns_sd"] = float(data.returns.std())
        rows.append(out)
    model.policy.zero_grad()
    return rows


def one_update_kl(model, observations, before):
    saved_policy = copy.deepcopy(model.policy.state_dict())
    saved_optimizer = copy.deepcopy(model.policy.optimizer.state_dict())
    configured, result = model.max_grad_norm, {}
    for label, max_norm in (("configured_clip", configured), ("no_clip", 1e9)):
        model.policy.load_state_dict(saved_policy)
        model.policy.optimizer.load_state_dict(saved_optimizer)
        model.max_grad_norm = max_norm
        model.train()
        with torch.no_grad():
            after = model.policy.get_distribution(observations).distribution.probs
        result[label] = float((before * (torch.log(before + 1e-12) - torch.log(after + 1e-12))).sum(-1).mean())
    model.max_grad_norm = configured
    model.policy.load_state_dict(saved_policy)
    model.policy.optimizer.load_state_dict(saved_optimizer)
    return result


def summarize(rows):
    return {key: statistics.median(r[key] for r in rows) for key in rows[0]}


def probe():
    torch.manual_seed(0)
    vec = DummyVecEnv([lambda: Monitor(make_sequence_env(deepcopy(CONFIG))) for _ in range(4)])
    vec.seed(SEED)
    model = PPO.load(MODEL, env=vec, device="cpu")
    total, callback = model._setup_learn(model.n_steps * vec.num_envs, None, reset_num_timesteps=True)
    callback.on_training_start(locals(), globals())
    model.collect_rollouts(vec, callback, model.rollout_buffer, model.n_steps)
    model._update_current_progress_remaining(0, total)  # The schedule's end: his last learning rate.
    buffer = model.rollout_buffer
    observations = {k: torch.as_tensor(v.reshape(-1, *v.shape[2:])) for k, v in buffer.observations.items()}
    with torch.no_grad():
        before = model.policy.get_distribution(observations).distribution.probs
    rewards = buffer.rewards.copy()
    result = {"learning_rate": float(model.lr_schedule(0)), "transitions": int(rewards.size),
              "share_features_extractor": bool(model.policy.share_features_extractor),
              "reward_per_step": {"mean": float(rewards.mean()), "sd": float(rewards.std()),
                                  "min": float(rewards.min()), "max": float(rewards.max())}}
    result["as_trained_x50"] = {"minibatch_median": summarize(minibatch_norms(model)),
                                "one_update_kl": one_update_kl(model, observations, before)}
    # B5's fix as a counterfactual: every reward x0.02. Returns, values and advantages are linear in the rewards,
    # and the critic's output layer is scaled by the same factor, so the starting policy is unchanged.
    scale = 0.02
    buffer.returns *= scale
    buffer.values *= scale
    buffer.advantages *= scale
    with torch.no_grad():
        model.policy.value_net.weight.mul_(scale)
        model.policy.value_net.bias.mul_(scale)
    result["rescaled_x1"] = {"minibatch_median": summarize(minibatch_norms(model)),
                             "one_update_kl": one_update_kl(model, observations, before)}
    vec.close()
    return result


def breakdown(episodes=50):
    env = make_sequence_env(deepcopy(CONFIG))
    model = PPO.load(MODEL, device="cpu")
    rows = []
    for seed in range(SEED, SEED + episodes):
        obs, info = env.reset(seed=seed)
        totals, steps = {}, 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            steps += 1
            parts = info.get("reward_components", {})
            assert abs(reward - sum(parts.values())) < 1e-6, (reward, parts)
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value
            if terminated or truncated:
                break
        outcome = ("all six" if info.get("is_success") else "collision" if info.get("is_collision")
                   else "route violation" if info.get("route_violation") else "timeout/other")
        rows.append({"seed": seed, "steps": steps, "outcome": outcome,
                     "completed": info.get("completed_tasks", info.get("tasks_completed")), "terms": totals})
    env.close()
    keys = sorted({k for r in rows for k in r["terms"]})
    mean = {k: statistics.mean(r["terms"].get(k, 0.0) for r in rows) for k in keys}
    by_outcome = {}
    for outcome in sorted({r["outcome"] for r in rows}):
        part = [r for r in rows if r["outcome"] == outcome]
        by_outcome[outcome] = {"episodes": len(part), "mean_steps": statistics.mean(r["steps"] for r in part),
                               "mean_terms": {k: statistics.mean(r["terms"].get(k, 0.0) for r in part) for k in keys}}
    return {"episodes": episodes, "seeds": [SEED, SEED + episodes - 1], "mean_terms": mean,
            "mean_return": sum(mean.values()), "by_outcome": by_outcome,
            "completed": [r["completed"] for r in rows]}


if __name__ == "__main__":
    what = sys.argv[1]
    result = probe() if what == "probe" else breakdown()
    out = Path(sys.argv[2])
    out.write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float)[:6000])
