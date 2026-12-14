"""The seven setups of the cross-check, each one change away from `base`.

`base` is the existing HighwayEnv single-goal run. Its saved JSON sidecar is the only source of
the task, reward and PPO settings, so the new models cannot drift away from it.
"""
from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
BASE_MODEL = REPOSITORY / "baseline_dynamic_waypoint/models/ppo_maneuver69_notrack_side10_seed7_1p5m.zip"
BASE_SEED = 7
TIMESTEPS = 1_500_000
DECISIONS_PER_EPISODE = 300  # 30 s at 10 decisions per second.

BASE_METADATA = json.loads(BASE_MODEL.with_suffix(".json").read_text(encoding="utf-8"))
NO_REWARD = {name: 0.0 for name in BASE_METADATA["environment"]["reward_weights"]}
# Henry's adopted reward (c1w0t4), as used by `ours` in track_b: nothing else is paid.
HENRY_REWARD = {**NO_REWARD, "goal": 1.0, "collision": 1.0, "time": 0.004}
SUCCESS_ONLY = {**NO_REWARD, "goal": 1.0}

# RLlib 2.2 PPO settings of MetaDrive's `mdppo`. 5 collectors, 20,000 decisions per update.
RLLIB_PPO = {
    "learning_rate": 3e-4, "n_steps": 4000, "batch_size": 256, "n_epochs": 10,
    "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.3, "ent_coef": 0.0, "vf_coef": 1.0,
    "max_grad_norm": None, "kl_coeff": 0.2, "kl_target": 0.01, "vf_loss_clip": 10.0,
}

# observation: highway69 | nonav | native161.  reward: weights | metadrive_h.  ppo: highway | rllib.
SETUPS = {
    "base": {"change": "none (your reward, observation and PPO settings)"},
    "mdreward": {"change": "MetaDrive reward H", "reward": "metadrive_h", "weights": NO_REWARD},
    "mdppo": {"change": "RLlib default PPO settings", "ppo": "rllib"},
    "henry_scratch": {"change": "Henry's reward: +1 success, -1 crash, -0.004 per decision",
                      "weights": HENRY_REWARD},
    "henry_success_first": {"change": "Henry's reward, success only for the first half",
                            "weights": SUCCESS_ONLY, "second_half_weights": HENRY_REWARD},
    "nonav": {"change": "16 navigation inputs set to zero", "observation": "nonav"},
    # reward_2x2/ only: Henry's reward under RLlib PPO, the fourth cell of reward x PPO settings.
    "henry_mdppo": {"change": "Henry's reward and RLlib default PPO settings", "weights": HENRY_REWARD, "ppo": "rllib"},
    "nativeobs": {"change": "MetaDrive's 161-value observation", "observation": "native161"},
}


def environment_for(name):
    """Constructor arguments of CrosscheckEnv for one setup."""
    setup = SETUPS[name]
    environment = deepcopy(BASE_METADATA["environment"])
    environment["goal_config"]["crosscheck"] = {
        "observation": setup.get("observation", "highway69"), "reward": setup.get("reward", "weights")}
    if "weights" in setup:
        environment["reward_weights"] = deepcopy(setup["weights"])
    return environment


def ppo_for(name):
    """(PPO keyword arguments, number of parallel environments) for one setup."""
    settings = deepcopy(BASE_METADATA["ppo_config"])
    if SETUPS[name].get("ppo") == "rllib":
        # The network, including its 0.05 dropout, stays as in base: MetaDrive's base -> mdppo
        # step did not change its network either.
        return {**settings, **RLLIB_PPO}, 5
    return settings, BASE_METADATA["num_envs"]
