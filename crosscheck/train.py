"""Train one cross-check setup from scratch on the single-car, one-goal HighwayEnv task.

    python -B -m crosscheck.train mdreward
"""
import argparse
from collections import defaultdict, deque
import csv
from datetime import datetime, timezone
from functools import partial
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch

from baseline_dynamic_waypoint.dropout_policy import DropoutMultiInputPolicy
from crosscheck.environment import CrosscheckEnv
from crosscheck.episodes import MONITORING, run_episodes, save
from crosscheck.rllib_ppo import RLlibStylePPO
from crosscheck.setups import BASE_SEED, ROOT, SETUPS, TIMESTEPS, environment_for, ppo_for

EVALUATE_EVERY = 250_000


def make_env(environment):
    return Monitor(CrosscheckEnv(**environment))


class TrainingRecord(BaseCallback):
    """Episode log, monitoring evaluations with checkpoints, and the success-first reward switch."""
    FIELDS = ["timesteps", "slot", "success", "crash", "timeout", "reward", "length"]

    def __init__(self, directory, models, run, environment, switch):
        super().__init__()
        self.directory, self.models, self.run, self.environment = directory, models, run, environment
        self.switch = switch  # None, or (first timestep, new reward weights).
        self.recent = deque(maxlen=200)
        self.next_evaluation, self.next_report = EVALUATE_EVERY, 50_000

    def _on_training_start(self):
        self.handle = (self.directory / "training_episodes.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.FIELDS)
        self.writer.writeheader()

    def _on_rollout_start(self):
        if self.switch is not None and self.num_timesteps >= self.switch[0]:
            self.training_env.env_method("set_reward_weights", self.switch[1])
            # Henry's second round starts from the first round's networks with a fresh optimizer.
            self.model.policy.optimizer.state = defaultdict(dict)
            print(f"{self.num_timesteps:,}: reward switched to {self.switch[1]}", flush=True)
            self.switch = None

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                row = {"timesteps": self.num_timesteps, "slot": info["slot"], "success": int(info["is_success"]),
                       "crash": int(info["is_collision"]), "timeout": int(info["is_timeout"]),
                       "reward": info["episode"]["r"], "length": info["episode"]["l"]}
                self.writer.writerow(row)
                self.recent.append(row)
        return True

    def _on_rollout_end(self):
        self.handle.flush()
        if self.recent:
            rates = {key: np.mean([row[key] for row in self.recent]) for key in ("success", "crash", "timeout", "reward")}
            for key, value in rates.items():
                self.logger.record(f"episodes/{key}_mean_200", value)
            if self.num_timesteps >= self.next_report:
                print(f"{self.num_timesteps:,}: last {len(self.recent)} training episodes: success {rates['success']:.0%}, "
                      f"crash {rates['crash']:.0%}, timeout {rates['timeout']:.0%}", flush=True)
                self.next_report += 50_000
        # The final model is evaluated after training, so its last update is included.
        if self.next_evaluation <= self.num_timesteps < self.model._total_timesteps:
            self.evaluate(f"monitoring_{self.num_timesteps}")
            self.model.save(self.models / f"{self.run}_{self.num_timesteps}.zip")
            self.next_evaluation += EVALUATE_EVERY

    def evaluate(self, name):
        env = CrosscheckEnv(**self.environment)
        try:
            summary = save(self.directory, name, run_episodes(env, self.model, MONITORING),
                           timesteps=self.model.num_timesteps)
        finally:
            env.close()
        for key in ("success", "crash", "timeout"):
            self.logger.record(f"monitoring/{key}", summary[key] / summary["episodes"])
        goals = {slot: f"{goal['success']}/{goal['episodes']}" for slot, goal in summary["by_goal"].items()}
        print(f"{name}: success {summary['success']}/{summary['episodes']}, crash {summary['crash']}, "
              f"timeout {summary['timeout']}, {goals}", flush=True)

    def _on_training_end(self):
        self.handle.close()


def build_model(name, seed):
    """Same order of random-number use as baseline_dynamic_waypoint.train_single_car."""
    torch.set_num_threads(1)
    set_random_seed(seed)
    settings, workers = ppo_for(name)
    env = SubprocVecEnv([partial(make_env, environment_for(name))] * workers, start_method="spawn")
    env.seed(seed)
    algorithm = RLlibStylePPO if SETUPS[name].get("ppo") == "rllib" else PPO
    return algorithm(DropoutMultiInputPolicy, env, seed=seed, verbose=0, **settings), settings, workers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", choices=tuple(SETUPS))
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--timesteps", type=int, default=TIMESTEPS, help="Use less only for a quick check.")
    parser.add_argument("--output", type=Path, default=ROOT, help="Folder that receives results/ and models/.")
    args = parser.parse_args()
    settings, workers = ppo_for(args.setup)
    if args.timesteps < 1 or args.timesteps % (settings["n_steps"] * workers):
        parser.error(f"timesteps must be a multiple of {settings['n_steps'] * workers:,} for {args.setup}.")
    run = f"{args.setup}_seed{args.seed}"
    directory, models = args.output / "results" / run, args.output / "models"
    if directory.exists():
        parser.error(f"{directory} already exists. Move it away to train this run again.")
    second = SETUPS[args.setup].get("second_half_weights")
    switch = None if second is None else (args.timesteps // 2, second)

    model, settings, workers = build_model(args.setup, args.seed)
    directory.mkdir(parents=True)
    models.mkdir(parents=True, exist_ok=True)
    environment = environment_for(args.setup)
    record = {"setup": args.setup, "change": SETUPS[args.setup]["change"], "seed": args.seed,
              "requested_timesteps": args.timesteps, "num_envs": workers, "ppo": type(model).__name__,
              "ppo_config": settings, "environment": environment,
              "reward_switch": None if switch is None else {"timestep": switch[0], "reward_weights": switch[1]},
              "inputs": model.policy.features_extractor.features_dim,
              "versions": {package: importlib.metadata.version(package)
                           for package in ("torch", "stable-baselines3", "highway-env", "gymnasium", "numpy")},
              "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running"}
    write = lambda: (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    write()
    print(f"{run}: {args.timesteps:,} decisions, {workers} environments, {record['inputs']} inputs, "
          f"{record['ppo']}; change from base: {record['change']}", flush=True)
    model.set_logger(configure(str(directory), ["csv", "tensorboard"]))
    callback = TrainingRecord(directory, models, run, environment, switch)
    started = time.perf_counter()
    record["status"] = "failed"
    try:
        model.learn(total_timesteps=args.timesteps, callback=callback)
        record.update(status="trained", training_seconds=time.perf_counter() - started)
        model.save(models / f"{run}.zip")
        callback.evaluate(f"monitoring_{model.num_timesteps}")
        model.logger.dump(model.num_timesteps)
    except KeyboardInterrupt:
        record["status"] = "interrupted"
    finally:
        record["actual_timesteps"] = model.num_timesteps
        write()
        model.logger.close()
        model.get_env().close()
    if record["status"] != "trained":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
