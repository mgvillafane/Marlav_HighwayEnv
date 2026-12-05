"""Train or resume PPO on sequential, sampled dynamic, or mixed waypoint goals.

    python -B -m task_wrapper.train --timesteps 1000000 --num-envs 4 --rollout-steps 250
"""
import argparse
from collections import deque
from copy import deepcopy
import csv
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from baseline_dynamic_waypoint.dropout_policy import DropoutMultiInputPolicy
from task_wrapper.transfer import transfer_sequence_weights, source_observation
from task_wrapper.demo import DEFAULT_MODEL, ROOT
from task_wrapper.evaluate import evaluate, evaluation_scalars
from task_wrapper.experiment import make_sequence_env, environment_configuration


def ignore_console_interrupts():
    for name in ("SIGINT", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)


def training_env(configuration):
    ignore_console_interrupts()
    torch.set_num_threads(1)
    return Monitor(make_sequence_env(configuration))


def linear_learning_rate(initial, final):
    return lambda remaining: final + (initial - final) * remaining


def initialize_policy(vec, params, configuration, *, seed, source_path=None, source_metadata=None, resume=False):
    """Initialize random weights, transfer policy inputs, or restore the saved optimizer."""
    if resume:
        if source_path is None:
            raise ValueError('Resuming requires a checkpoint.')
        model = PPO.load(source_path, env=vec, device=params.get('device', 'cpu'))
        for key in ('n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda', 'ent_coef',
                    'vf_coef', 'max_grad_norm', 'target_kl'):
            if key in params and getattr(model, key) != params[key]:
                raise ValueError(f'Resume must retain the saved {key}: {getattr(model, key)} != {params[key]}.')
        if 'clip_range' in params and not np.isclose(model.clip_range(1.0), params['clip_range']):
            raise ValueError('Resume must retain the saved clip_range.')
        model.learning_rate = params['learning_rate']
        model._setup_lr_schedule()
        features = model.policy.features_extractor.features_dim
        return model, {
            'kind': 'checkpoint_resume', 'model': str(source_path),
            'sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
            'lifetime_timesteps': source_metadata.get('total_lifetime_timesteps', source_metadata['actual_timesteps']),
            'old_features': features, 'new_features': features, 'pretrained_weights_loaded': True,
            'optimizer_reset': False, 'optimizer_state_entries': len(model.policy.optimizer.state),
            'optimizer_updates_restored': model._n_updates, 'checkpoint_spaces_verified': True,
        }
    model = PPO(DropoutMultiInputPolicy, vec, seed=seed, verbose=0, **params)
    if source_path is None:
        return model, {
            "kind": "random_from_scratch", "model": None, "lifetime_timesteps": 0,
            "pretrained_weights_loaded": False, "optimizer_reset": True,
            "new_features": model.policy.features_extractor.features_dim,
        }
    original = PPO.load(source_path, device="cpu")
    transfer = transfer_sequence_weights(original, model)
    probe_configuration = deepcopy(configuration)
    distribution = probe_configuration['goal_config'].get('task_distribution', {})
    if 'static_probability' in distribution:
        # The old checkpoint has no static token. Verify transfer on its supported inputs.
        distribution['static_probability'] = 0.0
    probe = make_sequence_env(probe_configuration)
    try:
        obs, _ = probe.reset(seed=10000)
        original.policy.set_training_mode(False)
        model.policy.set_training_mode(False)
        with torch.no_grad():
            stages = obs["task_progress"].size
            for stage in range(stages):
                obs["task_progress"] = np.eye(stages, dtype=np.float32)[stage]
                old_tensor, _ = original.policy.obs_to_tensor(source_observation(obs, original.observation_space))
                old_probs = original.policy.get_distribution(old_tensor).distribution.probs
                old_value = original.policy.predict_values(old_tensor)
                new_tensor, _ = model.policy.obs_to_tensor(obs)
                torch.testing.assert_close(old_probs, model.policy.get_distribution(new_tensor).distribution.probs,
                                           atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(old_value, model.policy.predict_values(new_tensor), atol=1e-5, rtol=1e-5)
    finally:
        probe.close()
    return model, {
        "model": str(source_path), "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "lifetime_timesteps": source_metadata.get("total_lifetime_timesteps", source_metadata["actual_timesteps"]),
        **transfer, "action_and_value_preservation_verified": True,
    }


def save_snapshot(model, model_path, metadata, *, status, step):
    model.save(model_path)
    snapshot = dict(metadata, status=status, actual_timesteps=step,
                    total_lifetime_timesteps=metadata["initialization"]["lifetime_timesteps"] + step)
    model_path.with_suffix(".json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")


class SequenceMetrics(BaseCallback):
    def __init__(self, directory, model_path, metadata, *, eval_every=250000, eval_episodes=100,
                 checkpoint_every=100000):
        super().__init__()
        self.directory, self.model_path, self.metadata = directory, model_path, metadata
        self.eval_every, self.eval_episodes = eval_every, eval_episodes
        self.checkpoint_every = checkpoint_every
        self.recent = deque(maxlen=100)
        self.handles = []
        self.best_score = None
        self.last_evaluation = self.last_checkpoint = self.last_report = 0

    def _on_training_start(self):
        fields = ["timesteps", "side", "reward", "length", "success", "collision", "timeout", "anchor_lost", "route_violation",
                  "completed_tasks", "elapsed_seconds", "task_timeout", "failed_task"]
        # Runs with practice starts (Track B, B3) also log which training episodes started off the natural start.
        self.practice = bool(self.metadata["environment"]["goal_config"].get("task_distribution", {}).get("practice_starts"))
        if self.practice:
            fields.append("practice_start")
        handle = (self.directory / "training_episodes.csv").open("w", newline="", encoding="utf-8")
        self.handles.append(handle)
        self.writer = csv.DictWriter(handle, fieldnames=fields)
        self.writer.writeheader()
        self.episode_count = {"left": 0, "right": 0}
        self.task_counts = {}
        self.task_samples = {}
        self.task_file = (self.directory / 'task_events.jsonl').open('w', encoding='utf-8')
        self.handles.append(self.task_file)
        for info in self.training_env.reset_infos:
            self._record_draw(info)

    def _record_draw(self, info):
        if not info.get('task_sampled'):
            return
        draw = info['sampled_tasks'][-1]
        task = draw['slot']
        self.task_samples[task] = self.task_samples.get(task, 0) + 1
        self.logger.record(f'sampling/tasks/{task}', self.task_samples[task])
        if 'goal_type' in draw:
            self.logger.record('sampling/static_task_fraction',
                               self.task_samples.get('static', 0) / sum(self.task_samples.values()))
        self.task_file.write(json.dumps({'timesteps': self.num_timesteps, 'event': 'sampled', **draw}) + '\n')

    def _on_step(self):
        for env_index, info in enumerate(self.locals["infos"]):
            event = info.get('completed_task')
            if event is not None and info.get('task_sampling'):
                task = event['slot']
                self.task_counts[task] = self.task_counts.get(task, 0) + 1
                self.logger.record(f'tasks/{task}/completed', self.task_counts[task])
                self.logger.record(f'tasks/{task}/last_seconds', event['task_seconds'])
                self.task_file.write(json.dumps({'timesteps': self.num_timesteps, 'event': 'completed', **event}) + '\n')
            self._record_draw(info)
            if info.get('is_task_timeout'):
                self.logger.record(f'tasks/{info["task_kind"]}/last_timeout_step', self.num_timesteps)
            if "episode" not in info:
                continue
            self._record_draw(self.training_env.reset_infos[env_index])
            side = info["planned_side"]
            row = {"timesteps": self.num_timesteps, "side": side, "reward": info["episode"]["r"],
                   "length": info["episode"]["l"], "success": int(info["is_success"]),
                   "collision": int(info["is_collision"]), "timeout": int(info["is_timeout"]),
                   "anchor_lost": int(info["is_anchor_lost"]), "completed_tasks": info["completed_tasks"],
                   "route_violation": int(info.get("is_route_violation", False)),
                   "elapsed_seconds": info["elapsed_time"], 'task_timeout': int(info.get('is_task_timeout', False)),
                   'failed_task': info.get('task_kind') if not info['is_success'] else ''}
            if self.practice:
                row["practice_start"] = int(info.get("practice_start") is not None)
            self.writer.writerow(row)
            self.recent.append(row)
            self.episode_count[side] = self.episode_count.get(side, 0) + 1
            groups = [("overall", list(self.recent)),
                      ("left", [item for item in self.recent if item["side"] == "left"]),
                      ("right", [item for item in self.recent if item["side"] == "right"])]
            for label, selected in groups:
                if not selected:
                    continue
                for key in ("success", "collision", "timeout", "route_violation", "reward", "completed_tasks"):
                    self.logger.record(f"episodes/{label}/{key}_mean_100", np.mean([item[key] for item in selected]))
                stages = (("back", 1), ("side", 2), ("pass", 3), ("front", 4)) if info["task_count"] == 4 else (("back", 1), ("side", 2), ("front", 3))
                if info.get('task_sampling'):
                    stages = tuple((f'tasks_{i}', i) for i in range(1, info['task_count'] + 1))
                for stage, n in stages:
                    self.logger.record(f"stages/{label}/{stage}_completion_mean_100",
                                       np.mean([item["completed_tasks"] >= n for item in selected]))
            for key, value in info["episode_reward_components"].items():
                self.logger.record(f"reward_components/{key}", value)
            for passing_side, count in self.episode_count.items():
                self.logger.record(f"sampling/{passing_side}_episodes", count)
        for handle in self.handles:
            handle.flush()
        if self.num_timesteps - self.last_report >= 10000:
            success = np.mean([row["success"] for row in self.recent]) if self.recent else 0
            print(f"{self.num_timesteps:,}/{self.metadata['requested_timesteps']:,} steps; "
                  f"last 100 training episodes: {success:.1%} success", flush=True)
            self.last_report = self.num_timesteps
            self._status("running")
        return True

    def _status(self, status):
        snapshot = dict(self.metadata, status=status, actual_timesteps=self.num_timesteps,
                        updated_utc=datetime.now(timezone.utc).isoformat())
        (self.directory / "run.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    def record_evaluation(self, result, step):
        for tag, value in evaluation_scalars(result).items():
            self.logger.record(tag, value)
        self.logger.dump(step=step)
        overall = result["summary"]["overall"]
        score = [overall["success_rate"], -overall["collision_rate"], overall["average_reward"]]
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            path = self.model_path.with_name(self.model_path.stem + "_best.zip")
            save_snapshot(self.model, path, self.metadata, status="best_evaluation", step=step)
            (self.directory / "best_evaluation.json").write_text(json.dumps({
                "step": step, "model": str(path), "score": score, "summary": result["summary"],
                "selection": "Fixed monitoring seeds; selected checkpoint is not an independent test."}, indent=2) + "\n")

    def _on_rollout_end(self):
        self.logger.record("progress/total_timesteps", self.num_timesteps)
        self.logger.record("progress/fraction_complete", self.num_timesteps / self.metadata["requested_timesteps"])
        if self.checkpoint_every and self.num_timesteps - self.last_checkpoint >= self.checkpoint_every:
            path = self.model_path.with_name(f"{self.model_path.stem}_{self.num_timesteps}.zip")
            save_snapshot(self.model, path, self.metadata, status="checkpoint", step=self.num_timesteps)
            self.last_checkpoint = self.num_timesteps
        if (self.eval_every and self.eval_episodes and self.num_timesteps - self.last_evaluation >= self.eval_every
                and self.num_timesteps < self.metadata["requested_timesteps"]):
            print(f"Evaluating checkpoint at {self.num_timesteps:,}...", flush=True)
            result = evaluate(self.model, self.metadata["environment"], self.directory,
                              episodes=self.eval_episodes, prefix=f"evaluation_{self.num_timesteps}")
            self.record_evaluation(result, self.num_timesteps)
            self.last_evaluation = self.num_timesteps
            print(json.dumps(result["summary"]), flush=True)

    def _on_training_end(self):
        for handle in self.handles:
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1000000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=250)
    parser.add_argument("--run-name", default="ppo_sequence_overtake_seed7_1m")
    parser.add_argument("--seed", type=int, default=7)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-model", type=Path, help="Warm-start checkpoint (default: previous 2M model).")
    initialization.add_argument('--resume-model', type=Path, help='Continue a checkpoint with its saved optimizer and unchanged environment/PPO settings.')
    initialization.add_argument("--from-scratch", action="store_true", help="Random actor and critic; load no model weights.")
    parser.add_argument("--config-from", type=Path,
                        help="With --from-scratch or --init-model, take environment and PPO settings from this JSON "
                             "metadata instead of the model's own (weights still come from --init-model).")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=250000)
    parser.add_argument("--plan", choices=("visit", "pass"), default="visit")
    parser.add_argument("--hyperparameters", choices=("original", "conservative"), default="original")
    parser.add_argument('--learning-rate', type=float, help='Override the initial PPO learning rate.')
    parser.add_argument('--final-learning-rate', type=float, help='Use a linear schedule ending at this rate.')
    parser.add_argument('--gamma', type=float, help='Override the per-decision discount.')
    parser.add_argument('--holdout-episodes', type=int, default=0, help='Independent final mixed-task test episodes.')
    parser.add_argument('--goal-type-eval-episodes', type=int, default=0, help='Final static-only and dynamic-only test episodes.')
    parser.add_argument('--task-distribution', type=Path, help='JSON settings for online random tasks, embeddings and per-task deadlines.')
    parser.add_argument('--iv', help='The one setting this run changes against its control (recorded in run.json).')
    parser.add_argument('--iv-value', help='The value of that setting in this run (recorded in run.json).')
    parser.add_argument('--control-run', help='Run name of the control this run is compared with (recorded in run.json).')
    args = parser.parse_args()
    if args.config_from and not (args.from_scratch or args.init_model):
        parser.error("--config-from requires --from-scratch or --init-model; --resume-model keeps its own settings.")
    for rate in (args.learning_rate, args.final_learning_rate):
        if rate is not None and (not np.isfinite(rate) or rate <= 0):
            parser.error('Learning rates must be finite and positive.')
    if args.gamma is not None and (not np.isfinite(args.gamma) or not 0 < args.gamma <= 1):
        parser.error('gamma must be in (0, 1].')
    if args.holdout_episodes < 0 or args.goal_type_eval_episodes < 0:
        parser.error('Test episode counts must be nonnegative.')
    if (args.timesteps <= 0 or args.num_envs <= 0 or args.rollout_steps <= 0 or args.eval_episodes < 0
            or args.timesteps % (args.num_envs * args.rollout_steps)):
        parser.error("Positive training sizes are required and timesteps must be divisible by num-envs * rollout-steps.")
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("run-name must be a single directory name.")
    directory = ROOT / "task_wrapper/results" / args.run_name
    model_path = ROOT / "task_wrapper/models" / f"{args.run_name}.zip"
    if directory.exists() or model_path.exists():
        parser.error("Run already exists; use a new run-name to preserve all results.")
    ignore_console_interrupts()
    torch.set_num_threads(1)
    set_random_seed(args.seed)
    source_path = None if args.from_scratch else (args.resume_model or args.init_model or DEFAULT_MODEL).resolve()
    configuration_path = (args.config_from or (DEFAULT_MODEL.with_suffix(".json") if args.from_scratch
                                               else source_path.with_suffix(".json"))).resolve()
    source_meta = json.loads(configuration_path.read_text(encoding="utf-8-sig"))
    # With --init-model and --config-from, the weights' training history still comes from the model's own metadata.
    weights_meta = (json.loads(source_path.with_suffix(".json").read_text(encoding="utf-8-sig"))
                    if source_path is not None and args.config_from else source_meta)
    configuration = environment_configuration(source_meta)
    if args.plan == "pass":
        configuration["goal_config"]["pass_task"] = {"clearance": 15.0, "route_penalty": 50.0, "conditioning": "side"}
    else:
        configuration["goal_config"].pop("pass_task", None)
    if args.task_distribution:
        from task_wrapper.task_distribution import validate_distribution
        settings = json.loads(args.task_distribution.read_text(encoding='utf-8-sig'))
        validate_distribution(settings)
        configuration['goal_config']['task_distribution'] = settings
    random_tasks = bool(configuration['goal_config'].get('task_distribution'))
    if random_tasks:
        from task_wrapper.task_distribution import sampling_configuration
        configuration = sampling_configuration(configuration)
    if args.resume_model and configuration != source_meta['environment']:
        parser.error('Resuming requires the same saved environment, rewards and task distribution.')
    if args.goal_type_eval_episodes and 'static_probability' not in configuration['goal_config'].get('task_distribution', {}):
        parser.error('Goal-type tests require a mixed-goal distribution.')
    factories = [partial(training_env, configuration) for _ in range(args.num_envs)]
    vec = DummyVecEnv(factories) if args.num_envs == 1 else SubprocVecEnv(factories, start_method="spawn")
    vec.seed(args.seed)
    params = deepcopy(source_meta["ppo_config"])
    params.pop("learning_rate_schedule", None)
    params.update(n_steps=args.rollout_steps, batch_size=min(250, args.num_envs * args.rollout_steps), device="cpu")
    if args.hyperparameters == "conservative":
        params.update(learning_rate=3e-5, batch_size=min(500, args.num_envs * args.rollout_steps),
                      n_epochs=3, clip_range=0.1, target_kl=0.01)
        params["policy_kwargs"]["dropout_rate"] = 0.0
    if args.learning_rate is not None:
        params['learning_rate'] = args.learning_rate
    if args.gamma is not None:
        params['gamma'] = args.gamma
    recorded_params = deepcopy(params)
    if configuration['goal_config'].get('task_distribution'):
        from task_wrapper.task_distribution import TaskEmbeddingExtractor
        extractor = TaskEmbeddingExtractor
        if 'static_probability' in configuration['goal_config']['task_distribution']:
            from task_wrapper.mixed_goals import MixedTaskEmbeddingExtractor
            extractor = MixedTaskEmbeddingExtractor
        recorded_params['policy_kwargs']['features_extractor_class'] = f'{extractor.__module__}.{extractor.__name__}'
        params['policy_kwargs']['features_extractor_class'] = extractor
    final_rate = args.final_learning_rate
    if final_rate is None and args.hyperparameters == 'conservative':
        final_rate = 1e-5
    if final_rate is not None:
        initial_rate = params['learning_rate']
        recorded_params['learning_rate_schedule'] = {'initial': initial_rate, 'final': final_rate, 'shape': 'linear'}
        params['learning_rate'] = linear_learning_rate(initial_rate, final_rate)
    logger = None
    try:
        model, initialization = initialize_policy(vec, params, configuration, seed=args.seed,
                                                 source_path=source_path, source_metadata=weights_meta,
                                                 resume=bool(args.resume_model))
        directory.mkdir(parents=True)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "task": "random_relative_tasks" if random_tasks else "sequential_overtake",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed, "requested_timesteps": args.timesteps, "num_envs": args.num_envs,
            "initialization": initialization,
            "configuration_source": {"metadata": str(configuration_path),
                                     "sha256": hashlib.sha256(configuration_path.read_bytes()).hexdigest()},
            "environment": configuration, "ppo_config": recorded_params, "hyperparameters": args.hyperparameters,
            "task_distribution": configuration['goal_config'].get('task_distribution'),
            "sequence": {"tasks": (["back", "uniform legal left/right", "pass_left/right", "front"]
                                   if args.plan == "pass" else ["back", "uniform legal left/right", "front"]), "car_id": 1,
                         "include_task_context": True,
                         "new_inputs": (model.policy.features_extractor.features_dim if args.from_scratch
                                        else model.policy.features_extractor.features_dim - initialization["old_features"]),
                         "total_inputs": model.policy.features_extractor.features_dim,
                         "passing_side_sampling": "Uniform left/right, then uniform legal anchor lane; no manual car repositioning"},
            "monitoring_seeds": [10000, 10000 + args.eval_episodes - 1],
            "evaluation_every": args.eval_every, "status": "initial_evaluation",
        }
        # One change per comparison (SHARED_BASELINE.md, decision 1.5).
        metadata.update({key: value for key, value in (('iv', args.iv), ('iv_value', args.iv_value),
                                                       ('control_run', args.control_run)) if value is not None})
        if random_tasks:
            metadata.pop('sequence')
            metadata['random_tasks'] = {**configuration['goal_config']['task_distribution'],
                                        'total_inputs': model.policy.features_extractor.features_dim,
                                        'embedding_dimension': 8, 'future_task_inputs': False}
        if 'static_probability' in configuration['goal_config'].get('task_distribution', {}):
            metadata['task'] = 'mixed_static_dynamic_tasks'
            metadata['test_protocol'] = {'mixed_holdout_episodes': args.holdout_episodes,
                'goal_type_episodes': args.goal_type_eval_episodes,
                'first_seed': 30000, 'checkpoint': 'final', 'used_for_checkpoint_selection': False,
                'status': 'pending'}
        (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        logger = configure(str(directory), ["csv", "tensorboard"])
        model.set_logger(logger)
        callback = SequenceMetrics(directory, model_path, metadata, eval_every=args.eval_every,
                                   eval_episodes=args.eval_episodes)
        # Set up the callback's model before recording its step-zero evaluation.
        callback.init_callback(model)
        logger.record("setup/observation_inputs", model.policy.features_extractor.features_dim)
        logger.record("setup/requested_additional_steps", args.timesteps)
        logger.record("setup/from_scratch", int(args.from_scratch))
        logger.record("progress/total_timesteps", 0)
        logger.record("progress/fraction_complete", 0)
        logger.record("setup/episode_duration", configuration["env_config"]["duration"])
        if random_tasks:
            logger.record('setup/tasks_per_episode', configuration['goal_config']['task_distribution']['tasks_per_episode'])
            logger.record('setup/task_timeout_seconds', configuration['goal_config']['task_distribution']['task_timeout_seconds'])
        logger.dump(step=0)
        print(f"Run {args.run_name}: {args.timesteps:,} training decisions; {args.num_envs} envs; "
              f"{model.policy.features_extractor.features_dim} inputs; "
              f"{'independent random tasks' if random_tasks else args.plan + ' plan'}; {args.hyperparameters} settings. "
              + ("Random actor and critic, fresh optimizer; no pretrained weights loaded." if args.from_scratch else
                 "Checkpoint actor/critic, embeddings and optimizer restored." if args.resume_model else
                 "Source actor/critic preserved, new input columns mapped, optimizer reset."), flush=True)
        if args.eval_episodes:
            baseline = evaluate(model, configuration, directory, episodes=args.eval_episodes, prefix="evaluation_before")
            callback.record_evaluation(baseline, 0)
            print("Before training: " + json.dumps(baseline["summary"]), flush=True)
        started = time.perf_counter()
        status = "failed"
        try:
            model.learn(total_timesteps=args.timesteps, callback=callback, reset_num_timesteps=True)
            assert model.num_timesteps == args.timesteps
            status = "trained"
        finally:
            metadata.update(training_seconds=time.perf_counter() - started)
            save_snapshot(model, model_path, metadata, status=status, step=model.num_timesteps)
            metadata.update(status=status, actual_timesteps=model.num_timesteps,
                            total_lifetime_timesteps=metadata["initialization"]["lifetime_timesteps"] + model.num_timesteps)
            (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if args.eval_episodes:
            result = evaluate(model, configuration, directory, episodes=args.eval_episodes, prefix="evaluation")
            callback.record_evaluation(result, model.num_timesteps)
            print("Final evaluation: " + json.dumps(result["summary"]), flush=True)
        if args.holdout_episodes:
            result = evaluate(model, configuration, directory, episodes=args.holdout_episodes,
                              seed=30000, prefix='holdout_mixed', progress_every=50)
            print('Independent final test: ' + json.dumps(result['summary']), flush=True)
        if args.goal_type_eval_episodes:
            for label, probability in (('static', 1.0), ('dynamic', 0.0)):
                test_configuration = deepcopy(configuration)
                test_configuration['goal_config']['task_distribution']['static_probability'] = probability
                evaluate(model, test_configuration, directory, episodes=args.goal_type_eval_episodes,
                         seed=31000, prefix=f'holdout_{label}', progress_every=50)
        if 'test_protocol' in metadata:
            metadata['test_protocol']['status'] = 'complete'
            (directory / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(f"Completed: {model_path}", flush=True)
    finally:
        if logger is not None:
            logger.close()
        vec.close()


if __name__ == "__main__":
    main()
