"""Record BACK -> LEFT/RIGHT -> FRONT of the same car, without retraining PPO.

    python -B -m task_wrapper.demo --side right
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from task_wrapper import RelativeTask, SequentialTaskWrapper

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "baseline_dynamic_waypoint/models/ppo_maneuver69_timeout10_dropout005_scratch_seed7_2m.zip"


def make_demo(model_path=DEFAULT_MODEL, *, side="left_or_right", render_mode=None):
    """A declared, fixed scenario: same lane, 35 m lead, traffic at 15 m/s."""
    from stable_baselines3 import PPO
    from baseline_dynamic_waypoint.single_car import make_single_car_env
    model_path = Path(model_path)
    metadata = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    configuration = deepcopy(metadata["environment"])
    configuration["env_config"].update(
        initial_lane_id=1, randomize_traffic_speed=False, randomize_traffic_lane=False,
        traffic_speed_range=[15.0, 15.0], duration=60.0,
    )
    if configuration["goal_config"].get("pass_task"):
        from task_wrapper.experiment import make_sequence_env
        env = make_sequence_env(configuration, render_mode=render_mode)
        # Fixed demos have a centered target, so either explicit side is legal.
        # The reset sampler receives the chosen side rather than the nearest side.
        env.demo_passing_side = side if side in ("left", "right") else "left"
    else:
        base = make_single_car_env(render_mode=render_mode, **configuration)
        env = SequentialTaskWrapper(base, [RelativeTask(1, "back"), RelativeTask(1, side), RelativeTask(1, "front")],
                                    include_task_context=metadata.get("sequence", {}).get("include_task_context", False))
    sequential = metadata.get("task") == "sequential_overtake"
    env.controller_label = (f"Sequence-trained PPO ({metadata.get('actual_timesteps', 0):,} additional steps)"
                            if sequential else "Trained PPO (deterministic; no new training)")
    try:
        model = PPO.load(model_path, device="cpu")
    except Exception:
        env.close()
        raise
    return model, env, configuration


def record(model_path, output, *, side="left_or_right", seed=7):
    import imageio.v2 as imageio
    import imageio_ffmpeg
    model_path, output = Path(model_path), Path(output)
    model, env, configuration = make_demo(model_path, side=side, render_mode="rgb_array")
    output.mkdir(parents=True, exist_ok=True)
    trace, events = [], []
    reward_sum = 0.0
    fps = env.metadata["render_fps"]
    video_path = output / "sequence.mp4"
    try:
        options = {"passing_side": env.demo_passing_side} if hasattr(env, "demo_passing_side") else None
        observation, initial = env.reset(seed=seed, options=options)
        initial_world = env.base.highway.road
        initial_ego = env.base.highway.vehicle
        initial_target = env.vehicle_registry[1]
        frame = env.render()
        imageio.imwrite(output / "start.png", frame)
        with imageio.get_writer(str(video_path), fps=fps, codec="libx264", macro_block_size=1,
                                output_params=["-movflags", "+faststart"]) as video:
            video.append_data(frame)
            terminated = truncated = False
            while not (terminated or truncated):
                task_before = env.task_index
                action = int(model.predict(observation, deterministic=True)[0])
                observation, reward, terminated, truncated, info = env.step(action)
                reward_sum += reward
                assert env.base.highway.road is initial_world
                assert env.base.highway.vehicle is initial_ego
                assert env.vehicle_registry[1] is initial_target
                assert abs(reward - sum(info["reward_components"].values())) < 1e-6
                trace.append({
                    "time": info["elapsed_time"], "action": action, "task_before": task_before,
                    "task_after": env.task_index, "slot": env.base.slot,
                    "task_kind": info["task_kind"], "route_violation": info.get("is_route_violation", False),
                    "ego_position": env.base.highway.vehicle.position.tolist(),
                    "target_position": env.base.anchor.position.tolist(),
                    "ego_speed": float(env.base.highway.vehicle.speed),
                    "hold_steps": info["hold_steps"], "reward": reward,
                    "task_completed": info["task_completed"],
                })
                frame = env.render()
                video.append_data(frame)
                if info["task_completed"]:
                    events.append(info["completed_task"])
                    imageio.imwrite(output / f"stage_{len(events)}.png", frame)
            imageio.imwrite(output / "final.png", frame)
            for _ in range(2 * fps):
                video.append_data(frame)
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(video_path))
        assert frames == 1 + len(trace) + 2 * fps
        assert abs(reward_sum - sum(env.base.episode_totals.values())) < 1e-6
        try:
            model_reference = model_path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            model_reference = str(model_path.resolve())
        model_metadata = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
        sequence_trained = model_metadata.get("task") == "sequential_overtake"
        result = {
            "controller": ("sequence-trained PPO; deterministic actions; no scripted control"
                           if sequence_trained else "existing trained PPO; deterministic actions; no retraining or scripted control"),
            "sequence_training_steps": model_metadata.get("actual_timesteps", 0) if sequence_trained else 0,
            "model": model_reference,
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "seed": seed, "requested_side": side,
            "scenario": configuration, "initial_vehicle_registry": initial["vehicle_registry"],
            "sequence_success": info["is_success"], "collision": info["is_collision"],
            "timeout": info["is_timeout"], "termination_reason": info["termination_reason"],
            "route_violation": info.get("is_route_violation", False),
            "elapsed_seconds": info["elapsed_time"], "completed_tasks": len(events),
            "events": events, "reward": reward_sum, "reward_components": env.base.episode_totals,
            "continuous_episode_verified": True, "video_frames": frames, "video_seconds": seconds,
            "trace": trace,
        }
        (output / "episode.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if key not in
                          {"trace", "scenario", "initial_vehicle_registry", "reward_components"}}, indent=2), flush=True)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--side", choices=("left", "right", "left_or_right"), default="right")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import torch
    torch.set_num_threads(1)
    record(args.model, args.output or ROOT / "task_wrapper/results" / args.side, side=args.side, seed=args.seed)


if __name__ == "__main__":
    main()
