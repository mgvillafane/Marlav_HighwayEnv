"""Replay a small disclosed controller check on the fixed demonstration scenario.

This is not an independent policy benchmark. Both left and right are checked
with the same seed, starting positions and traffic speed, without seed searches.
    python -B -m task_wrapper.audit_controllers
"""
import json

from task_wrapper.demo import DEFAULT_MODEL, ROOT, make_demo


def main():
    import torch
    from baseline_dynamic_waypoint.scripted import scripted_action
    torch.set_num_threads(1)
    models = [DEFAULT_MODEL,
              DEFAULT_MODEL.with_name("ppo_maneuver69_notrack_side10_seed7_1p5m.zip"),
              DEFAULT_MODEL.with_name("ppo_maneuver69_timeout10_dropout005_scratch_seed7_2m_best.zip")]
    checks = []
    for mode, model_path in [("ppo", path) for path in models] + [("scripted", DEFAULT_MODEL)]:
        for side in ("left", "right"):
            model, env, _ = make_demo(model_path, side=side)
            try:
                obs, _ = env.reset(seed=7)
                done = False
                while not done:
                    action = (int(model.predict(obs, deterministic=True)[0]) if mode == "ppo"
                              else scripted_action(env.base))
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                row = {"controller": mode, "model": model_path.name if mode == "ppo" else None,
                       "side": side, "success": info["is_success"], "collision": info["is_collision"],
                       "completed_tasks": info["completed_tasks"], "time": info["elapsed_time"],
                       "events": info["task_history"]}
                checks.append(row)
                print(json.dumps({key: value for key, value in row.items() if key != "events"}), flush=True)
            finally:
                env.close()
    output = ROOT / "task_wrapper/results/controller_checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
