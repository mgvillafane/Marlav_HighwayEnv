"""Track B comparisons: which arms, seeds and settings each stage runs (see EXPERIMENT_NOTES.md)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "track_b/results"

STAGES = {
    "b1": {
        "question": "Our reward function (c1w0t4 at scale 0.02) against Marcos's, on his from-scratch setting.",
        "iv": "environment.reward_weights",
        "control": "his",
        "arms": {"his": "track_b/configs/his.json", "ours": "track_b/configs/ours.json"},
        "seeds": (7, 107, 207, 307, 407),  # Spaced by 100: a run's 4 workers use seed .. seed+3.
        "timesteps": 4_000_000,
        "task_distribution": "task_wrapper/mixed_tasks.json",
        # Marcos's from-scratch launch (task_wrapper/launch_random_scratch_training.ps1), unchanged.
        "train_args": ["--hyperparameters", "conservative", "--num-envs", "4", "--rollout-steps", "1000",
                       "--eval-episodes", "100", "--eval-every", "250000"],
        "test": {"first_seed": 40_000, "episodes": 300},
    },
}


def run_name(stage, arm, seed):
    return f"trackb_{stage}_{arm}_seed{seed}"


def runs(stage):
    spec = STAGES[stage]
    return [(arm, seed, run_name(stage, arm, seed)) for arm in spec["arms"] for seed in spec["seeds"]]


def run_dir(name):
    return ROOT / "task_wrapper/results" / name


def model_path(name):
    return ROOT / "task_wrapper/models" / f"{name}.zip"
