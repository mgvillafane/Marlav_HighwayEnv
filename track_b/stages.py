"""Track B comparisons: which arms, seeds and settings each stage runs (see EXPERIMENT_NOTES.md).

A stage's arms are trained by run_arms.py. Optional per-arm `rounds` settings start an arm from another arm's
final model (`init_from`), set its learning-rate schedule and name its control run. `test` lists every
(stage, arm) whose final models are tested on the stage's fresh range (default: the stage's own arms), and
`comparisons` the (treatment, control) pairs of the result table (default: each arm against `control`).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "track_b/results"

SEEDS = (7, 107, 207, 307, 407)  # Spaced by 100: a run's 4 workers use seed .. seed+3.
# Marcos's from-scratch launch (task_wrapper/launch_random_scratch_training.ps1), unchanged.
SCRATCH_ARGS = ["--hyperparameters", "conservative", "--num-envs", "4", "--rollout-steps", "1000",
                "--eval-episodes", "100", "--eval-every", "250000"]

STAGES = {
    "b1": {
        "question": "Our reward function (c1w0t4 at scale 0.02) against Marcos's, on his from-scratch setting.",
        "iv": "environment.reward_weights",
        "control": "his",
        "arms": {"his": "track_b/configs/his.json", "ours": "track_b/configs/ours.json"},
        "seeds": SEEDS,
        "timesteps": 4_000_000,
        "task_distribution": "task_wrapper/mixed_tasks.json",
        "train_args": SCRATCH_ARGS,
        "test": {"first_seed": 40_000, "episodes": 300},
    },
    "b2": {
        "question": "Our reward function trained success first (2M steps success only, then 2M of c1w0t4).",
        "iv": "training_order",
        "arms": {"r1": "track_b/configs/success_only.json", "r2": "track_b/configs/ours.json"},
        "seeds": SEEDS,
        "timesteps": 2_000_000,  # Per round; 4M in all, as in B1.
        "task_distribution": "task_wrapper/mixed_tasks.json",
        "train_args": SCRATCH_ARGS,
        # Marcos's conservative schedule falls linearly 3e-5 -> 1e-5 over a run; split at its 2M value (2e-5),
        # B2 has B1's learning rate at every step.
        "rounds": {
            "r1": {"learning_rate": (3e-5, 2e-5), "iv_value": "success_first: round 1 of 2 (success only)"},
            "r2": {"learning_rate": (2e-5, 1e-5), "init_from": "r1", "control": ("b1", "ours"),
                   "iv_value": "success_first: round 2 of 2 (c1w0t4)"},
        },
        "test": {"first_seed": 41_000, "episodes": 300, "runs": (("b2", "r2"), ("b1", "ours"), ("b1", "his"))},
        "comparisons": ((("b2", "r2"), ("b1", "ours")), (("b2", "r2"), ("b1", "his"))),
        "labels": {("b2", "r2"): "ours, success first (B2)", ("b1", "ours"): "ours (B1)", ("b1", "his"): "his (B1)"},
        # Learning curves: one line per group; a group's runs are drawn end to end (step offsets).
        "curves": (("his (B1)", (("b1", "his", 0),)), ("ours (B1)", (("b1", "ours", 0),)),
                   ("ours, success first (B2)", (("b2", "r1", 0), ("b2", "r2", 2_000_000)))),
        "short_labels": {"his (B1)": "his", "ours (B1)": "ours B1", "ours, success first (B2)": "B2"},
        "round_switch": 2_000_000,
    },
    "b3": {
        "question": "B2 with practice starts in round 1 (half of round 1's episodes start with ego next to its car).",
        "iv": "round_1_start_states",
        "arms": {"r1": "track_b/configs/success_only.json", "r2": "track_b/configs/ours.json"},
        "seeds": SEEDS,
        "timesteps": 2_000_000,  # Per round, as B2.
        "task_distribution": "task_wrapper/mixed_tasks.json",
        "train_args": SCRATCH_ARGS,
        "rounds": {
            "r1": {"learning_rate": (3e-5, 2e-5), "task_distribution": "track_b/configs/mixed_tasks_practice.json",
                   "control": ("b2", "r1"), "iv_value": "practice_starts: round 1 of 2 (success only, 50% practice starts)"},
            "r2": {"learning_rate": (2e-5, 1e-5), "init_from": "r1", "control": ("b2", "r2"),
                   "iv_value": "practice_starts: round 2 of 2 (c1w0t4, natural starts)"},
        },
        "test": {"first_seed": 42_000, "episodes": 300, "runs": (("b3", "r2"), ("b2", "r2"), ("b1", "his"))},
        "comparisons": ((("b3", "r2"), ("b2", "r2")), (("b3", "r2"), ("b1", "his"))),
        "labels": {("b3", "r2"): "practice starts (B3)", ("b2", "r2"): "natural starts (B2)", ("b1", "his"): "his (B1)"},
        "curves": (("his (B1)", (("b1", "his", 0),)),
                   ("natural starts (B2)", (("b2", "r1", 0), ("b2", "r2", 2_000_000))),
                   ("practice starts (B3)", (("b3", "r1", 0), ("b3", "r2", 2_000_000)))),
        "short_labels": {"his (B1)": "his", "natural starts (B2)": "B2", "practice starts (B3)": "B3"},
        "round_switch": 2_000_000,
    },
    "b4": {
        "question": "B3 with its practice starts placed where a task ends, instead of uniformly near the car.",
        "iv": "practice_start_placement",
        "arms": {"r1": "track_b/configs/success_only.json", "r2": "track_b/configs/ours.json"},
        "seeds": SEEDS,
        "timesteps": 2_000_000,  # Per round, as B2 and B3.
        "task_distribution": "task_wrapper/mixed_tasks.json",
        "train_args": SCRATCH_ARGS,
        "rounds": {
            "r1": {"learning_rate": (3e-5, 2e-5), "task_distribution": "track_b/configs/mixed_tasks_task_end.json",
                   "control": ("b3", "r1"),
                   "iv_value": "practice_start_placement: task_end, round 1 of 2 (success only, 50% practice starts)"},
            "r2": {"learning_rate": (2e-5, 1e-5), "init_from": "r1", "control": ("b3", "r2"),
                   "iv_value": "practice_start_placement: task_end, round 2 of 2 (c1w0t4, natural starts)"},
        },
        "test": {"first_seed": 43_000, "episodes": 300, "runs": (("b4", "r2"), ("b3", "r2"), ("b1", "his"))},
        "comparisons": ((("b4", "r2"), ("b3", "r2")), (("b4", "r2"), ("b1", "his"))),
        "labels": {("b4", "r2"): "task-end starts (B4)", ("b3", "r2"): "uniform starts (B3)", ("b1", "his"): "his (B1)"},
        "curves": (("his (B1)", (("b1", "his", 0),)),
                   ("uniform starts (B3)", (("b3", "r1", 0), ("b3", "r2", 2_000_000))),
                   ("task-end starts (B4)", (("b4", "r1", 0), ("b4", "r2", 2_000_000)))),
        "short_labels": {"his (B1)": "his", "uniform starts (B3)": "B3", "task-end starts (B4)": "B4"},
        "round_switch": 2_000_000,
    },
}


def run_name(stage, arm, seed):
    return f"trackb_{stage}_{arm}_seed{seed}"


def runs(stage):
    spec = STAGES[stage]
    return [(arm, seed, run_name(stage, arm, seed)) for arm in spec["arms"] for seed in spec["seeds"]]


def round_settings(stage, arm):
    return STAGES[stage].get("rounds", {}).get(arm, {})


def test_runs(stage):
    """(stage, arm) pairs whose final models are tested on this stage's fresh range."""
    spec = STAGES[stage]
    return tuple(spec["test"].get("runs", tuple((stage, arm) for arm in spec["arms"])))


def comparisons(stage):
    """(treatment, control) pairs of (stage, arm), compared seed by seed."""
    spec = STAGES[stage]
    if "comparisons" in spec:
        return tuple(spec["comparisons"])
    return tuple(((stage, arm), (stage, spec["control"])) for arm in spec["arms"] if arm != spec["control"])


def label(stage, key):
    return STAGES[stage].get("labels", {}).get(key, key[1])


def curve_groups(stage):
    spec = STAGES[stage]
    if "curves" in spec:
        return tuple(spec["curves"])
    return tuple((arm, ((stage, arm, 0),)) for arm in spec["arms"])


def run_dir(name):
    return ROOT / "task_wrapper/results" / name


def model_path(name):
    return ROOT / "task_wrapper/models" / f"{name}.zip"
