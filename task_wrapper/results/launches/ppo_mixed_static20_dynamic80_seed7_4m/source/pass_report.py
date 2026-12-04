"""Results for strict passing, including the controlled hyperparameter pilots."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_update_metrics(directory):
    rows = list(csv.DictReader((Path(directory) / "progress.csv").open(newline="")))
    return {key: [float(row[key]) for row in rows if row.get(key)]
            for key in ("train/approx_kl", "train/clip_fraction", "train/value_loss", "train/learning_rate")}


def pilot_comparison(root):
    records = {}
    for name, folder in (("original", "ppo_pass_pilot_original_side_seed7_20k"),
                         ("conservative", "ppo_pass_pilot_stable_side_seed7_20k")):
        directory = root / folder
        metrics = read_update_metrics(directory)
        record = {key: {"samples": len(values), "mean": float(np.mean(values)), "std": float(np.std(values)),
                        "max": max(values)} for key, values in metrics.items() if values}
        record["evaluation"] = json.loads((directory / "evaluation.json").read_text())["summary"]
        records[name] = record
    (root / "pass_hyperparameter_pilots.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def build_pass_report(directory):
    directory = Path(directory)
    meta = json.loads((directory / "run.json").read_text())
    before = json.loads((directory / "evaluation_before.json").read_text())["summary"]
    final = json.loads((directory / "evaluation.json").read_text())["summary"]
    best = json.loads((directory / "best_evaluation.json").read_text())
    assert meta["status"] == "trained" and meta["actual_timesteps"] == meta["requested_timesteps"]
    episodes = list(csv.DictReader((directory / "training_episodes.csv").open(newline="")))
    steps = np.array([int(row["timesteps"]) for row in episodes])
    def rolling(key):
        values = np.array([float(row[key]) for row in episodes])
        sums = np.r_[0, np.cumsum(values)]
        ends = np.arange(1, len(values) + 1)
        starts = np.maximum(0, ends - 100)
        return (sums[ends] - sums[starts]) / (ends - starts)
    evaluations = [(0, before)]
    for path in directory.glob("evaluation_*.json"):
        if path.stem.removeprefix("evaluation_").isdigit():
            evaluations.append((int(path.stem.split("_")[1]), json.loads(path.read_text())["summary"]))
    evaluations.append((meta["actual_timesteps"], final))
    evaluations.sort()
    logs = list(csv.DictReader((directory / "progress.csv").open(newline="")))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for key, label in (("success", "Full sequence success"), ("route_violation", "PASS lane violation"),
                       ("collision", "Collision")):
        axes[0, 0].plot(steps, 100 * rolling(key), label=label)
    axes[0, 0].set(title="Training: last 100 sampled episodes", xlabel="Additional decisions", ylabel="Percent", ylim=(0, 100))
    axes[0, 0].legend()
    for side in ("overall", "left", "right"):
        axes[0, 1].plot([x for x, _ in evaluations], [100 * s[side]["success_rate"] for _, s in evaluations], marker="o", label=side)
    axes[0, 1].set(title="Deterministic monitoring cases", xlabel="Additional decisions", ylabel="Strict sequence success (%)", ylim=(0, 105))
    axes[0, 1].legend()
    training_rows = [row for row in logs if row.get("train/approx_kl")]
    xs = [float(row.get("time/total_timesteps") or meta["actual_timesteps"]) for row in training_rows]
    axes[1, 0].plot(xs, [float(row["train/approx_kl"]) for row in training_rows], label="Approximate KL")
    axes[1, 0].axhline(.01, color="gray", linestyle="--", label="KL target 0.01")
    axes[1, 0].set(title="Policy update size", xlabel="Additional decisions", ylabel="Approximate KL")
    axes[1, 0].legend()
    axes[1, 1].plot(xs, [float(row["train/learning_rate"]) for row in training_rows])
    axes[1, 1].set(title="Learning-rate schedule", xlabel="Additional decisions", ylabel="Learning rate")
    fig.suptitle("BACK → SIDE → PASS on selected side → FRONT | conservative PPO")
    fig.savefig(directory / "training_summary.png", dpi=160)
    fig.savefig(directory / "training_summary.pdf")
    plt.close(fig)
    lines = ["# Strict PASS LEFT / PASS RIGHT: training result", "",
             f"Completed {meta['actual_timesteps']:,} additional decisions in {meta['training_seconds']/60:.1f} minutes, seed {meta['seed']}.", "",
             "Plan: BACK → LEFT/RIGHT → PASS LEFT/RIGHT → FRONT of car #1. PASS requires at least a 15 m lead "
             "while remaining in the chosen adjacent lane. Exiting that lane before PASS completes ends the episode "
             "with a -50 route-violation penalty. Actions are never masked. PASS does not require matching the target's "
             "speed; one 0.1 s decision beyond the clearance completes it. Other stages retain the 0.5 s hold and speed checks.", "",
             "The policy has 76 inputs: the original 69, five stage-progress entries and two persistent passing-side entries. "
             "Warm start: the previous best 750k sequence checkpoint. Actor and critic inputs are remapped by semantics; "
             "the old FRONT stage weights initialize PASS and FRONT, and the new side-input weights start at zero. "
             "Initial action/value equivalence was checked; the optimizer is reset.", "",
             "## Hyperparameters", "",
             "| Setting | Previous | Conservative run |", "| --- | ---: | ---: |",
             "| Learning rate | constant 1e-4 | linear 3e-5 → 1e-5 |",
             "| Rollout transitions | 1,000 | 4,000 |", "| Minibatch | 250 | 500 |",
             "| Epochs | 5 | 3 |", "| Clip range | 0.2 | 0.1 |", "| Target KL | none | 0.01 |",
             "| Actor/critic dropout | 0.05 | 0 |", "",
             "The previous learning rate was constant: its fluctuations were in performance/loss curves. "
             "The changes target smaller, less variable updates; raw training and deterministic evaluation are shown separately. "
             "[SB3 PPO parameter definitions](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).", "",
             "## Paired monitoring evaluation", "",
             "100 scenarios, seeds 10000–10099, 50 LEFT and 50 RIGHT. All policies below are evaluated on the NEW strict task. "
             "The older 78% three-stage result measured a different success condition and is not a direct comparison.", "",
             "| Policy | Success | LEFT | RIGHT | Collision | Route violation | Timeout |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, summary in (("Before training", before), (f"Best ({best['step']:,})", best["summary"]), ("Final 1M", final)):
        s = summary["overall"]
        lines.append(f"| {label} | {s['success_rate']:.0%} | {summary['left']['success_rate']:.0%} | {summary['right']['success_rate']:.0%} | "
                     f"{s['collision_rate']:.0%} | {s['route_violation_rate']:.0%} | {s['timeout_rate']:.0%} |")
    lines += ["", "The best checkpoint is selected using monitoring cases; it is retained separately from the final model.", ""]
    if (directory / "holdout.json").exists():
        lines += ["## Independent evaluation", "", "100 further paired scenarios, seeds 20000–20099, unused in checkpoint selection.", "",
                  "| Policy | Success | LEFT | RIGHT | Collision | Route violation | Timeout |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label, filename in (("Before", "holdout_before.json"), ("Best", "holdout_best.json"), ("Final 1M", "holdout.json")):
            if not (directory / filename).exists():
                continue
            stats = json.loads((directory / filename).read_text())["summary"]
            s = stats["overall"]
            lines.append(f"| {label} | {s['success_rate']:.0%} | {stats['left']['success_rate']:.0%} | {stats['right']['success_rate']:.0%} | "
                         f"{s['collision_rate']:.0%} | {s['route_violation_rate']:.0%} | {s['timeout_rate']:.0%} |")
    try:
        pilots = pilot_comparison(directory.parent)
    except FileNotFoundError:
        pilots = None
    if pilots:
        lines += ["", "## Controlled 20k pilots on the same strict task", "",
                  "Same source weights, seed and tasks. Each setting bundle has one pilot; this is a short check, "
                  "not a multi-seed hyperparameter study. The number of PPO updates differs because rollout sizes differ.", "",
                  "| Settings | Mean approximate KL | Max KL | Mean clip fraction | Final success (20 cases) |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for name, p in pilots.items():
            lines.append(f"| {name} | {p['train/approx_kl']['mean']:.5f} | {p['train/approx_kl']['max']:.5f} | "
                         f"{p['train/clip_fraction']['mean']:.3f} | {p['evaluation']['overall']['success_rate']:.0%} |")
    lines += ["", "## Artifacts", "", "- [Live TensorBoard](http://127.0.0.1:6022/live)",
              "- [Plots](training_summary.png), [PDF](training_summary.pdf), [configuration](run.json)",
              "- [Final LEFT example](videos/left/sequence.mp4), [final RIGHT example](videos/right/sequence.mp4)",
              "- [Best-checkpoint LEFT example](videos/best_left/sequence.mp4)", "",
              "Replays use the fixed seed-7, center-lane, 15 m/s target scenario; they are examples, not success-rate estimates.", ""]
    (directory / "TRAINING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"before": before, "final": final, "best_step": best["step"]}, indent=2), flush=True)
