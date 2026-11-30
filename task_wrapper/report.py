"""Build the sequence-training report and plots from saved measurements."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from task_wrapper.demo import ROOT


def build_report(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "run.json").read_text())
    if metadata["environment"]["goal_config"].get("pass_task"):
        from task_wrapper.pass_report import build_pass_report
        return build_pass_report(directory)
    before = json.loads((directory / "evaluation_before.json").read_text())["summary"]
    after = json.loads((directory / "evaluation.json").read_text())["summary"]
    best = json.loads((directory / "best_evaluation.json").read_text())
    episodes = list(csv.DictReader((directory / "training_episodes.csv").open(newline="")))
    steps = np.array([int(row["timesteps"]) for row in episodes])
    successes = np.array([int(row["success"]) for row in episodes])
    collisions = np.array([int(row["collision"]) for row in episodes])
    completed = np.array([int(row["completed_tasks"]) for row in episodes])
    assert metadata["status"] == "trained" and metadata["actual_timesteps"] == metadata["requested_timesteps"]
    assert max(steps) <= metadata["actual_timesteps"]
    observations = []
    periodic = [path for path in directory.glob("evaluation_*.json")
                if path.stem.removeprefix("evaluation_").isdigit()]
    for path in [directory / "evaluation_before.json", *periodic,
                 directory / "evaluation.json"]:
        result = json.loads(path.read_text())
        if path.stem == "evaluation_before":
            step = 0
        elif path.stem == "evaluation":
            step = metadata["actual_timesteps"]
        else:
            step = int(path.stem.split("_")[1])
        observations.append((step, result["summary"]))
    observations.sort(key=lambda pair: pair[0])
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    def rolling(values):
        sums = np.r_[0, np.cumsum(values)]
        ends = np.arange(1, len(values) + 1)
        starts = np.maximum(0, ends - 100)
        return (sums[ends] - sums[starts]) / (ends - starts)
    axes[0, 0].plot(steps, 100 * rolling(successes), label="Sequence success", color="#127B85")
    axes[0, 0].plot(steps, 100 * rolling(collisions), label="Collision", color="#C35944", alpha=.8)
    axes[0, 0].set(title="Training: sampled actions, last 100 episodes", xlabel="Additional PPO decisions", ylabel="Percent", ylim=(0, 100))
    axes[0, 0].legend()
    for side, color in (("overall", "#127B85"), ("left", "#7A64B1"), ("right", "#D09431")):
        axes[0, 1].plot([point[0] for point in observations],
                        [100 * point[1][side]["success_rate"] for point in observations],
                        marker="o", label=side.title(), color=color)
    axes[0, 1].set(title="Deterministic evaluation: fixed monitoring cases", xlabel="Additional PPO decisions", ylabel="Sequence success (%)", ylim=(0, 100))
    axes[0, 1].legend()
    x = np.arange(3)
    for offset, summary, label, color in ((-.18, before, "Before", "#93A6B2"),
                                          (.18, after, "Final 1M", "#127B85")):
        axes[1, 0].bar(x + offset, [100 * summary["overall"][stage + "_completion_rate"]
                                    for stage in ("back", "side", "front")], width=.36, label=label, color=color)
    axes[1, 0].set(title="Cumulative stage completion on monitoring cases", xticks=x, xticklabels=["BACK", "SIDE", "FRONT / full plan"], ylabel="Percent", ylim=(0, 105))
    axes[1, 0].legend()
    axes[1, 1].plot(steps, rolling(completed), color="#7A64B1")
    axes[1, 1].set(title="Training: completed stages, last 100 episodes", xlabel="Additional PPO decisions", ylabel="Stages completed", ylim=(0, 3))
    fig.suptitle("BACK → LEFT/RIGHT → FRONT of car #1 | warm start + 1M decisions", fontsize=14)
    fig.savefig(directory / "training_summary.png", dpi=160)
    fig.savefig(directory / "training_summary.pdf")
    plt.close(fig)
    lines = ["# Sequential overtaking: 1M-step result", "",
             f"Completed {metadata['actual_timesteps']:,} additional PPO decisions in "
             f"{metadata['training_seconds'] / 60:.1f} minutes, training seed {metadata['seed']}.", "",
             "Initialized from the final 2M full-guidance model. Actor and critic weights were retained; "
             "four stage-progress inputs were added with zero weights (69 → 73 inputs). "
             "Initial action probabilities and value estimates were verified unchanged. "
             "The optimizer was reset for the expanded input layers.", "",
             "Each episode samples BACK → LEFT or RIGHT → FRONT of car #1. The side is uniform, "
             "the target lane is sampled from legal lanes for that side, ego's lane and traffic speed are randomized, "
             "and the shared deadline is 60 seconds. The saved reward, position/speed tolerances, "
             "0.5-second holds and 0.3-second hold grace are retained.", "",
             "Passing-side limitation: LEFT/RIGHT labels identify the required side-slot visit. "
             "The subsequent FRONT task allows either passing route. In the fixed 750k LEFT example, "
             "the policy visits LEFT, returns behind the target, and passes on RIGHT. "
             "Sequence success therefore does not establish a left-side overtake.", "",
             "## Paired deterministic monitoring evaluation", "",
             "100 scenarios, seeds 10000–10099, 50 explicit LEFT plans and 50 RIGHT plans; "
             "the same scenarios before and after training. Percentages below refer to whole sequences.", "",
             "| Policy | Overall success | LEFT | RIGHT | Collision | Timeout |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, summary in (("Before training", before), (f"Best monitored ({best['step']:,})", best["summary"]),
                           ("Final at 1M", after)):
        overall = summary["overall"]
        lines.append(f"| {label} | {overall['success_rate']:.0%} | {summary['left']['success_rate']:.0%} | "
                     f"{summary['right']['success_rate']:.0%} | {overall['collision_rate']:.0%} | {overall['timeout_rate']:.0%} |")
    lines += ["", f"Best monitored checkpoint: {best['step']:,} additional steps, "
              f"{best['summary']['overall']['success_rate']:.0%} success and "
              f"{best['summary']['overall']['collision_rate']:.0%} collisions. Selection used these same monitoring "
              "cases and is not an independent test. The final result above always uses the 1M checkpoint.", "",
              "| Stage reached | Before | Final at 1M |", "| --- | ---: | ---: |"]
    if after["overall"]["success_rate"] < best["summary"]["overall"]["success_rate"]:
        # State the observed regression explicitly; training success and the
        # deterministic final policy are different measurements.
        marker = lines.index("| Stage reached | Before | Final at 1M |")
        lines[marker:marker] = ["The final policy regressed from the best monitored checkpoint. "
                              "The earlier checkpoint is retained separately; it has not been substituted "
                              "for the requested final 1M-step model.", ""]
    for stage in ("back", "side", "front"):
        key = stage + "_completion_rate"
        lines.append(f"| {stage.upper()} | {before['overall'][key]:.0%} | {after['overall'][key]:.0%} |")
    holdout = directory / "holdout.json"
    if holdout.exists():
        result = json.loads(holdout.read_text())
        source = json.loads((directory / "holdout_before.json").read_text())
        lines += ["", "## Independent paired scenarios", "",
                  f"{result['episodes']} additional scenarios starting at seed {result['first_seed']}, "
                  "unused in checkpoint selection. Same scenario seeds, alternating explicit passing sides.", "",
                  "| Policy | Success | Collision | Timeout |", "| --- | ---: | ---: | ---: |"]
        records = [("Before training", source)]
        best_holdout = directory / "holdout_best.json"
        if best_holdout.exists():
            records.append((f"Best monitored ({best['step']:,})", json.loads(best_holdout.read_text())))
        records.append(("Final at 1M", result))
        for label, record in records:
            stats = record["summary"]["overall"]
            lines.append(f"| {label} | {stats['success_rate']:.0%} | {stats['collision_rate']:.0%} | {stats['timeout_rate']:.0%} |")
    lines += ["", "## Artifacts", "", "- [Live TensorBoard](http://127.0.0.1:6021/live)",
              "- [Training and evaluation plots](training_summary.png), [PDF](training_summary.pdf)",
              "- [Run configuration](run.json), [training episode CSV](training_episodes.csv)",
              "- [Before evaluation](evaluation_before.json), [final evaluation](evaluation.json)",
              "- [LEFT example](videos/left/sequence.mp4), [RIGHT example](videos/right/sequence.mp4)", "",
              "Training curves use sampled actions and changing policies. Evaluation uses deterministic actions. "
              "The videos use fixed demonstration scenarios, not a success-rate estimate. "
              "All stage events and per-episode evaluation outcomes are saved.", ""]
    if (directory / "videos/best_left/sequence.mp4").exists():
        lines += [f"[Separate LEFT replay of the best {best['step']:,}-step checkpoint](videos/best_left/sequence.mp4).", ""]
    (directory / "TRAINING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"before": before, "final": after, "best_step": best["step"],
                      "training_seconds": metadata["training_seconds"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="ppo_sequence_overtake_seed7_1m")
    args = parser.parse_args()
    build_report(ROOT / "task_wrapper/results" / args.run)
