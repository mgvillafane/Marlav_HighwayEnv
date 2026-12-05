"""Paired comparison of a Track B stage: final-test table, per-task table, learning curves.

    python -B track_b/compare.py --stage b1            # needs every run's test file (track_b/test.py)
    python -B track_b/compare.py --stage b1 --curves   # learning curves only (works while runs are training)

Writes track_b/results/<stage>/comparison.md, comparison.json and learning_curves.png.
The replicate is the training seed: arms are compared by their per-seed differences (paired by seed), with a
paired t-test and 95% interval over seeds (baseline_dynamic_reach.grid.paired).
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline_dynamic_reach.grid import paired
from track_b.stages import RESULTS, STAGES, run_dir, run_name

# Validated with the dataviz skill's validator (categorical slots 1-2; orange is below 3:1, so the figure keeps a
# legend, direct labels and a line-style difference, and the notes carry the numbers as a table).
COLORS = {0: "#257de0", 1: "#f47230"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TASKS = ("front", "back", "left", "right", "pass_left", "pass_right", "static")


def test_metrics(name, first_seed):
    result = json.loads((run_dir(name) / f"test_{first_seed}.json").read_text())
    overall = result["summary"]["overall"]
    metrics = {"all_six_success": overall["success_rate"], "collision": overall["collision_rate"],
               "timeout": overall["timeout_rate"], "route_violation": overall["route_violation_rate"],
               "tasks_completed": overall["average_completed_tasks"]}
    for task in TASKS:
        metrics[f"task_{task}"] = result["task_summary"][task]["success_rate"]
    for kind in ("static", "dynamic"):
        metrics[f"goal_{kind}"] = result["goal_type_summary"][kind]["success_rate"]
    return metrics


def mean_kl(name):
    path = run_dir(name) / "progress.csv"
    if not path.exists():
        return None
    with path.open(newline="") as handle:
        values = [float(row["train/approx_kl"]) for row in csv.DictReader(handle) if row.get("train/approx_kl")]
    return statistics.fmean(values) if values else None


def fmt(value, percent=True):
    if value is None:
        return "–"
    return f"{100 * value:+.1f}" if percent else f"{value:+.2f}"


def table(stage):
    spec = STAGES[stage]
    control = spec["control"]
    treatment = next(arm for arm in spec["arms"] if arm != control)
    first_seed = spec["test"]["first_seed"]
    per_run = {(arm, seed): test_metrics(run_name(stage, arm, seed), first_seed)
               for arm in spec["arms"] for seed in spec["seeds"]}
    keys = list(next(iter(per_run.values())))
    rows, out = [], {}
    for key in keys:
        differences = [per_run[(treatment, s)][key] - per_run[(control, s)][key] for s in spec["seeds"]
                       if per_run[(treatment, s)][key] is not None and per_run[(control, s)][key] is not None]
        stats = paired(differences) if differences else None
        means = {arm: statistics.fmean(v for s in spec["seeds"] if (v := per_run[(arm, s)][key]) is not None)
                 for arm in spec["arms"]}
        out[key] = {"means": means, "per_seed": {f"{arm}_{s}": per_run[(arm, s)][key] for arm in spec["arms"]
                                                 for s in spec["seeds"]}, "paired": stats}
        percent = key != "tasks_completed"
        scale = 100 if percent else 1
        unit = "%" if percent else ""
        rows.append(f"| {key} | {means[control] * scale:.1f}{unit} | {means[treatment] * scale:.1f}{unit} | "
                    + " ".join(fmt(d, percent) for d in differences) + " | "
                    + (f"{fmt(stats['mean'], percent)} | [{fmt(stats['ci95'][0], percent)}, {fmt(stats['ci95'][1], percent)}]"
                       f" | {stats['p']:.3f} | {stats['ahead']}/{stats['n']} |" if stats else "– | – | – | – |"))
    kl = {arm: [mean_kl(run_name(stage, arm, s)) for s in spec["seeds"]] for arm in spec["arms"]}
    lines = [f"# {stage.upper()}: {spec['question']}", "",
             f"Final checkpoint of each run, {spec['test']['episodes']} deterministic test episodes on seeds "
             f"{first_seed:,}–{first_seed + spec['test']['episodes'] - 1:,}. Differences are `{treatment} − {control}` "
             f"per seed ({', '.join(map(str, spec['seeds']))}); percentage points except tasks completed.", "",
             f"| Measure | {control} (mean) | {treatment} (mean) | Per-seed differences | Mean difference | 95% interval | p (paired t) | {treatment} ahead |",
             "|---|---:|---:|---|---:|---|---:|---:|", *rows, "",
             "Mean `train/approx_kl` per update (the throttling check): "
             + "; ".join(f"{arm} " + ", ".join(f"{v:.1e}" if v is not None else "–" for v in values)
                         for arm, values in kl.items()), ""]
    (RESULTS / stage / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / stage / "comparison.json").write_text(json.dumps({"metrics": out, "approx_kl": kl}, indent=2) + "\n")
    print("\n".join(lines))


def monitoring_curve(name):
    points = []
    for path in run_dir(name).glob("evaluation_*.json"):
        suffix = path.stem.removeprefix("evaluation_")
        if suffix.isdigit():
            step = int(suffix)
        elif suffix == "before":
            step = 0
        else:
            continue
        overall = json.loads(path.read_text())["summary"]["overall"]
        points.append((step, overall))
    final = run_dir(name) / "evaluation.json"
    if final.exists():
        meta = json.loads((run_dir(name) / "run.json").read_text())
        points.append((meta.get("actual_timesteps", 0), json.loads(final.read_text())["summary"]["overall"]))
    return sorted(points, key=lambda p: p[0])


def training_curve(name, window=100_000):
    path = run_dir(name) / "training_episodes.csv"
    if not path.exists():
        return []
    bins = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            bins.setdefault(int(row["timesteps"]) // window, []).append(row)
    return [((b + 1) * window, {"success_rate": statistics.fmean(int(r["success"]) for r in rows),
                                "collision_rate": statistics.fmean(int(r["collision"]) for r in rows),
                                "timeout_rate": statistics.fmean(int(r["timeout"]) for r in rows),
                                "average_completed_tasks": statistics.fmean(float(r["completed_tasks"]) for r in rows)})
            for b, rows in sorted(bins.items())]


def curves(stage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spec = STAGES[stage]
    panels = (("success_rate", "All six tasks completed", True), ("collision_rate", "Episode ends in a collision", True),
              ("timeout_rate", "Episode ends in a timeout", True), ("average_completed_tasks", "Tasks completed (of 6)", False))
    sources = (("Monitoring (100 episodes, seeds 10,000–10,099, deterministic)", monitoring_curve),
               ("Training episodes (stochastic, 100k-step windows)", training_curve))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True)
    for row, (source_title, loader) in enumerate(sources):
        for col, (key, title, percent) in enumerate(panels):
            ax = axes[row, col]
            for index, arm in enumerate(spec["arms"]):
                color, style = COLORS[index], ("-", "--")[index]
                series = []
                for seed in spec["seeds"]:
                    points = loader(run_name(stage, arm, seed))
                    if not points:
                        continue
                    xs = [p[0] / 1e6 for p in points]
                    ys = [p[1][key] * (100 if percent else 1) for p in points]
                    ax.plot(xs, ys, color=color, linewidth=0.8, alpha=0.35, linestyle=style)
                    series.append(dict(zip(xs, ys)))
                common = sorted(set.intersection(*(set(s) for s in series))) if series else []
                if common:
                    mean = [statistics.fmean(s[x] for s in series) for x in common]
                    ax.plot(common, mean, color=color, linewidth=2, linestyle=style,
                            label=f"{arm} (mean of {len(series)} seeds)")
                    ax.annotate(arm, (common[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                                color=INK, fontsize=9, va="center")
            ax.set_title(title if row == 0 else "", fontsize=11, color=INK, loc="left")
            ax.grid(True, color=GRID, linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK_2, labelsize=9)
            if percent:
                ax.set_ylim(0, 100)
                ax.set_ylabel("% of episodes" if col == 0 else "", color=INK_2)
            if row == 1:
                ax.set_xlabel("Environment steps of this run (millions)", color=INK_2)
        axes[row, 0].annotate(source_title, (0, 1.12 if row == 0 else 1.04), xycoords="axes fraction",
                              fontsize=10, color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle(f"{stage.upper()}: {spec['question']}  Thin lines: single seeds.", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = RESULTS / stage / "learning_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white")
    print(f"Wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--curves", action="store_true", help="Learning curves only.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # The tables use the minus sign; Windows consoles default to cp1252.
    curves(args.stage)
    if not args.curves:
        table(args.stage)


if __name__ == "__main__":
    main()
