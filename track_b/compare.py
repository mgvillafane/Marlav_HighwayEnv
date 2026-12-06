"""Paired comparison of a Track B stage: final-test table, per-task table, learning curves.

    python -B track_b/compare.py --stage b1            # needs every run's test file (track_b/test.py)
    python -B track_b/compare.py --stage b1 --curves   # learning curves only (works while runs are training)
    python -B track_b/compare.py --stage b2            # B2 against B1's ours and his (stages.py `comparisons`)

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
from track_b.stages import RESULTS, STAGES, comparisons, curve_groups, label, run_dir, run_name, test_runs

# Validated with the dataviz skill's validator (categorical slots 1-2; orange is below 3:1, so the figure keeps a
# legend, direct labels and a line-style difference, and the notes carry the numbers as a table).
COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}  # Slots 1-3; aqua also needs labels (contrast WARN).
STYLES = ("-", "--", "-.")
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
    seeds = spec["seeds"]
    first_seed = spec["test"]["first_seed"]
    per_run = {(key, s): test_metrics(run_name(*key, s), first_seed) for key in test_runs(stage) for s in seeds}
    keys = list(next(iter(per_run.values())))
    pairs = comparisons(stage)
    single = len(pairs) == 1
    sections, out = [], {}
    for treatment, control in pairs:
        t_label, c_label = label(stage, treatment), label(stage, control)
        rows, metrics = [], {}
        for key in keys:
            differences = [per_run[(treatment, s)][key] - per_run[(control, s)][key] for s in seeds
                           if per_run[(treatment, s)][key] is not None and per_run[(control, s)][key] is not None]
            stats = paired(differences) if differences else None
            means = {name: statistics.fmean(v for s in seeds if (v := per_run[(arm, s)][key]) is not None)
                     for name, arm in ((c_label, control), (t_label, treatment))}
            metrics[key] = {"means": means, "per_seed": {f"{name}_{s}": per_run[(arm, s)][key]
                                                          for name, arm in ((c_label, control), (t_label, treatment))
                                                          for s in seeds}, "paired": stats}
            percent = key != "tasks_completed"
            scale = 100 if percent else 1
            unit = "%" if percent else ""
            rows.append(f"| {key} | {means[c_label] * scale:.1f}{unit} | {means[t_label] * scale:.1f}{unit} | "
                        + " ".join(fmt(d, percent) for d in differences) + " | "
                        + (f"{fmt(stats['mean'], percent)} | [{fmt(stats['ci95'][0], percent)}, {fmt(stats['ci95'][1], percent)}]"
                           f" | {stats['p']:.3f} | {stats['ahead']}/{stats['n']} |" if stats else "– | – | – | – |"))
        out[f"{t_label} - {c_label}"] = metrics
        sections += ([] if single else [f"## `{t_label}` − `{c_label}`", ""]) + [
            f"| Measure | {c_label} (mean) | {t_label} (mean) | Per-seed differences | Mean difference | 95% interval | p (paired t) | {t_label} ahead |",
            "|---|---:|---:|---|---:|---|---:|---:|", *rows, ""]
    kl = {}
    for group, members in curve_groups(stage):
        for index, (run_stage, arm, _) in enumerate(members):
            name = group if len(members) == 1 else f"{group} round {index + 1}"
            kl[name] = [mean_kl(run_name(run_stage, arm, s)) for s in seeds]
    difference_text = (f"`{label(stage, pairs[0][0])} − {label(stage, pairs[0][1])}`" if single
                       else "`treatment − control`")
    lines = [f"# {stage.upper()}: {spec['question']}", "",
             f"Final checkpoint of each run, {spec['test']['episodes']} deterministic test episodes on seeds "
             f"{first_seed:,}–{first_seed + spec['test']['episodes'] - 1:,}. Differences are {difference_text} "
             f"per seed ({', '.join(map(str, seeds))}); percentage points except tasks completed.", "",
             *sections,
             "Mean `train/approx_kl` per update (the throttling check): "
             + "; ".join(f"{name} " + ", ".join(f"{v:.1e}" if v is not None else "–" for v in values)
                         for name, values in kl.items()), ""]
    (RESULTS / stage / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {"metrics": out[next(iter(out))]} if single else {"comparisons": out}
    (RESULTS / stage / "comparison.json").write_text(json.dumps({**payload, "approx_kl": kl}, indent=2) + "\n")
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
            # Windows are (k * window, (k + 1) * window], so an episode ending exactly at the last step joins the
            # last full window instead of making a one-episode window of its own.
            bins.setdefault((int(row["timesteps"]) - 1) // window, []).append(row)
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
            if spec.get("round_switch"):
                ax.axvline(spec["round_switch"] / 1e6, color=AXIS, linewidth=1, linestyle=":")
            end_labels = []
            for index, (group, members) in enumerate(curve_groups(stage)):
                color, style = COLORS[index], STYLES[index]
                series = []
                for seed in spec["seeds"]:
                    points = []
                    for run_stage, arm, offset in members:
                        points += [(step + offset, values) for step, values in loader(run_name(run_stage, arm, seed))]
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
                            label=f"{group} (mean of {len(series)} seeds)")
                    end_labels.append([mean[-1], common[-1], spec.get("short_labels", {}).get(group, group)])
            # Direct labels at the line ends, pushed apart so that close lines keep readable labels.
            gap = 0.07 * (100 if percent else max((y for y, _, _ in end_labels), default=1) * 1.15)
            end_labels.sort()
            for previous, current in zip(end_labels, end_labels[1:]):
                current[0] = max(current[0], previous[0] + gap)
            for y, x, text in end_labels:
                ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", color=INK, fontsize=9,
                            va="center", annotation_clip=False)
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
                ax.set_xlabel("Environment steps (millions)", color=INK_2)
        axes[row, 0].annotate(source_title, (0, 1.12 if row == 0 else 1.04), xycoords="axes fraction",
                              fontsize=10, color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=10, labelcolor=INK)
    note = (f"  Dotted line: round 2 starts at {spec['round_switch'] / 1e6:g}M." if spec.get("round_switch") else "")
    fig.suptitle(f"{stage.upper()}: {spec['question']}  Thin lines: single seeds.{note}", x=0.01, ha="left",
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
