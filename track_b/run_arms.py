"""Launch every training run of a Track B stage with Marcos's task_wrapper.train, and wait for them.

    python -B track_b/run_arms.py --stage b1            # launch all runs in parallel, wait, report
    python -B track_b/run_arms.py --stage b1 --status   # last progress line of each run
    python -B track_b/run_arms.py --stage b1 --only ours --seeds 7   # a subset (e.g. a restart)

Each run's stdout/stderr go to track_b/results/<stage>/<run>.log/.err; launch.json records the command lines.
An arm with `init_from` (stages.py `rounds`) starts from that arm's final model of the same seed, as soon as
that run has finished training; if it failed, the dependent run is not started.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from track_b.stages import RESULTS, ROOT, STAGES, model_path, round_settings, run_dir, run_name, runs


def parent_run(stage, arm, seed):
    """The run whose final model this run starts from, or None for a run from scratch."""
    parent = round_settings(stage, arm).get("init_from")
    return run_name(stage, parent, seed) if parent else None


def control_run(stage, arm, seed):
    settings, spec = round_settings(stage, arm), STAGES[stage]
    if "control" in settings:
        return run_name(*settings["control"], seed)
    if "control" in spec and arm != spec["control"]:
        return run_name(stage, spec["control"], seed)
    return None


def command(stage, arm, seed, name):
    spec, settings = STAGES[stage], round_settings(stage, arm)
    parent = parent_run(stage, arm, seed)
    start = (["--init-model", model_path(parent).relative_to(ROOT).as_posix()] if parent else ["--from-scratch"])
    args = [sys.executable, "-B", "-u", "-m", "task_wrapper.train", "--run-name", name,
            *start, "--config-from", spec["arms"][arm],
            "--task-distribution", settings.get("task_distribution", spec["task_distribution"]),
            "--timesteps", str(spec["timesteps"]), "--seed", str(seed), *spec["train_args"]]
    if "learning_rate" in settings:
        initial, final = settings["learning_rate"]
        args += ["--learning-rate", repr(initial), "--final-learning-rate", repr(final)]
    args += ["--iv", spec["iv"], "--iv-value", settings.get("iv_value", arm)]
    control = control_run(stage, arm, seed)
    return args + (["--control-run", control] if control else [])


def trained(name):
    meta = run_dir(name) / "run.json"
    return model_path(name).exists() and meta.exists() and json.loads(meta.read_text())["status"] == "trained"


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def status(stage):
    for arm, seed, name in runs(stage):
        log = RESULTS / stage / f"{name}.log"
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
        progress = next((line for line in reversed(lines) if "steps; last 100" in line), "no progress yet")
        meta = run_dir(name) / "run.json"
        state = json.loads(meta.read_text())["status"] if meta.exists() else "not started"
        print(f"{name:32s} {state:20s} {progress}")


def launch(stage, selected):
    out = RESULTS / stage
    out.mkdir(parents=True, exist_ok=True)
    for _, _, name in selected:
        if run_dir(name).exists() or model_path(name).exists():
            sys.exit(f"{name} already exists; results are never overwritten.")
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    launch_file = out / "launch.json"
    launches = json.loads(launch_file.read_text()) if launch_file.exists() else []
    entry = {"launched_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
             "python": sys.executable, "stage": stage, "question": STAGES[stage]["question"], "runs": []}
    launches.append(entry)
    processes, pending, failed = {}, list(selected), []

    def start_ready():
        started = 0
        for arm, seed, name in list(pending):
            parent = parent_run(stage, arm, seed)
            if parent in failed:
                print(f"{datetime.now():%H:%M} {name} not started: {parent} failed", flush=True)
                failed.append(name)
                pending.remove((arm, seed, name))
                continue
            if parent and (parent in processes or not trained(parent)):
                continue
            args = command(stage, arm, seed, name)
            with (out / f"{name}.log").open("w") as stdout, (out / f"{name}.err").open("w") as stderr:
                processes[name] = subprocess.Popen(args, cwd=ROOT, env=environment, stdout=stdout, stderr=stderr)
            entry["runs"].append({"run": name, "arm": arm, "seed": seed, "pid": processes[name].pid,
                                  "started_utc": datetime.now(timezone.utc).isoformat(), "command": args[1:]})
            launch_file.write_text(json.dumps(launches, indent=2) + "\n")
            pending.remove((arm, seed, name))
            started += 1
            print(f"{datetime.now():%H:%M} started {name}", flush=True)
            time.sleep(2)  # Stagger the SubprocVecEnv spawns.
        return started

    start_ready()
    print(f"Launched {len(processes)} runs of stage {stage} ({len(pending)} waiting for their first round); "
          f"logs in {out}", flush=True)
    while processes or pending:
        if not processes:
            start_ready()
            if not processes:  # Nothing running and nothing startable: report what is left and stop.
                if pending:
                    print(f"Not started, first round not trained: {[name for _, _, name in pending]}", flush=True)
                    failed.extend(name for _, _, name in pending)
                break
        time.sleep(30)
        for name, process in list(processes.items()):
            code = process.poll()
            if code is not None:
                print(f"{datetime.now():%H:%M} {name} finished with exit code {code}", flush=True)
                if code:
                    failed.append(name)
                del processes[name]
        start_ready()
    print("All runs finished." + (f" FAILED: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--only", help="Launch only this arm.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Launch only these seeds.")
    args = parser.parse_args()
    if args.status:
        return status(args.stage)
    selected = [(arm, seed, name) for arm, seed, name in runs(args.stage)
                if (args.only is None or arm == args.only) and (args.seeds is None or seed in args.seeds)]
    if not selected:
        sys.exit("Nothing selected.")
    sys.exit(launch(args.stage, selected))


if __name__ == "__main__":
    main()
