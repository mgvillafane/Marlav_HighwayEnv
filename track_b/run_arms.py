"""Launch every training run of a Track B stage with Marcos's task_wrapper.train, and wait for them.

    python -B track_b/run_arms.py --stage b1            # launch all runs in parallel, wait, report
    python -B track_b/run_arms.py --stage b1 --status   # last progress line of each run
    python -B track_b/run_arms.py --stage b1 --only ours --seeds 7   # a subset (e.g. a restart)

Each run's stdout/stderr go to track_b/results/<stage>/<run>.log/.err; launch.json records the command lines.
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

from track_b.stages import RESULTS, ROOT, STAGES, model_path, run_dir, runs


def command(stage, arm, seed, name):
    spec = STAGES[stage]
    control = None if arm == spec["control"] else f"trackb_{stage}_{spec['control']}_seed{seed}"
    args = [sys.executable, "-B", "-u", "-m", "task_wrapper.train", "--run-name", name,
            "--from-scratch", "--config-from", spec["arms"][arm],
            "--task-distribution", spec["task_distribution"],
            "--timesteps", str(spec["timesteps"]), "--seed", str(seed), *spec["train_args"],
            "--iv", spec["iv"], "--iv-value", arm]
    return args + (["--control-run", control] if control else [])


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
    processes, record = {}, []
    for arm, seed, name in selected:
        args = command(stage, arm, seed, name)
        with (out / f"{name}.log").open("w") as stdout, (out / f"{name}.err").open("w") as stderr:
            processes[name] = subprocess.Popen(args, cwd=ROOT, env=environment, stdout=stdout, stderr=stderr)
        record.append({"run": name, "arm": arm, "seed": seed, "pid": processes[name].pid, "command": args[1:]})
        time.sleep(2)  # Stagger the SubprocVecEnv spawns.
    launch_file = out / "launch.json"
    previous = json.loads(launch_file.read_text()) if launch_file.exists() else []
    previous.append({"launched_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
                     "python": sys.executable, "stage": stage, "question": STAGES[stage]["question"],
                     "runs": record})
    launch_file.write_text(json.dumps(previous, indent=2) + "\n")
    print(f"Launched {len(processes)} runs of stage {stage}; logs in {out}", flush=True)
    failed = []
    while processes:
        time.sleep(30)
        for name, process in list(processes.items()):
            code = process.poll()
            if code is not None:
                print(f"{datetime.now():%H:%M} {name} finished with exit code {code}", flush=True)
                if code:
                    failed.append(name)
                del processes[name]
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
