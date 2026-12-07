"""Train every setup that is not finished yet, two at a time, then test them all and write the table.

    python -B -m crosscheck.run_all
"""
import argparse
from datetime import datetime
import json
import os
import subprocess
import sys
import time

from crosscheck.evaluate import model_path
from crosscheck.setups import BASE_SEED, REPOSITORY, ROOT, SETUPS


def set_aside_unfinished(run):
    """An interrupted run cannot be resumed; keep its files under another name and start again."""
    directory = ROOT / "results" / run
    if directory.exists():
        status = directory / "run.json"
        if status.exists() and json.loads(status.read_text(encoding="utf-8"))["status"] == "running":
            raise SystemExit(f"{run} is marked as running. If it is not, move {directory} away and start again.")
        directory.rename(directory.with_name(f"{run}_unfinished_{datetime.now():%Y%m%d_%H%M%S}"))


def stop(process, status):
    """Stop one training run and its environment processes, and record that it was cut off."""
    try:
        process.wait(timeout=20)  # After Ctrl+C the run stops by itself.
    except subprocess.TimeoutExpired:
        if os.name == "nt":  # A virtual environment's python.exe is only a launcher: stop the whole tree.
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
        else:
            process.terminate()
        process.wait()
    if status.exists():
        record = json.loads(status.read_text(encoding="utf-8"))
        if record["status"] == "running":
            status.write_text(json.dumps({**record, "status": "interrupted"}, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setups", nargs="*", help="Default: all seven, in table order.")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--parallel", type=int, default=2, help="Runs at the same time (2 was fastest overall on 8 threads).")
    args = parser.parse_args()
    unknown = set(args.setups) - set(SETUPS)
    if unknown or args.parallel < 1:
        parser.error(f"Choose setups from {list(SETUPS)} and parallel >= 1.")
    waiting = [setup for setup in args.setups or SETUPS if model_path(setup, args.seed) is None]
    for setup in waiting:
        set_aside_unfinished(f"{setup}_seed{args.seed}")
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(f"To train: {waiting or 'nothing'}", flush=True)
    running, failed = {}, []
    try:
        while waiting or running:
            while waiting and len(running) < args.parallel:
                setup = waiting.pop(0)
                handle = (logs / f"{setup}_seed{args.seed}.log").open("w", encoding="utf-8")
                process = subprocess.Popen([sys.executable, "-B", "-u", "-m", "crosscheck.train", setup,
                                            "--seed", str(args.seed)], cwd=REPOSITORY, stdout=handle, stderr=handle)
                running[setup] = process, handle
                print(f"{datetime.now():%H:%M} started {setup} (log: {handle.name})", flush=True)
            time.sleep(2)
            for setup, (process, handle) in list(running.items()):
                if process.poll() is not None:
                    handle.close()
                    del running[setup]
                    failed += [setup] if process.returncode else []
                    print(f"{datetime.now():%H:%M} {'FAILED' if process.returncode else 'finished'} {setup}", flush=True)
    finally:
        for setup, (process, handle) in running.items():
            stop(process, ROOT / "results" / f"{setup}_seed{args.seed}" / "run.json")
            handle.close()
    subprocess.run([sys.executable, "-B", "-m", "crosscheck.evaluate", *args.setups, "--seed", str(args.seed)],
                   cwd=REPOSITORY, check=True)
    if failed:
        raise SystemExit(f"Failed: {failed}. See {logs}.")


if __name__ == "__main__":
    main()
