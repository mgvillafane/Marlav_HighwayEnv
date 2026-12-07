"""Test trained models on the fixed 100-episode test set (25 per goal), then refresh the table.

    python -B -m crosscheck.evaluate            # every finished model that has no test result yet
    python -B -m crosscheck.evaluate mdreward   # only these setups
"""
import argparse
import json

from stable_baselines3 import PPO
import torch

from crosscheck.compare import write_comparison
from crosscheck.environment import CrosscheckEnv
from crosscheck.episodes import FIRST_TEST_SEED, TEST_SET, run_episodes, save
from crosscheck.rllib_ppo import RLlibStylePPO
from crosscheck.setups import BASE_MODEL, BASE_SEED, REPOSITORY, ROOT, SETUPS, environment_for


def model_path(setup, seed):
    if setup == "base" and seed == BASE_SEED:
        return BASE_MODEL  # Already trained: the existing 1.5M run.
    run = ROOT / "results" / f"{setup}_seed{seed}" / "run.json"
    finished = run.exists() and json.loads(run.read_text(encoding="utf-8"))["status"] == "trained"
    return ROOT / "models" / f"{setup}_seed{seed}.zip" if finished else None


def test(setup, seed):
    path = model_path(setup, seed)
    if path is None:
        return print(f"{setup}_seed{seed}: not trained yet", flush=True)
    directory = ROOT / "results" / f"{setup}_seed{seed}"
    if (directory / "test_sampled.json").exists():
        return print(f"{setup}_seed{seed}: already tested", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    algorithm = RLlibStylePPO if SETUPS[setup].get("ppo") == "rllib" else PPO
    model = algorithm.load(path, device="cpu")
    env = CrosscheckEnv(**environment_for(setup))
    try:
        for mode in ("deterministic", "sampled"):
            summary = save(directory, f"test_{mode}", run_episodes(env, model, TEST_SET, mode == "deterministic"),
                           setup=setup, seed=seed, model=path.relative_to(REPOSITORY).as_posix(),
                           timesteps=model.num_timesteps, first_test_seed=FIRST_TEST_SEED)
            print(f"{setup}_seed{seed} {mode}: success {summary['success']}/100, crash {summary['crash']}, "
                  f"timeout {summary['timeout']}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setups", nargs="*", help="Default: all seven.")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    args = parser.parse_args()
    unknown = set(args.setups) - set(SETUPS)
    if unknown:
        parser.error(f"Unknown setups {sorted(unknown)}; choose from {list(SETUPS)}.")
    torch.set_num_threads(1)
    for setup in args.setups or SETUPS:
        test(setup, args.seed)
    print(f"Table: {write_comparison(args.seed)}")


if __name__ == "__main__":
    main()
