"""The simulator-based feasibility check (feasibility.py): it never moves the episode, its fast rollout judges a goal
exactly as env.step does, and its verdicts are sound on simple cases."""
from copy import deepcopy
import unittest

import numpy as np

from baseline_dynamic_reach.config import arm_config
from baseline_dynamic_reach.environment import ReachEnv
from baseline_dynamic_reach.feasibility import (SCRIPTED, check, check_candidate, driver, plans, rollout, search,
                                                 seconds_left)
from baseline_dynamic_waypoint.scripted import scripted_action

HOLD_ARM = "O3_c1w0t4_n256_h10"  # The hold task (1.0 s, slot-first); only its environment is used.
SEEDS = range(10_000, 10_006)    # The spent 10a sampling-check range: no test episodes.


def make_env(chain=None):
    return ReachEnv(**deepcopy(arm_config(HOLD_ARM)["environment"]), chain=chain)


def state(env):
    return [(tuple(np.round(car.position, 9)), round(car.speed, 9), car.lane_index) for car in env.highway.road.vehicles]


def full_rollout(env, act):
    """The reference: the same plan through env.step itself."""
    trial = deepcopy(env)
    trial.chain = None
    for decision in range(1, 10_000):
        _, _, terminated, truncated, info = trial.step(act(trial))
        if terminated or truncated:
            return bool(info["is_success"]), decision


class FeasibilityTests(unittest.TestCase):
    def test_the_check_does_not_move_the_episode(self):
        checked, untouched = make_env(), make_env()
        try:
            checked.reset(seed=10_000)
            untouched.reset(seed=10_000)
            check(checked)
            for _ in range(60):
                action = scripted_action(untouched)
                self.assertEqual(scripted_action(checked), action)
                checked.step(action)
                untouched.step(action)
            self.assertEqual(state(checked), state(untouched))
        finally:
            checked.close()
            untouched.close()

    def test_fast_rollout_judges_exactly_as_env_step(self):
        env = make_env()
        try:
            compared = 0
            for seed in SEEDS:
                env.reset(seed=seed)
                for plan in plans(env)[::7]:  # The scripted driver and a spread of privileged plans.
                    trial = deepcopy(env)
                    trial.chain = None
                    fast, decisions, _ = rollout(trial, driver(plan), seconds_left(env))
                    self.assertEqual((fast, decisions), full_rollout(env, driver(plan)), (seed, str(plan)))
                    compared += 1
            self.assertGreater(compared, 30)
        finally:
            env.close()

    def test_a_goal_the_scripted_driver_reaches_is_found_first(self):
        env = make_env()
        try:
            for seed in SEEDS:
                env.reset(seed=seed)
                scripted_reaches, _ = full_rollout(env, lambda trial: scripted_action(trial))
                verdict = check(env)
                if scripted_reaches:
                    self.assertEqual((verdict.feasible, verdict.plan, verdict.tried), (True, SCRIPTED, 1))
        finally:
            env.close()

    def test_too_little_time_is_infeasible(self):
        env = make_env()
        try:
            env.reset(seed=10_000)
            before = state(env)
            verdict = check(env, seconds=0.5)  # The hold alone needs 1.0 s.
            self.assertFalse(verdict.feasible)
            self.assertEqual(verdict.tried, len(plans(env)) + 1)  # Every plan, then the search.
            self.assertEqual(search(deepcopy(env), 0.5), (False, None))
            self.assertEqual(state(env), before)
        finally:
            env.close()

    def test_a_candidate_goal_is_checked_without_installing_it(self):
        env = make_env(chain={"goals": 5, "mode": "same car"})
        try:
            env.reset(seed=10_001)
            before = (env.anchor_id, env.slot, state(env))
            index = env.highway.road.vehicles.index(env.anchor)
            other = next(slot for slot in ("back", "front") if slot != env.slot)
            verdict = check_candidate(env, index, other)
            self.assertEqual((env.anchor_id, env.slot, state(env)), before)
            self.assertIsInstance(verdict.feasible, bool)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
