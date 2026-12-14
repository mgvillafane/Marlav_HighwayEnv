"""Reward x PPO settings on the one-goal cross-check task: why do Marcos's and Henry's results disagree?

Marcos found his reward learns (base 93/100, mdppo 100/100) and Henry's does not (henry_scratch 5/100), each on one
training seed. Henry found the opposite in Track B, under different PPO settings. This grid crosses the two factors:

                     base PPO (SB3, Marcos's)   RLlib PPO (MDPPO)
    Marcos's reward          base                     mdppo
    Henry's reward       henry_scratch             henry_mdppo

Each cell is one setup of crosscheck/setups.py, trained by crosscheck.train unchanged. Every comparison along a row or
a column changes exactly one thing. Henry's reward is trained from scratch here (no success-first stage): whether it
needs a curriculum is a separate question, asked later with one change.
"""
from baseline_dynamic_waypoint.config import SLOTS

CELLS = {  # (reward, ppo) -> crosscheck setup
    ('marcos', 'base'): 'base',
    ('marcos', 'rllib'): 'mdppo',
    ('henry', 'base'): 'henry_scratch',
    ('henry', 'rllib'): 'henry_mdppo',
}
SEEDS = (31, 131, 231, 331, 431)  # new training seeds (the cross-check used 7)
TIMESTEPS = 1_500_000  # as the cross-check
FIRST_TEST_SEED, TEST_PER_GOAL = 160_000, 50  # 200 episodes; unused anywhere else in the repository (checked 2026-12-13)
TEST_SET = [{'seed': FIRST_TEST_SEED + i, 'slot': SLOTS[i % len(SLOTS)]} for i in range(TEST_PER_GOAL * len(SLOTS))]
