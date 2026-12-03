"""Step 10c: the hold-task arms (scratch pipeline and fine-tune) and their one-IV checks."""
import unittest

from baseline_dynamic_reach.config import (ADOPTED, ARMS, FINETUNE_ARM, HOLD_TASK, STEP8_ARMS, STEP10_ARMS,
                                           STEP10_SEEDS, arm_config)
from baseline_dynamic_reach.ivcheck import IVError, check, check_round, differences
from baseline_dynamic_reach.test_step8 import sidecar

SCRATCH = ("E1_n256_h10", "O2_c1w0t4_n256_h10", "O3_c1w0t4_n256_h10")


class Step10ArmTests(unittest.TestCase):
    def test_the_four_arms_and_eight_seeds(self):
        self.assertEqual(set(STEP10_ARMS), {*SCRATCH, FINETUNE_ARM})
        self.assertEqual(ADOPTED, "O3_c1w0t4_n256")
        self.assertEqual(STEP10_SEEDS, (7, 10, 13, 16, 19, 22, 25, 28))
        self.assertFalse(set(STEP10_ARMS) & set(STEP8_ARMS))

    def test_every_arm_is_its_step8_source_on_the_hold_task(self):
        for name in STEP10_ARMS:
            source = ARMS[name]["source"]
            diffs = differences(sidecar(source), sidecar(name))
            self.assertEqual(diffs.pop("environment.goal_config.hold_seconds"), (0.1, 1.0), name)
            self.assertEqual(diffs.pop("environment.goal_config.goal_sampling"), ("anchor_first", "slot_first"), name)
            # Round 1 starts from fresh weights like E1_n256; later rounds start from this pipeline's previous round.
            expected = set() if name == "E1_n256_h10" else {"init_policy"}
            self.assertEqual(set(diffs), expected, name)
            self.assertEqual(arm_config(name)["environment"]["goal_config"].get("hold_grace_seconds", 0.0), 0.0)

    def test_round_one_is_one_compound_iv_from_e1_n256(self):
        self.assertEqual(ARMS["E1_n256_h10"]["parent"], "E1_n256")
        diffs = check(sidecar("E1_n256"), sidecar("E1_n256_h10"), ARMS["E1_n256_h10"]["iv"])
        self.assertEqual(set(diffs), {f"environment.goal_config.{key}" for key in HOLD_TASK})
        self.assertIsNone(arm_config("E1_n256_h10")["init_policy"])
        with self.assertRaises(IVError):  # Two settings: only the declared compound IV admits them.
            check(sidecar("E1_n256"), sidecar("E1_n256_h10"))

    def test_scratch_rounds_chain_through_this_pipeline(self):
        for previous, name in zip(SCRATCH, SCRATCH[1:]):
            self.assertEqual(arm_config(name)["init_policy"], previous)
            diffs = check_round(sidecar(previous), sidecar(name))
            self.assertNotIn("environment.goal_config.hold_seconds", diffs)

    def test_finetune_is_round_three_from_the_adopted_policy(self):
        self.assertEqual(ARMS[FINETUNE_ARM]["parent"], "O3_c1w0t4_n256_h10")
        diffs = check(sidecar("O3_c1w0t4_n256_h10"), sidecar(FINETUNE_ARM), ARMS[FINETUNE_ARM]["iv"])
        self.assertEqual(diffs, {"init_policy": ("O2_c1w0t4_n256_h10", ADOPTED)})
        self.assertEqual(arm_config(FINETUNE_ARM)["requested_timesteps"], 2_000_000)
        self.assertIsNone(arm_config(FINETUNE_ARM)["environment"]["scenario"])  # The full task.

    def test_old_arms_are_untouched(self):
        self.assertEqual(arm_config(ADOPTED)["environment"]["goal_config"]["hold_seconds"], 0.1)
        self.assertNotIn("goal_sampling", arm_config(ADOPTED)["environment"]["goal_config"])
        self.assertEqual(arm_config(ADOPTED)["init_policy"], "O2_c1w0t4_n256")


if __name__ == "__main__":
    unittest.main()
