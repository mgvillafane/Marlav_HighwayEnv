"""Balanced, seeded BACK -> LEFT/RIGHT -> FRONT scenarios for training and evaluation."""
from copy import deepcopy

from baseline_dynamic_waypoint.maneuver_guidance import ManeuverGuidanceEnv
from task_wrapper import RelativeTask, SequentialTaskWrapper


class SequenceScenarioEnv(ManeuverGuidanceEnv):
    """Use the native scenario sampler to place a car in a lane legal for the plan.

    The temporary sampling goal is the passing side, then the wrapper activates
    BACK. This never teleports a car between tasks. Forced sides are used only
    for balanced paired evaluation; training samples them with the simulator RNG.
    """

    def _generate_goal(self, options):
        side = options.get("passing_side")
        if side is not None and side not in ("left", "right"):
            raise ValueError("passing_side must be left or right.")
        sampled = ("left", "right")[int(self.highway.np_random.integers(2))]
        self.passing_side = side or sampled
        super()._generate_goal({**options, "slot": self.passing_side})


class OvertakeSequenceEnv(SequentialTaskWrapper):
    def __init__(self, configuration, *, render_mode=None, fast_observation=True):
        base = SequenceScenarioEnv(render_mode=render_mode, **deepcopy(configuration))
        if fast_observation:
            from baseline_DQN.fast_observation import enable_fast_observation
            enable_fast_observation(base)
        super().__init__(base, [RelativeTask(1, "back"), RelativeTask(1, "left_or_right"), RelativeTask(1, "front")],
                         include_task_context=True)

    def reset(self, *, seed=None, options=None):
        # An old episode's explicit side must not constrain validation of the new
        # random scenario. Both plans have identical observation/action spaces.
        self.tasks = (RelativeTask(1, "back"), RelativeTask(1, "left_or_right"), RelativeTask(1, "front"))
        obs, info = super().reset(seed=seed, options=options)
        self.tasks = (RelativeTask(1, "back"), RelativeTask(1, self.base.passing_side), RelativeTask(1, "front"))
        info["planned_side"] = self.base.passing_side
        return obs, info

    def _info(self, info, **kwargs):
        info = super()._info(info, **kwargs)
        info["planned_side"] = self.base.passing_side
        return info


def environment_configuration(source_metadata):
    configuration = deepcopy(source_metadata["environment"])
    configuration["env_config"].update(duration=60.0, randomize_traffic_speed=True,
                                        randomize_traffic_lane=True, initial_lane_id=None)
    return configuration
