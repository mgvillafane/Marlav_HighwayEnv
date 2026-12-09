"""The reward of one decision, in units where a finished task is worth +1:

    r = done - crash - timeout - violation - time + in_goal + progress * (d_prev - d) - risk

d is the straight-line distance from ego to the goal. There is no route cost C and no preferred speed: compared with
the six-task run, the terms 0.5 (C_prev - C) and 0.05 E are gone, and of E only the crash risk remains.
"""
COMPONENTS = ('done', 'crash', 'timeout', 'violation', 'time', 'in_goal', 'progress', 'risk')


def crash_risk(base):
    """0..1: short time to a collision with any car ahead, or changing into a lane with a car alongside."""
    ego = base.highway.vehicle
    if ego.target_lane_index != ego.lane_index:
        for car in base.traffic:
            if car.lane_index == ego.target_lane_index and abs(car.position[0] - ego.position[0]) < car.LENGTH + 3:
                return 1.0
    return base.collision_risk()


def reward_components(weights, *, done, crash, timeout, violation, in_goal, gained, risk):
    return {'done': weights['done'] * done, 'crash': -weights['crash'] * crash,
            'timeout': -weights['timeout'] * timeout, 'violation': -weights['violation'] * violation,
            'time': -weights['time'], 'in_goal': weights['in_goal'] * in_goal,
            'progress': weights['progress'] * gained, 'risk': -weights['risk'] * risk}
