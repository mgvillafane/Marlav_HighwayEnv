"""The reward of one decision, in units where a finished task is worth +1:

    r = done - crash - timeout - violation - time + in_goal + progress * (d_prev - d) - risk

d is the straight-line distance from ego to the goal. There is no route cost C and no preferred speed: compared with
the six-task run, the terms 0.5 (C_prev - C) and 0.05 E are gone, and of E only the crash risk remains.
"""
COMPONENTS = ('done', 'crash', 'timeout', 'violation', 'time', 'in_goal', 'progress', 'risk')


def crash_risk(base):
    """0..1: short time to a collision with any car ahead, or changing into a lane with a car alongside.

    Scenario {"personal_space": true} also counts how deep ego is inside another car's personal space.
    """
    ego = base.highway.vehicle
    if ego.target_lane_index != ego.lane_index:
        for car in base.traffic:
            if car.lane_index == ego.target_lane_index and abs(car.position[0] - ego.position[0]) < car.LENGTH + 3:
                return 1.0
    risk = base.collision_risk()
    if base.scenario.get('personal_space'):
        risk = max(risk, personal_space(base))
    return risk


def personal_space(base, margin=2.0, headway=0.5):
    """0..1: how far ego is inside the gap that the rear car of a pair needs, margin + headway * its speed.

    It counts cars that overlap ego sideways, ahead and behind, so a tight cut-in is penalised as much as tailgating.
    At 20 m/s the space is 12 m from bumper to bumper; at 0 m/s it is 2 m.
    """
    ego, risk = base.highway.vehicle, 0.0
    for car in base.traffic:
        if abs(car.position[1] - ego.position[1]) >= (ego.WIDTH + car.WIDTH) / 2:
            continue
        rear = ego if car.position[0] > ego.position[0] else car
        gap = abs(car.position[0] - ego.position[0]) - (ego.LENGTH + car.LENGTH) / 2
        needed = margin + headway * max(0.0, rear.speed)
        risk = max(risk, min(1.0, max(0.0, (needed - gap) / needed)))
    return float(risk)


def reward_components(weights, *, done, crash, timeout, violation, in_goal, gained, risk):
    return {'done': weights['done'] * done, 'crash': -weights['crash'] * crash,
            'timeout': -weights['timeout'] * timeout, 'violation': -weights['violation'] * violation,
            'time': -weights['time'], 'in_goal': weights['in_goal'] * in_goal,
            'progress': weights['progress'] * gained, 'risk': -weights['risk'] * risk}
