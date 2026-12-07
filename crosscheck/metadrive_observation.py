"""MetaDrive's 161-value observation (`nativeobs`), computed from HighwayEnv's simulator state.

Layout: 137 full-state values (static_goal_traffic_full_state/OBSERVATION_SCHEMA.md and
randomized_ppo_pilot/fullstate_random_env.py), 15 goal/target values (week_2026-11-22/dw_rl/dw_env.py),
5 fine-error values (week_2026-11-29/dw_stage/stage_env.py) and 4 goal flags. Scales are MetaDrive's.

What HighwayEnv has no equivalent for is marked APPROXIMATED:
  * the route: a virtual 1 km road of 16 equal blocks that starts where the ego starts;
  * steering and throttle: the commands of HighwayEnv's built-in lane and speed controller.
Junction flags are always 0, as on MetaDrive's straight road. Sides are positive to the left, as in
MetaDrive's ego frame; HighwayEnv's y axis points right, so it is negated. Lateral lane offsets are
positive to the right.
"""
import numpy as np

from baseline_dynamic_waypoint.config import SLOTS

BLOCKS, ROAD_LENGTH = 16, 1000.0
BLOCK_LENGTH = ROAD_LENGTH / BLOCKS
TRAFFIC_SLOTS = 6
THROTTLE_SCALE = 5.0  # m/s^2 for a full throttle or brake command (APPROXIMATED).
MAX_LANE_WIDTH, CHECKPOINT_DISTANCE = 4.5, 50.0

STATE = ["left_edge", "right_edge", "heading_to_lane", "speed", "steering", "last_throttle", "last_steering",
         "yaw_rate", "lane_lateral",
         *(f"checkpoint{k}_{name}" for k in (1, 2) for name in ("forward", "side", "bend_radius", "bend_dir", "bend_angle"))]
EGO = ["x", "y", "vx", "vy", "speed", "sin_heading", "cos_heading", "steering", "lane_long", "lane_lat",
       "on_approach", "in_junction", "on_exit", "dest_forward", "dest_left", "route_completion"]
CAR = ["present", "rel_forward", "rel_left", "rel_vforward", "rel_vleft", "speed", "sin_dheading", "cos_dheading",
       "distance", "on_approach", "in_junction", "on_exit", "same_road", "route_forward", "route_left",
       "route_right", "route_back"]
GOAL = ["goal_x", "goal_y", "goal_dlong", "goal_dlat", "goal_sin_dh", "goal_cos_dh", "goal_phase", "target_x",
        "target_y", "target_dvx", "target_dvy", "target_speed", "target_sin_dh", "target_cos_dh", "hold_progress"]
FINE = ["fine_dlong", "fine_dlat", "fine_dv", "fine_lane_ok", "fine_hold_ok"]
FEATURES = [*(f"state.{n}" for n in STATE), *(f"ego.{n}" for n in EGO),
            *(f"car{k}.{n}" for k in range(TRAFFIC_SLOTS) for n in CAR), *GOAL, *FINE, *(f"goal_is_{s}" for s in SLOTS)]


def to_ego_frame(vector, heading):
    """(forward, left) components of a vector whose second entry is positive to the left."""
    c, s = np.cos(heading), np.sin(heading)
    return np.array([c * vector[0] + s * vector[1], -s * vector[0] + c * vector[1]])


def left_handed(vector):
    return np.array([vector[0], -vector[1]], dtype=float)


def observe(env, heading_before):
    ego, car = env.highway.vehicle, env.anchor
    lanes, width = env.env_config["lanes_count"], env.goal_config["maneuver_guidance"]["lane_width"]
    lane = env.highway.road.network.get_lane(ego.lane_index)
    lane_lat = float(lane.local_coordinates(ego.position)[1])
    heading, velocity = -ego.heading, left_handed(ego.velocity)
    start = env.episode_origin[0]

    def route_frame(position):
        return left_handed((position[0] - start, position[1]))

    position = route_frame(ego.position)
    total_width = (lanes + 1) * width
    steering = -ego.action["steering"] / ego.MAX_STEERING_ANGLE
    throttle = np.clip(ego.action["acceleration"] / THROTTLE_SCALE, -1, 1)
    unit = lambda value: float(np.clip(value, 0, 1))  # MetaDrive's own state values live in [0, 1].
    state = [unit((ego.position[1] + width / 2) / total_width),
             unit(((lanes - 0.5) * width - ego.position[1]) / total_width),
             0.5 + np.sin(heading) / 2,
             unit((ego.speed * 3.6 + 1) / (max(env.env_config["action"]["target_speeds"]) * 3.6 + 1)),
             (steering + 1) / 2, (throttle + 1) / 2, (steering + 1) / 2,
             unit(abs(ego.heading - heading_before) * env.env_config["policy_frequency"]),
             unit((2 * lane_lat / MAX_LANE_WIDTH + 1) / 2)]
    block = np.floor(position[0] / BLOCK_LENGTH)
    for ahead in (1, 2):
        point = np.array([min((block + ahead) * BLOCK_LENGTH, ROAD_LENGTH), -(lanes - 1) / 2 * width])
        offset = point - position
        offset *= min(1.0, CHECKPOINT_DISTANCE / max(np.linalg.norm(offset), 1e-6))
        forward, side = to_ego_frame(offset, heading) / CHECKPOINT_DISTANCE
        state += [unit((forward + 1) / 2), unit((side + 1) / 2), 0.0, 0.5, 0.5]  # Straight road: no bend.

    destination = np.array([ROAD_LENGTH, -(lanes - 1) * width])
    middle = (env.native_start + destination) / 2
    ego_values = [*((position - middle) / (80.0, 70.0)), *(velocity / 30.0), ego.speed / 30.0,
                  np.sin(heading), np.cos(heading), steering,
                  position[0] / BLOCK_LENGTH - block, lane_lat / width, 0.0, 0.0, 0.0,
                  *(to_ego_frame(destination - position, heading) / 150.0), position[0] / ROAD_LENGTH]

    car_offset = to_ego_frame(route_frame(car.position) - position, heading)
    car_velocity = to_ego_frame(left_handed(car.velocity) - velocity, heading)
    car_heading = -car.heading - heading
    same_block = float(np.floor((car.position[0] - start) / BLOCK_LENGTH) == block)
    cars = [1.0, *(car_offset / 150.0), *(car_velocity / 40.0), car.speed / 30.0, np.sin(car_heading),
            np.cos(car_heading), np.linalg.norm(car_offset) / 150.0, 0.0, 0.0, 0.0, same_block, 1.0, 0.0, 0.0, 0.0,
            *([0.0] * (TRAFFIC_SLOTS - 1) * len(CAR))]

    to_goal, to_goal_lateral = env.slot_error()
    along, lateral = -to_goal, -to_goal_lateral  # MetaDrive reports ego minus goal.
    goal_offset = to_ego_frame(route_frame(env.goal_position) - position, heading)
    goal = [*(goal_offset / 50.0), along / 50.0, lateral / (3 * width), np.sin(-heading), np.cos(-heading),
            0.0,  # The goal is refreshed every decision, so there is no update phase.
            *(car_offset / 50.0), *(car_velocity / 20.0), car.speed / 30.0, np.sin(car_heading), np.cos(car_heading),
            min(1.0, env.hold_steps / env.hold_required)]
    fine = [along / 5.0, lateral / (width / 2), (ego.speed - car.speed) / 5.0,
            float(abs(lateral) < env.goal_config["lateral_tolerance"]), float(env.in_slot())]
    flags = [float(slot == env.slot) for slot in SLOTS]
    return np.clip(np.array([*state, *ego_values, *cars, *goal, *fine, *flags]), -1, 1).astype(np.float32)
