"""What the car is doing when a task times out (10M models, main test, deterministic as in the test).

For every timeout of each model, the episode is replayed and the timed-out task is recorded decision by decision:
where ego is against the goal (lanes to go, metres along the road), the gaps in the next lane toward the goal, the
target car, speeds, and the policy's action probabilities. Every 3 s while ego is not yet in the goal lane, a copy of
the simulation is forced to change one lane toward the goal and the policy then drives on; its outcome says whether
committing at that moment would have worked. Post-hoc analysis; nothing is retrained.

    python -B -m long_runs.timeout_anatomy run      # about 10-20 min, one process per model
    python -B -m long_runs.timeout_anatomy summary
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name('timeout_anatomy')
SEEDS = (1007, 1107, 1207, 1307, 1407)
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = range(5)
PROBE_EVERY, MAX_PROBES = 30, 7
CLEAR_M = 10.0  # A neighbour-lane gap (bumper to bumper) this large counts as visibly open.


def policy_view(model, obs):
    import torch
    tensor = model.policy.obs_to_tensor(obs)[0]
    with torch.no_grad():
        probs = model.policy.get_distribution(tensor).distribution.probs[0].numpy()
        value = float(model.policy.predict_values(tensor)[0])
    return probs, value


def geometry(env):
    base = env.base
    highway = base.highway
    ego = highway.vehicle
    longitudinal, lateral = base.slot_error()
    ego_lane, goal_lane = ego.lane_index[2], base.slot_lane_index[2]
    toward = 0 if goal_lane == ego_lane else int(np.sign(goal_lane - ego_lane))
    ahead, behind = np.inf, np.inf
    if toward:
        lane = ego_lane + toward
        for car in highway.road.vehicles:
            if car is ego or car.lane_index[2] != lane:
                continue
            gap = car.position[0] - ego.position[0]
            bumper = abs(gap) - (car.LENGTH + ego.LENGTH) / 2
            if gap >= 0:
                ahead = min(ahead, bumper)
            else:
                behind = min(behind, bumper)
    anchor = base.anchor
    return {'lanes_to_go': goal_lane - ego_lane, 'longitudinal': float(longitudinal), 'lateral': float(lateral),
            'in_box_along_road': abs(longitudinal) <= base.goal_config['radius'],
            'gap_ahead': float(ahead), 'gap_behind': float(behind),
            'next_lane_open': bool(toward) and ahead >= CLEAR_M and behind >= CLEAR_M,
            'ego_speed': float(ego.speed), 'anchor_speed': None if anchor is None else float(anchor.speed),
            'changing_lane': ego.lane_index != ego.target_lane_index}


def drive_on(env, model, obs, first, task, limit=400):
    for step in range(limit):
        action = first if step == 0 else int(model.predict(obs, deterministic=True)[0])
        obs, _, ended, _, info = env.step(action)
        if env.task_index > task:
            return 'done', (step + 1) / 10
        if ended:
            return ('crash' if info['is_collision'] else 'timeout'), (step + 1) / 10
    return 'running', limit / 10


def one_model(arm, seed):
    from stable_baselines3 import PPO
    from traffic_tasks.environment import make_env
    test = json.loads((ROOT / f'long_runs/test/main/pl_{arm}_seed{seed}.json').read_text())
    model = PPO.load(ROOT / f'traffic_tasks/results/pl_{arm}_seed{seed}/final.zip', device='cpu')
    env, cases = make_env(), []
    try:
        for row in test['rows']:
            if not row['timeout']:
                continue
            obs, _ = env.reset(seed=row['seed'])
            while env.task_index < row['completed']:
                obs, *_ = env.step(int(model.predict(obs, deterministic=True)[0]))
            task, steps, probes, ended, info = env.task_index, [], [], False, {}
            slot, car = env.current_task.slot, env.current_task.car_id
            while not ended and env.task_index == task:
                probs, value = policy_view(model, obs)
                g = geometry(env)
                toward = int(np.sign(g['lanes_to_go']))
                change = LANE_RIGHT if toward > 0 else LANE_LEFT
                steps.append({**g, 'value': value, 'action': int(np.argmax(probs)), 'p_idle': float(probs[IDLE]),
                              'p_change_toward': float(probs[change]) if toward else None,
                              'p_change_away': float(probs[LANE_LEFT if toward > 0 else LANE_RIGHT]) if toward else None,
                              'p_speed': float(probs[FASTER] + probs[SLOWER])})
                if toward and len(steps) % PROBE_EVERY == 1 and len(probes) < MAX_PROBES and not g['changing_lane']:
                    copied = copy.deepcopy(env)
                    outcome, seconds = drive_on(copied, model, obs, change, task)
                    probes.append({'t': (len(steps) - 1) / 10, 'outcome': outcome, 'seconds': seconds,
                                   'next_lane_open': g['next_lane_open'], 'in_box_along_road': g['in_box_along_road']})
                obs, _, ended, _, info = env.step(int(np.argmax(probs)))
            cases.append({'arm': arm, 'model_seed': seed, 'episode': row['seed'], 'task_index': task, 'slot': slot,
                          'car': car, 'cars': row['cars'], 'reproduced': bool(ended and info.get('is_timeout')),
                          'steps': steps, 'probes': probes})
    finally:
        env.close()
    OUT.mkdir(exist_ok=True)
    (OUT / f'{arm}_seed{seed}.json').write_text(json.dumps(cases, default=lambda x: x.item()))
    return arm, seed, len(cases)


def classify(case):
    steps, probes = case['steps'], case['probes']
    wrong_lane = [s for s in steps if s['lanes_to_go'] != 0]
    level_wrong = [s for s in wrong_lane if s['in_box_along_road']]
    worked = any(p['outcome'] == 'done' for p in probes)
    if len(wrong_lane) < 0.2 * len(steps):
        return 'in goal lane, not in box (along-road problem)'
    if len(level_wrong) >= 0.5 * len(steps):
        return ('level with goal, lane change would have worked' if worked
                else 'level with goal, forced lane change fails')
    return 'wrong lane and not level (both directions off)'


def summary():
    lines = ['# Timeout anatomy (10M models, main test)', '']
    for arm in ('henry', 'marcos'):
        cases = [c for s in SEEDS for c in json.loads((OUT / f'{arm}_seed{s}.json').read_text())]
        steps = [s for c in cases for s in c['steps']]
        wrong = [s for s in steps if s['lanes_to_go'] != 0]
        level_wrong = [s for s in wrong if s['in_box_along_road']]
        open_level = [s for s in level_wrong if s['next_lane_open']]
        probes = [p for c in cases for p in c['probes']]
        classes = {}
        for c in cases:
            classes.setdefault(classify(c), []).append(c)
        name = "Henry's reward" if arm == 'henry' else "Marcos's reward"
        lines += [f'## {name}: {len(cases)} timeouts ({sum(c["reproduced"] for c in cases)} reproduced exactly)', '',
                  f'- time spent in the wrong lane: {len(wrong) / len(steps):.0%} of timed-out task time; '
                  f'of that, level with the goal along the road: {len(level_wrong) / max(len(wrong), 1):.0%}; '
                  f'of that, next lane visibly open (>= {CLEAR_M:.0f} m both ways): {len(open_level) / max(len(level_wrong), 1):.0%}',
                  f"- while level and the next lane is open: P(change toward goal) {np.mean([s['p_change_toward'] for s in open_level]):.2f}, "
                  f"P(IDLE) {np.mean([s['p_idle'] for s in open_level]):.2f}, P(faster/slower) {np.mean([s['p_speed'] for s in open_level]):.2f}; "
                  f"the lane change is the top action on {np.mean([s['action'] in (LANE_LEFT, LANE_RIGHT) for s in open_level]):.0%} of decisions",
                  f"- forced lane change toward the goal, then the policy drives on ({len(probes)} probes): "
                  + ', '.join(f"{k} {np.mean([p['outcome'] == k for p in probes]):.0%}" for k in ('done', 'crash', 'timeout')),
                  f"  - when level and next lane open: " + ', '.join(
                      f"{k} {np.mean([p['outcome'] == k for p in probes if p['next_lane_open'] and p['in_box_along_road']]):.0%}"
                      for k in ('done', 'crash', 'timeout')),
                  f"- value estimate in the last 2 s before the timeout: {np.mean([s['value'] for c in cases for s in c['steps'][-20:]]):+.2f}"
                  f" (first 2 s of the task: {np.mean([s['value'] for c in cases for s in c['steps'][:20]]):+.2f})", '',
                  '| Kind of timeout | Count | Share | Task types |', '|---|---|---|---|']
        for kind, chosen in sorted(classes.items(), key=lambda kv: -len(kv[1])):
            types = {}
            for c in chosen:
                types[c['slot']] = types.get(c['slot'], 0) + 1
            lines.append(f"| {kind} | {len(chosen)} | {len(chosen) / len(cases):.0%} | "
                         f"{', '.join(f'{k} {v}' for k, v in sorted(types.items(), key=lambda kv: -kv[1]))} |")
        lines.append('')
    (OUT.parent / 'timeout_anatomy.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('run', 'summary'))
    if parser.parse_args().stage == 'summary':
        return summary()
    with ProcessPoolExecutor(10) as pool:
        for result in pool.map(one_model, *zip(*[(a, s) for a in ('henry', 'marcos') for s in SEEDS])):
            print(*result, flush=True)


if __name__ == '__main__':
    main()
