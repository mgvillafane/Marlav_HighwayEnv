"""Evaluation only: scenarios written as a small automaton (DFA) and driven by a trained model in random traffic.

    python -B -m traffic_tasks.scenarios MODEL.zip --episodes 200 --seed 62000 --output result.json

Each state of the automaton holds one task for a named car. A finished task moves to the next state, but only when that
state's place is free; until then the model repeats the task it has (for example, it keeps following car A until a side
is free). The last state accepts. A crash, a task that runs out of time, or 120 s rejects.

The automaton chooses the tasks; the model only sees the current one, as in training. It was never trained on these
sequences. The cars are bound when first named: to a random car that can host the task.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from traffic_tasks.environment import TrafficSequenceEnv, load_configuration


MAX_SECONDS = 120
# (task, car name); 'pass' takes whichever side is free. STATIC is a fixed point on the road, so it has no car.
SCENARIOS = {
    'cut_in': (('back', 'A'), ('pass', 'A'), ('front', 'A')),
    'cut_in_then_point': (('back', 'A'), ('pass', 'A'), ('front', 'A'), ('static', None)),
    'two_cars': (('pass', 'A'), ('front', 'A'), ('static', None), ('back', 'B')),
    'two_overtakes': (('back', 'A'), ('pass', 'A'), ('front', 'A'), ('back', 'B'), ('pass', 'B'), ('front', 'B')),
    'three_overtakes': (('back', 'A'), ('pass', 'A'), ('front', 'A'), ('back', 'B'), ('pass', 'B'), ('front', 'B'),
                        ('back', 'C'), ('pass', 'C'), ('front', 'C')),
    'left_to_right': (('left', 'A'), ('right', 'A')),
    'right_to_left': (('right', 'A'), ('left', 'A')),
    'left_back_right': (('left', 'A'), ('back', 'A'), ('right', 'A')),
    'right_back_left': (('right', 'A'), ('back', 'A'), ('left', 'A')),
}


class ScenarioEnv(TrafficSequenceEnv):
    script = SCENARIOS['cut_in']

    def reset(self, *, seed=None, options=None):
        self.state, self.cars, self.waits, self.waiting = -1, {}, 0, False  # State -1: nothing chosen yet.
        return super().reset(seed=seed, options=options)

    @property
    def accepted(self):
        return self.state >= len(self.script)

    def _options(self, task):
        if task != 'pass':
            return [task]
        return [('pass_left', 'pass_right')[i] for i in self.target_rng.permutation(2)]

    def _hosts(self, car, task):
        return [slot for slot in self._options(task) if self.base.can_host(car, slot, self.base.open_road())]

    def _first_car(self, task):
        """A car for the first state. LEFT and RIGHT of the same car both exist only in the middle lane."""
        sides = {task for task, _ in self.script} >= {'left', 'right'}
        cars = [car for car in self.base.traffic if car not in self.cars.values() and self._hosts(car, task)
                and (not sides or car.lane_index[2] == 1)]
        return cars[int(self.target_rng.integers(len(cars)))] if cars else None

    def _choose(self):
        self.waiting = False
        if self.state + 1 >= len(self.script):
            self.state = len(self.script)
            return 'static', 'static', None  # Accepted: nothing left to do; the caller stops here.
        task, name = self.script[self.state + 1]
        if name is None:
            self.state += 1
            return 'static', 'static', None
        car = self.cars.get(name) or self._first_car(task)
        slots = self._hosts(car, task) if car is not None else []
        if slots:
            self.state, self.cars[name] = self.state + 1, car
            return slots[0], slots[0], car
        if self.state < 0:
            self.no_start = True
            return 'static', 'static', None
        self.waits, self.waiting = self.waits + 1, True
        _, name = self.script[self.state]
        return self.current_task.slot, self.current_task.slot, None if name is None else self.cars[name]


def make_scenario_env(name, **kwargs):
    env = ScenarioEnv(load_configuration(), **kwargs)
    env.script = SCENARIOS[name]
    return env


def start(env, seed):
    """Reset; None when no car can host the first task in this traffic."""
    env.no_start = False
    obs, _ = env.reset(seed=seed)
    return None if env.no_start else obs


def drive(env, seed, act):
    obs = start(env, seed)
    if obs is None:
        return None
    ended, violations = False, 0
    while not (ended or env.accepted or env.base.highway.time >= MAX_SECONDS):
        obs, _, ended, _, info = env.step(act(obs))
        violations += info['is_route_violation']
    crash = bool(ended and info['is_collision'])
    return {'seed': seed, 'cars': len(env.base.traffic), 'accepted': env.accepted, 'collision': crash,
            'timeout': not env.accepted and not crash, 'state': env.state, 'waits': env.waits, 'violations': violations,
            'tasks': [draw['slot'] for draw in env.history], 'seconds': float(env.base.highway.time)}


def summarize(rows, skipped):
    def mean(key):
        return float(np.mean([row[key] for row in rows]))

    return {'episodes': len(rows), 'no_start': skipped, **{key: mean(key) for key in ('accepted', 'collision', 'timeout')},
            'waits_per_episode': mean('waits'),
            'seconds_when_accepted': float(np.mean([row['seconds'] for row in rows if row['accepted']] or [np.nan]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument('--episodes', type=int, default=200, help='Starts where the first task is possible.')
    parser.add_argument('--seed', type=int, default=62000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model, results = PPO.load(args.model, device='cpu'), {}
    for name in args.scenarios:
        env = make_scenario_env(name)
        for mode in ('top_choice', 'sampled'):
            set_random_seed(args.seed)
            rows, seed = [], args.seed
            while len(rows) < args.episodes:
                row = drive(env, seed, lambda obs: int(model.predict(obs, deterministic=mode == 'top_choice')[0]))
                rows += [] if row is None else [row]
                seed += 1
            summary = summarize(rows, seed - args.seed - len(rows))
            results.setdefault(name, {'script': SCENARIOS[name]})[mode] = {'summary': summary, 'rows': rows}
            print(name, mode, json.dumps(summary), flush=True)
        env.close()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'model': args.model.as_posix(), 'first_seed': args.seed, 'scenarios': results},
                                          indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
