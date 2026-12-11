"""Presentation clips with one other car and a hand-placed start, driven by the final model (never a scripted path).

    python -B -m traffic_tasks.staged_clips MODEL.zip three_scenes
    python -B -m traffic_tasks.staged_clips MODEL.zip static_pass_static
    python -B -m traffic_tasks.staged_clips MODEL.zip from_behind
    python -B -m traffic_tasks.staged_clips MODEL.zip cover
    python -B -m traffic_tasks.staged_clips MODEL.zip cut_in

A scene is a start (lane and speed of our car; lane, metres ahead and speed of car A) and a script of tasks, as in
scenarios.py. A STATIC state takes the next (lane, metres ahead) of `points`; `names` pins script letters to cars in the
order of `cars`, `labels` renames them on screen, and `front` moves the FRONT place closer to the car than the 20 m of
training. The automaton only chooses the tasks:
the model sees one task at a time, as in training, and picks every action itself. Lane 0 is the left lane.
"""
import argparse
from pathlib import Path

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle
from PIL import Image, ImageDraw
from stable_baselines3 import PPO

from traffic_tasks.environment import TrafficManeuverEnv, load_configuration
from traffic_tasks.reactive_vs_replay import ignore_ego
from traffic_tasks.scenarios import MAX_SECONDS, ScenarioEnv, start
from traffic_tasks.slide_media import GREEN, INK, MUTED, ORDERS, RED, WHITE, SlideViewer, font, save, wide

AMBER = (235, 177, 88)
SCENES = {
    # Get behind car A, which drives in the left lane, and stay there.
    'follow': dict(ego=(1, 20.0), cars=[(0, 30.0, 15.0)], script=(('back', 'A'),) * 8, points=()),
    # Get behind car A, pass it on the left, cut in front of it.
    'overtake': dict(ego=(1, 20.0), cars=[(1, 35.0, 15.0)],
                     script=(('back', 'A'), ('pass_left', 'A'), ('front', 'A')), points=()),
    # From the left lane: pass car A on its left, cut in front of it, then leave by a fixed point in the left lane.
    'exit_left': dict(ego=(0, 20.0), cars=[(1, 20.0, 15.0)],
                      script=(('pass_left', 'A'), ('front', 'A'), ('static', None)), points=[(0, 70.0)]),
    # From the middle lane: a fixed point in the left lane, then overtake car A (pass on the left, cut in front of it),
    # then a fixed point ahead in the middle lane.
    'static_pass_static': dict(ego=(1, 20.0), cars=[(1, 50.0, 12.5)],
                               script=(('static', None), ('pass_left', 'A'), ('front', 'A'), ('static', None)),
                               points=[(0, 60.0), (1, 70.0)]),
    # Fixed points ahead in our lane while car A comes from behind, 15 m/s faster.
    'from_behind': dict(ego=(1, 15.0), cars=[(1, -35.0, 30.0)], script=(('static', None),) * 3, points=[(1, 80.0)] * 3,
                        names={'A': 0}),
    # From the left lane: pass car A on its left, cut in front of it, then cross to a fixed point in the right lane.
    'exit_right': dict(ego=(0, 20.0), cars=[(1, 20.0, 15.0)],
                       script=(('pass_left', 'A'), ('front', 'A'), ('static', None)), points=[(2, 70.0)]),
    # Three cars, every goal ahead of our car: in front of A, of B, of C, then a fixed point.
    'cover': dict(ego=(1, 20.0), cars=[(1, 30.0, 13.0), (0, 80.0, 14.0), (1, 120.0, 14.0)],
                  script=(('front', 'A'), ('front', 'B'), ('front', 'C'), ('static', None)), points=[(2, 60.0)],
                  names={'A': 0, 'B': 1, 'C': 2}),
    # A close cut-in from alongside: the FRONT place 12 m ahead of car A instead of 20 m. Car A stands in for a policy
    # in training. The cautious version puts the place 30 m ahead.
    'cut_in': dict(ego=(0, 20.0), cars=[(1, 0.0, 15.0)], script=(('front', 'A'),), points=(), names={'A': 0},
                   labels={'A': 'training ego'}, front=12.0),
    'cut_in_cautious': dict(ego=(0, 20.0), cars=[(1, 0.0, 15.0)], script=(('front', 'A'),), points=(), names={'A': 0},
                            labels={'A': 'training ego'}, front=30.0),
}
TITLES = {'follow': 'Follow', 'overtake': 'Overtake', 'exit_left': 'Overtake, then exit on the left',
          'static_pass_static': 'Fixed point, overtake, fixed point', 'from_behind': 'Fixed points',
          'exit_right': 'Overtake, then exit on the right', 'cover': 'Now', 'cut_in': 'Aggressive',
          'cut_in_cautious': 'Cautious'}


class Pinned:
    """Stands in for the random generator of STATIC points: always this lane and this distance."""
    def __init__(self, lane, distance):
        self.lane, self.distance = lane, distance

    def integers(self, *_):
        return self.lane

    def uniform(self, *_):
        return self.distance


class StagedManeuverEnv(TrafficManeuverEnv):
    """Places our car at x=300 and the cars of scenario['layout'] relative to it, at fixed speeds, no lane changes."""
    def _place_cars(self):
        road, layout = self.highway.road, self.scenario['layout']
        road.vehicles = [self.highway.vehicle]
        self.flow = float(np.mean([speed for *_, speed in layout['cars']]))
        for lane_id, ahead, speed in layout['cars']:
            lane = road.network.get_lane(('0', '1', lane_id))
            car = IDMVehicle(road, lane.position(300 + ahead, 0).astype(np.float64), lane.heading_at(300 + ahead), speed,
                             target_speed=speed, enable_lane_change=False)
            car.color = AMBER
            road.vehicles.append(car)
        return True

    def _place_ego(self):
        ego, (lane_id, speed) = self.highway.vehicle, self.scenario['layout']['ego']
        lane = self.highway.road.network.get_lane(('0', '1', lane_id))
        ego.position, ego.heading = lane.position(300, 0).astype(np.float64), 0.0
        ego.speed = ego.target_speed = speed
        ego.speed_index = ego.speed_to_index(speed)
        ego.on_state_update()
        ego.target_lane_index = ego.lane_index
        return True


class StagedEnv(ScenarioEnv):
    maneuver_env_class = StagedManeuverEnv

    def reset(self, *, seed=None, options=None):
        self.points_left = list(self.points)
        return super().reset(seed=seed, options=options)

    def _choose(self):
        for letter, index in self.names.items():  # Pinned cars, in the order of the layout.
            self.cars.setdefault(letter, self.base.traffic[index])
        return super()._choose()

    def _activate(self, task):
        if task.slot == 'static' and not self.waiting:  # While waiting, a STATIC state repeats its own point.
            self.waypoint_rng = Pinned(*(self.points_left.pop(0) if self.points_left else (1, 70.0)))
        super()._activate(task)


def make_staged_env(name, **kwargs):
    scene = SCENES[name]
    configuration = load_configuration(scenario={'layout': {'ego': scene['ego'], 'cars': scene['cars']},
                                                 'cars': [len(scene['cars'])] * 2})
    if 'front' in scene:
        configuration['goal_config']['slot_offsets']['front'] = scene['front']
    env = StagedEnv(configuration, **kwargs)
    env.script, env.points, env.names = scene['script'], scene['points'], scene.get('names', {})
    env.labels = scene.get('labels', {})
    return env


def stack(*images):
    result, top = Image.new('RGB', (images[0].width, sum(image.height for image in images)), INK), 0
    for image in images:
        result.paste(image, (0, top))
        top += image.height
    return result


def bar(text, colour, right, width):
    image = Image.new('RGB', (width, 50), INK)
    draw = ImageDraw.Draw(image)
    draw.text((18, 25), text, fill=colour, font=font(30), anchor='lm')
    draw.text((width - 18, 25), right, fill=MUTED, font=font(26, False), anchor='rm')
    return image


def record(act, name, seed=0, speed=1, height=150, until=None, replayed=False, title=None, width=1600, scaling=10.0,
           ending=None, orders=True, centre=None):
    """Frames of one scene: a task line over the road. `until` keeps a scene going to that many frames."""
    env = wide(make_staged_env(name, render_mode='rgb_array'))
    env.base.highway.config.update(screen_height=height, screen_width=width, scaling=scaling)
    if centre is not None:  # Where our car sits across the frame, 0 (left edge) to 1.
        env.base.highway.config['centering_position'] = [centre, 0.5]
    obs = start(env, seed)
    if replayed:
        ignore_ego(env)
    named = {letter: env.base.traffic[index] for letter, index in env.names.items()}
    env.base.highway.viewer = SlideViewer(env, lambda: {car: env.labels.get(letter, letter)
                                                        for letter, car in {**named, **env.cars}.items()})
    title, frames = title or TITLES[name], []

    def now():
        if not orders:
            return title
        letter = env.script[min(env.state, len(env.script) - 1)][1] if env.state >= 0 else None
        order = ORDERS[env.current_task.slot].replace('car A', f'car {letter or "A"}')
        return f'Task {env.state + 1} of {len(env.script)}: {order}' if title == 'numbered' else f'{title}: {order}'

    def each(text, colour=WHITE):
        frames.append(stack(bar(text, colour, f'{env.base.highway.time:.1f} s', width), Image.fromarray(env.render())))

    each(now())
    ended, step, info = False, 0, {}
    while not (ended or env.accepted or env.base.highway.time >= MAX_SECONDS) and (until is None or len(frames) < until):
        obs, _, ended, _, info = env.step(act(obs))
        step += 1
        if step % speed == 0 and not (ended or env.accepted):
            each(now())
    crash = bool(ended and info.get('is_collision'))
    env.base.highway.viewer.show_goal = False
    if ending:
        each(*ending[crash])
    elif crash:
        each(f'{title}: crash', RED)
    elif env.accepted or until is not None:
        each(f'{title}: done', GREEN)
    else:
        each(f'{title}: out of time', RED)
    print(name, 'replayed' if replayed else 'reactive', 'crash' if crash else 'accepted' if env.accepted else 'stopped',
          f'{env.base.highway.time:.1f} s', [draw['slot'] for draw in env.history])
    env.close()
    return frames, crash


def rows(clips, gap=14):
    """Clips one over the other, played together; a clip that ends early holds its last frame."""
    line = Image.new('RGB', (clips[0][0].width, gap), WHITE)
    frames = []
    for i in range(max(map(len, clips))):
        parts = []
        for clip in clips:
            parts += [clip[min(i, len(clip) - 1)], line]
        frames.append(stack(*parts[:-1]))
    return frames


def columns(clips, gap=16):
    """Clips next to each other, played together; a clip that ends early holds its last frame."""
    width = sum(clip[0].width for clip in clips) + gap * (len(clips) - 1)
    frames = []
    for i in range(max(map(len, clips))):
        frame, left = Image.new('RGB', (width, clips[0][0].height), WHITE), 0
        for clip in clips:
            frame.paste(clip[min(i, len(clip) - 1)], (left, 0))
            left += clip[0].width + gap
        frames.append(frame)
    return frames


def three_scenes(act, output):
    """Slide 2: follow, overtake, and overtake then exit on the right, each with one car, real time."""
    overtake, _ = record(act, 'overtake')
    exit_right, _ = record(act, 'exit_right')
    follow, _ = record(act, 'follow', until=max(len(overtake), len(exit_right)) - 1)
    save(rows([follow, overtake, exit_right]), output / 'slides_three_scenes.gif', 100)


def cover(act, output):
    """Title clip: three cars, every goal ahead of our car (in front of A, B, C), then a fixed point; 3x real time."""
    clip, _ = record(act, 'cover', height=190, speed=3, title='numbered',
                     ending={True: ('Crash', RED), False: ('Done: four tasks in a row', GREEN)})
    save(clip, output / 'slides_cover_three_cars.gif', 100)


def cut_in(act, output):
    """Side by side, real time: the same start with the FRONT place 30 m (cautious) or 12 m (aggressive) ahead."""
    narrow = dict(width=792, scaling=6.0, height=170, centre=0.55)
    cautious, _ = record(act, 'cut_in_cautious', title='Cautious cut-in: 30 m ahead', orders=False,
                         ending={True: ('Cautious: crash', RED), False: ('Cautious: 16 m gap, it slows to 11 m/s', GREEN)}, **narrow)
    aggressive, _ = record(act, 'cut_in', title='Aggressive cut-in: 12 m ahead', orders=False,
                           ending={True: ('Aggressive: crash', RED), False: ('Aggressive: 3 m gap, it brakes to 6 m/s', RED)}, **narrow)
    hold = max(len(cautious), len(aggressive)) + 15
    cautious += cautious[-1:] * (hold - len(cautious))
    aggressive += aggressive[-1:] * (hold - len(aggressive))
    save(columns([cautious, aggressive]), output / 'slides_cut_in.gif', 100)


def static_pass_static(act, output):
    clip, _ = record(act, 'static_pass_static', height=190, speed=2, title='numbered',
                     ending={True: ('Crash', RED), False: ('All four tasks done', GREEN)})
    save(clip, output / 'slides_static_pass_static.gif', 100)


def from_behind(act, output):
    """Side by side, real time: car A replayed (it ignores our car) and car A reacting (IDM brakes for our car)."""
    narrow = dict(width=792, scaling=6.0, height=170)
    replayed, crash = record(act, 'from_behind', replayed=True, title='Replayed: car A ignores our car', orders=False,
                             ending={True: ('Replayed: car A hits our car', RED), False: ('Replayed: no crash', GREEN)}, **narrow)
    reactive, _ = record(act, 'from_behind', title='Reacting: car A sees our car', orders=False,
                         ending={True: ('Reacting: crash', RED), False: ('Reacting: car A braked, no crash', GREEN)}, **narrow)
    replayed += replayed[-1:] * (len(reactive) - len(replayed))
    save(columns([replayed, reactive]), output / 'slides_from_behind.gif', 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('clip', choices=('three_scenes', 'static_pass_static', 'from_behind', 'cover', 'cut_in'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results') / 'scenarios')
    args = parser.parse_args()
    model = PPO.load(args.model, device='cpu')

    def act(obs):
        return int(model.predict(obs, deterministic=True)[0])

    {'three_scenes': three_scenes, 'static_pass_static': static_pass_static, 'from_behind': from_behind, 'cover': cover,
     'cut_in': cut_in}[args.clip](act, args.output)


if __name__ == '__main__':
    main()
