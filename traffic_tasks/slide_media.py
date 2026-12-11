"""The GIFs of the presentation: large cars, short captions, and the automaton drawn under a scripted scenario.

    python -B -m traffic_tasks.slide_media MODEL.zip compare --seed 63221
    python -B -m traffic_tasks.slide_media MODEL.zip before --seed 63146
    python -B -m traffic_tasks.slide_media MODEL.zip untrained --seed 12003
    python -B -m traffic_tasks.slide_media MODEL.zip scenario --scenario two_cars --seed 62008
    python -B -m traffic_tasks.slide_media MODEL.zip scenario --scenario cut_in --seed 62045
    python -B -m traffic_tasks.slide_media MODEL.zip swap --seed 62010
    python -B -m traffic_tasks.slide_media MODEL.zip overtake --seed 61010
    python -B -m traffic_tasks.slide_media MODEL.zip orders --seed 64010
    python -B -m traffic_tasks.slide_media MODEL.zip ending --seed 60151
    python -B -m traffic_tasks.slide_media MODEL.zip chain --seed 65172
    python -B -m traffic_tasks.slide_media MODEL.zip replay --seed 60079
    python -B -m traffic_tasks.slide_media MODEL.zip cover --scenario two_overtakes --seed 66092

Our car is blue, traffic amber, the named car magenta and the goal green. Do not set SDL_VIDEODRIVER=dummy.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from baseline_dynamic_waypoint.config import MODELS_DIR
from baseline_dynamic_waypoint.evaluate import load_experiment
from baseline_dynamic_waypoint.rendering import GREEN, MAGENTA, SingleCarViewer
from traffic_tasks.environment import TrafficSequenceEnv, load_configuration, make_env
from traffic_tasks.fixed_vs_moving import drive as drive_goal, make_fixed_env
from traffic_tasks.overtake_all import make_overtake_env
from traffic_tasks.reactive_vs_replay import ignore_ego
from traffic_tasks.scenarios import MAX_SECONDS, make_scenario_env, start


INK, ASPHALT, WHITE, MUTED, RED = (20, 27, 40), (58, 64, 77), (243, 241, 236), (150, 160, 178), (255, 116, 104)
WIDTH, ROAD_HEIGHT, BAR_HEIGHT = 1600, 190, 66
ORDERS = {'pass_left': 'pass car A on the left', 'pass_right': 'pass car A on the right', 'front': 'get in front of car A',
          'back': 'get behind car A', 'left': 'drive on the left of car A', 'right': 'drive on the right of car A',
          'static': 'drive through the fixed point'}


def font(size, bold=True):
    return ImageFont.truetype('C:/Windows/Fonts/' + ('segoeuib.ttf' if bold else 'segoeui.ttf'), size)


class SlideViewer(SingleCarViewer):
    def __init__(self, sequence, letters):
        super().__init__(sequence.base.highway, sequence.base)
        self.sequence, self.letters = sequence, letters  # letters(): {car: name}
        self.label_font = pygame.font.SysFont('segoeui', 24, bold=True)
        self.sim_surface.GREY = ASPHALT
        self.show_goal = True

    def window_position(self):
        return np.array([self.env.vehicle.position[0], 4.0])  # The road stays in place when ego changes lanes.

    def _draw_goal(self):
        base, surface, letters = self.task, self.sim_surface, self.letters()
        target = None if getattr(base, 'static_waypoint', None) is not None else base.anchor
        if self.show_goal:
            lane = self.env.road.network.get_lane(base.slot_lane_index)
            along, _ = lane.local_coordinates(base.goal_position)
            radius, across = base.goal_config['radius'], base.goal_config['lateral_tolerance']
            pygame.draw.polygon(surface, GREEN, self._world_polygon(lane, (along - radius, along + radius),
                                                                    (-across, across)), 4)
        for car in self.env.road.vehicles:
            x, y = surface.pos2pix(*car.position)
            name = 'our car' if car is self.env.vehicle else letters.get(car, '')
            if car is not self.env.vehicle and (name or car is target and self.show_goal):
                pygame.draw.rect(surface, MAGENTA, (x - 31, y - 15, 62, 30), 4)
            image = self.label_font.render(name, True, (120, 205, 255) if car is self.env.vehicle else MAGENTA)
            place = (x - 34 - image.get_width(), y - image.get_height() // 2)
            if name and not self._covers_a_car(car, place, image):  # The box keeps it readable over a lane line.
                pygame.draw.rect(surface, ASPHALT, (*place, image.get_width(), image.get_height()))
                surface.blit(image, place)

    def _covers_a_car(self, named, place, image):
        box = pygame.Rect(*place, image.get_width(), image.get_height())
        return any(box.colliderect(pygame.Rect(x - 33, y - 17, 66, 34)) for x, y in
                   (self.sim_surface.pos2pix(*car.position) for car in self.env.road.vehicles if car is not named))

    def _draw_hud(self):
        pass


def wide(env):
    """Zoom in on the road. Call before the first reset."""
    env.base.highway.config.update(screen_width=WIDTH, screen_height=ROAD_HEIGHT, scaling=10.0,
                                   centering_position=[0.36, 0.5])
    return env


def bar(text, colour=WHITE, right=''):
    image = Image.new('RGB', (WIDTH, BAR_HEIGHT), INK)
    draw = ImageDraw.Draw(image)
    draw.text((22, BAR_HEIGHT // 2), text, fill=colour, font=font(32), anchor='lm')
    draw.text((WIDTH - 22, BAR_HEIGHT // 2), right, fill=MUTED, font=font(28, False), anchor='rm')
    return image


def stack(*images):
    result = Image.new('RGB', (WIDTH, sum(image.height for image in images)), INK)
    top = 0
    for image in images:
        result.paste(image, (0, top))
        top += image.height
    return result


def automaton(script, state, failed=False):
    """The states as circles: done ones filled green, the current one outlined, then the accepting state."""
    scale, height = 2, 170
    image = Image.new('RGB', (WIDTH * scale, height * scale), INK)
    draw = ImageDraw.Draw(image)
    count = len(script) + 1
    xs, y, r = [int((i + 0.5) * WIDTH * scale / count) for i in range(count)], 62 * scale, 34 * scale
    for i, x in enumerate(xs):
        done, now = i < state or (i == state == count - 1), i == state
        if i + 1 < count:
            end = xs[i + 1] - r - 8 * scale
            colour = GREEN if i < state else (88, 98, 118)
            draw.line((x + r, y, end - 12 * scale, y), fill=colour, width=4 * scale)
            draw.polygon([(end, y), (end - 18 * scale, y - 10 * scale), (end - 18 * scale, y + 10 * scale)], fill=colour)
        edge = RED if now and failed else GREEN if done or now else (88, 98, 118)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=GREEN if done else INK, outline=edge, width=(6 if now else 4) * scale)
        if i == count - 1:
            inner = r - 10 * scale
            draw.ellipse((x - inner, y - inner, x + inner, y + inner), outline=INK if done else edge, width=3 * scale)
        else:
            draw.text((x, y), str(i + 1), fill=INK if done else WHITE if now else MUTED, font=font(32 * scale), anchor='mm')
        if i == count - 1:
            text = 'done'
        else:
            task, name = script[i]
            text = {'back': 'BACK', 'pass': 'PASS', 'front': 'FRONT', 'left': 'LEFT', 'right': 'RIGHT',
                    'static': 'STATIC point'}[task] + (f' {name}' if task == 'pass' else f' of {name}' if name else '')
        draw.text((x, 130 * scale), text, fill=WHITE if done or now else MUTED, font=font(30 * scale, now), anchor='mm')
    return image.resize((WIDTH, height), Image.LANCZOS)


def save(frames, path, milliseconds, first=1200, last=3000):
    sample = Image.new('RGB', (WIDTH, 3 * frames[0].height))
    for row, frame in enumerate((frames[0], frames[len(frames) // 2], frames[-1])):
        sample.paste(frame, (0, row * frame.height))
    palette = sample.quantize(128, method=Image.Quantize.MAXCOVERAGE)
    small = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    small[0].save(path, save_all=True, append_images=small[1:], loop=0,
                  duration=[first] + [milliseconds] * (len(small) - 2) + [last])
    frames[0].save(path.with_name(path.stem + '_first.png'))
    frames[-1].save(path.with_name(path.stem + '_last.png'))
    print(path, f'{len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB')


def compare(act, seed, output):
    """The same start twice: a fixed point where the place in front of car A is now, and the moving goal."""
    clips = []
    for seconds_ahead in (0, None):
        env, frames, named = wide(make_fixed_env(seconds_ahead, render_mode='rgb_array')), [], []
        fixed = seconds_ahead is not None
        title = 'Goal: a fixed point on the road' if fixed else 'Goal: in front of car A, wherever it goes'

        def each(result=None):
            if not isinstance(env.base.highway.viewer, SlideViewer):
                named.append(env.car)  # Finishing the task draws another car.
                env.base.highway.viewer = SlideViewer(env, lambda: {named[0]: 'A'})
            env.base.highway.viewer.show_goal = result is None
            road = Image.fromarray(env.render())
            text, colour = (title, WHITE) if result is None else result
            frames.append(stack(bar(text, colour, f'{env.base.highway.time:.1f} s'), road))

        row = drive_goal(env, seed, act, each)
        print(row)
        if fixed:
            # Reaching the point ends this task; draw the road as it is at that moment.
            each((f'Point {"reached" if row["result"] == "reached" else row["result"]}, but car A is '
                  f'{-row["ahead"]:.0f} m ahead', RED))
        else:
            each(('Our car is now in front of car A', GREEN))
        clips.append(frames)
        env.close()
    length = max(map(len, clips))
    gap = Image.new('RGB', (WIDTH, 26), WHITE)
    frames = [stack(clips[0][min(i, len(clips[0]) - 1)], gap, clips[1][min(i, len(clips[1]) - 1)]) for i in range(length)]
    save(frames, output / f'slides_compare_{seed}.gif', 100)


def before(act, seed, output, early_seed=10007, speed=2):
    """In front of car A: the early model with a moving goal and lane and speed rewards (0 of 15), then this model."""
    model, env, _ = load_experiment(MODELS_DIR / 'ppo_hold5s_1m_shaped_seed7.zip', 'rgb_array')
    env.highway.config.update(screen_width=WIDTH, screen_height=ROAD_HEIGHT, scaling=10.0, centering_position=[0.36, 0.5])
    obs, _ = env.reset(seed=early_seed, options={'slot': 'front'})
    viewer = env.highway.viewer = SlideViewer(SimpleNamespace(base=env), lambda: {env.anchor: 'A'})
    clips, frames, ended, step = [], [], False, 0

    def each(text, colour=WHITE):
        frames.append(stack(bar(text, colour, f'{env.highway.time:.1f} s'), Image.fromarray(env.render())))

    each('An early model: “Get in front of car A”')
    while not ended:
        obs, _, terminated, truncated, info = env.step(int(model.predict(obs, deterministic=True)[0]))
        ended, step = terminated or truncated, step + 1
        if step % speed == 0 and not ended:
            each('An early model: “Get in front of car A”')
    viewer.show_goal = False
    behind = env.anchor.position[0] - env.highway.vehicle.position[0]
    each(f'Out of time, still {behind:.0f} m behind car A', RED)
    print('early model', info['termination_reason'], f'{behind:.1f} m behind')
    clips.append(frames)
    env.close()

    env, late, named = wide(make_fixed_env(None, render_mode='rgb_array')), [], []

    def each_late(result=None):
        if not named:
            named.append(env.car)
            env.base.highway.viewer = SlideViewer(env, lambda: {named[0]: 'A'})
        env.base.highway.viewer.show_goal = result is None
        text, colour = result or ('The final model: “Get in front of car A”', WHITE)
        late.append(stack(bar(text, colour, f'{env.base.highway.time:.1f} s'), Image.fromarray(env.render())))

    print('final model', drive_goal(env, seed, act, each_late))
    late = late[::speed]
    each_late(('In front of car A', GREEN))
    clips.append(late)
    env.close()
    gap = Image.new('RGB', (WIDTH, 26), WHITE)
    frames = [stack(clips[0][min(i, len(clips[0]) - 1)], gap, clips[1][min(i, len(clips[1]) - 1)])
              for i in range(max(map(len, clips)))]
    save(frames, output / f'slides_before_{seed}.gif', 100)


def untrained(act, seed, output):
    """The same network with random weights, as on the first day of training."""
    env, frames = wide(make_env(render_mode='rgb_array')), []
    fresh = act.model.policy_class(act.model.observation_space, act.model.action_space, lambda _: 0.0,
                                   **act.model.policy_kwargs)
    obs, _ = env.reset(seed=seed)
    set_random_seed(seed)
    viewer = env.base.highway.viewer = SlideViewer(env, lambda: {} if env.current_task.slot == 'static' else {env.base.anchor: 'A'})
    ended = False
    while not ended:
        frames.append(stack(bar(f'Before training. Task: {ORDERS[env.current_task.slot]}', WHITE, f'{env.base.highway.time:.1f} s'),
                            Image.fromarray(env.render())))
        obs, _, ended, _, info = env.step(int(fresh.predict(obs, deterministic=False)[0]))
    viewer.show_goal = False
    crash = info['is_collision']
    frames.append(stack(bar(f'{"Crash" if crash else "Out of time"} after {env.base.highway.time:.0f} seconds', RED), Image.fromarray(env.render())))
    print(seed, 'crash' if crash else 'timeout', f'{env.base.highway.time:.1f} s', env.task_index, 'tasks done')
    env.close()
    save(frames, output / f'slides_untrained_{seed}.gif', 100)


def scenario_frames(act, name, seed, speed=2, states=True):
    env, frames = wide(make_scenario_env(name, render_mode='rgb_array')), []
    obs = start(env, seed)
    env.base.highway.viewer = SlideViewer(env, lambda: {car: letter for letter, car in env.cars.items()})

    def each(text, colour=WHITE, failed=False):
        road = Image.fromarray(env.render())
        rows = [bar(text, colour, f'{env.base.highway.time:.1f} s'), road]
        frames.append(stack(*rows, automaton(env.script, env.state, failed)) if states else stack(*rows))

    def now():
        if env.waiting:
            return 'Waiting until the next place is free'
        name = next((name for name, car in env.cars.items() if car is env.base.anchor), '')
        return 'Now: ' + ORDERS[env.current_task.slot].replace('car A', f'car {name}')

    each(now())
    ended, step = False, 0
    while not (ended or env.accepted or env.base.highway.time >= MAX_SECONDS):
        obs, _, ended, _, info = env.step(act(obs))
        step += 1
        if step % speed == 0 and not (ended or env.accepted):
            each(now())
    env.base.highway.viewer.show_goal = False
    each('Scenario finished' if env.accepted else 'Crash' if ended and info['is_collision'] else 'Out of time',
         GREEN if env.accepted else RED, not env.accepted)
    print(name, seed, 'accepted' if env.accepted else 'rejected', f'{env.base.highway.time:.1f} s',
          [draw['slot'] for draw in env.history], 'waits', env.waits, 'cars', len(env.base.traffic))
    env.close()
    return frames


def scenario(act, name, seed, output):
    save(scenario_frames(act, name, seed), output / f'slides_{name}_{seed}.gif', 100)


def cover(act, name, seed, output):
    """Scripted overtakes for the title slide: the task line and the road, no automaton. One overtake plays at twice
    real time, longer scripts at three times."""
    speed = 2 if name == 'cut_in' else 3
    save(scenario_frames(act, name, seed, speed=speed, states=False), output / f'slides_cover_{name}_{seed}.gif', 100)


def swap(act, seed, output):
    """LEFT to RIGHT of the same car, without and with a BACK state in between. Same start, real time."""
    clips = [scenario_frames(act, name, seed, speed=1) for name in ('left_to_right', 'left_back_right')]
    gap = Image.new('RGB', (WIDTH, 26), WHITE)
    frames = [stack(clips[0][min(i, len(clips[0]) - 1)], gap, clips[1][min(i, len(clips[1]) - 1)])
              for i in range(max(map(len, clips)))]
    save(frames, output / f'slides_swap_{seed}.gif', 100)


def overtake(act, seed, output, speed=3):
    env, frames = wide(make_overtake_env(render_mode='rgb_array')), []
    obs, _ = env.reset(seed=seed)
    env.base.highway.viewer = SlideViewer(env, dict)
    total = len(env.base.traffic)

    def each():
        road, count = Image.fromarray(env.render()), len(env.overtaken)
        frames.append(stack(bar(f'{count} of {total} cars overtaken', GREEN if count == total else WHITE,
                                f'{env.base.highway.time:.0f} s'), road))

    each()
    ended, step = False, 0
    while not (ended or env.all_overtaken):
        obs, _, ended, _, _ = env.step(act(obs))
        step += 1
        if step % speed == 0 and not env.all_overtaken:
            each()
    env.base.highway.viewer.show_goal = False
    each()
    print('overtaken', len(env.overtaken), 'of', total, f'{env.base.highway.time:.1f} s')
    env.close()
    save(frames, output / f'slides_overtake_{seed}.gif', 100)


def chain(act, seed, output, tasks=10, speed=3):
    """One random task after another among the traffic: fixed points and places around the car in the pink frame."""
    env, frames = wide(make_env(render_mode='rgb_array')), []
    obs, _ = env.reset(seed=seed)
    env.base.highway.viewer = SlideViewer(env, dict)

    def each(text=None, colour=WHITE):
        if text is None:
            order = ORDERS[env.current_task.slot].replace('car A', 'the pink car')
            text = f'Task {env.task_index + 1} of {tasks}: {order}'
        frames.append(stack(bar(text, colour, f'{env.base.highway.time:.0f} s'), Image.fromarray(env.render())))

    each()
    ended, step, info = False, 0, {}
    while not ended and env.task_index < tasks:
        obs, _, ended, _, info = env.step(act(obs))
        step += 1
        if step % speed == 0 and not ended and env.task_index < tasks:
            each()
    env.base.highway.viewer.show_goal = False
    done = env.task_index >= tasks
    each(f'{tasks} tasks done among {len(env.base.traffic)} cars' if done else env.base.status, GREEN if done else RED)
    print(seed, env.task_index, 'tasks', f'{env.base.highway.time:.1f} s', info.get('termination_reason'))
    env.close()
    save(frames, output / f'slides_chain_{seed}.gif', 100)


def replay(act, seed, output, after=15):
    """The same start twice, real time: traffic that ignores ego, then traffic that reacts (IDM)."""
    clips, crash_step = [], None
    for blind in (True, False):
        env, frames = wide(make_env(render_mode='rgb_array')), []
        env.base.highway.config['screen_height'] = 150
        obs, _ = env.reset(seed=seed)
        if blind:
            ignore_ego(env)
        viewer = env.base.highway.viewer = SlideViewer(env, dict)
        viewer.show_goal = False
        title = 'Replayed traffic: the other cars ignore our car' if blind else 'Reactive traffic: the other cars brake for our car'

        def each(text=title, colour=WHITE):
            frames.append(stack(bar(text, colour, f'{env.base.highway.time:.1f} s').crop((0, 8, WIDTH, 58)), Image.fromarray(env.render())))

        each()
        ended, step, info = False, 0, {}
        while not ended and (crash_step is None or step < crash_step + after):
            obs, _, ended, _, info = env.step(act(obs))
            step += 1
            if not ended:
                each()
        crash = bool(ended and info.get('is_collision'))
        if blind:
            crash_step = step
            each('Crash: a car from behind drove into ours' if crash else env.base.status, RED)
            frames += frames[-1:] * after
        else:
            each('No crash: the car behind slowed down' if not ended else env.base.status, GREEN if not ended else RED)
        print('ignores ego' if blind else 'reacts', 'crash' if crash else 'no crash', f'{env.base.highway.time:.1f} s', env.task_index, 'tasks')
        clips.append(frames)
        env.close()
    gap = Image.new('RGB', (WIDTH, 14), WHITE)
    frames = [stack(clips[0][min(i, len(clips[0]) - 1)], gap, clips[1][min(i, len(clips[1]) - 1)]) for i in range(max(map(len, clips)))]
    save(frames, output / f'slides_replay_{seed}.gif', 100)


class OrderEnv(TrafficSequenceEnv):
    """The first task is `order` for a car in the middle lane that could take any of the three orders."""
    order = 'back'

    def _choose(self):
        if self.draws:
            return 'static', 'static', None
        base, open_road = self.base, self.base.open_road()
        cars = [car for car in base.traffic if car.lane_index[2] == 1 and car.position[0] - base.highway.vehicle.position[0] > 25
                and all(base.can_host(car, slot, open_road) for slot in ('back', 'left', 'right', 'front'))]
        self.car = cars[0] if cars else None
        return self.order, self.order if cars else 'static', self.car


def orders(act, seed, output):
    """The same start three times, each with another order."""
    clips = []
    for order, title, ending in (('back', '“Get behind car A”', 'Behind car A'), ('right', '“Drive next to car A, on its right”', 'Next to car A'),
                                 ('front', '“Get in front of car A”', 'In front of car A')):
        env, frames = wide(OrderEnv(load_configuration(), render_mode='rgb_array')), []
        env.order = order
        env.base.highway.config['screen_height'] = 150
        obs, _ = env.reset(seed=seed)
        if env.car is None:
            print(seed, 'no car can take all three orders')
            return
        car, ended, info = env.car, False, {'is_success': False}
        viewer = env.base.highway.viewer = SlideViewer(env, lambda: {car: 'A'})

        def each(text, colour=WHITE):
            frames.append(stack(bar(text, colour, f'{env.base.highway.time:.1f} s').crop((0, 8, WIDTH, 58)), Image.fromarray(env.render())))

        each(title)
        while not (ended or info['is_success']):
            obs, _, ended, _, info = env.step(act(obs))
            if not (ended or info['is_success']):
                each(title)
        viewer.show_goal = False
        each(ending if info['is_success'] else env.base.status, GREEN if info['is_success'] else RED)
        print(order, env.base.status, 'success' if info['is_success'] else 'failed', f'{env.base.highway.time:.1f} s')
        clips.append(frames)
        env.close()
    gap = Image.new('RGB', (WIDTH, 14), WHITE)
    frames = []
    for i in range(max(map(len, clips))):
        a, b, c = (clip[min(i, len(clip) - 1)] for clip in clips)
        frames.append(stack(a, gap, b, gap, c))
    save(frames, output / f'slides_orders_{seed}.gif', 100)


def ending(act, seed, output, seconds=9):
    """The last seconds of a run that fails. A timeout is twice as long and plays at double speed, with both speeds."""
    env, frames = wide(make_env(render_mode='rgb_array')), []
    obs, _ = env.reset(seed=seed)
    env.base.highway.viewer = SlideViewer(env, lambda: {} if env.current_task.slot == 'static' else {env.base.anchor: 'A'})
    ended = False
    while not ended:
        task = env.current_task.slot
        left = env.timeout - (env.base.highway.time - env.task_started_at)
        speeds = f'our car {env.base.highway.vehicle.speed:.0f} m/s, car A {env.base.anchor.speed:.0f} m/s, '
        road = Image.fromarray(env.render())
        frames.append([stack(bar(f'Task: {ORDERS[task]}', WHITE, text + f'{left:.0f} s left'), road) for text in ('', speeds)])
        frames = frames[-int(20 * seconds):]
        obs, _, ended, _, info = env.step(act(obs))
    crash = info['is_collision']
    frames = [plain for plain, _ in frames[-int(10 * seconds):]] if crash else [both for _, both in frames[::2]]
    frames.append(stack(bar('Crash' if crash else 'Out of time', RED, ''), Image.fromarray(env.render())))
    print(seed, 'crash' if crash else 'timeout', env.task_index, 'tasks done, last', env.current_task.slot)
    env.close()
    save(frames, output / f'slides_ending_{seed}.gif', 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('clip', choices=('compare', 'before', 'untrained', 'scenario', 'swap', 'overtake', 'orders', 'ending', 'chain', 'replay', 'cover'))
    parser.add_argument('--scenario', default='cut_in_then_point')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results') / 'scenarios')
    args = parser.parse_args()
    model = PPO.load(args.model, device='cpu')

    def act(obs):
        return int(model.predict(obs, deterministic=True)[0])

    act.model = model

    if args.clip == 'compare':
        compare(act, args.seed, args.output)
    elif args.clip in ('scenario', 'cover'):
        (scenario if args.clip == 'scenario' else cover)(act, args.scenario, args.seed, args.output)
    else:
        {'before': before, 'untrained': untrained, 'swap': swap, 'overtake': overtake, 'orders': orders, 'ending': ending, 'chain': chain, 'replay': replay}[args.clip](act, args.seed, args.output)


if __name__ == '__main__':
    main()
