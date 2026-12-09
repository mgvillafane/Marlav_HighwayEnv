"""Draw one scenario (start picture and GIF) until a crash, a timeout or --max-tasks finished tasks:

    python -B -m traffic_tasks.render MODEL.zip --seed 10020 --label "PPO"

--overtake-all draws an episode of overtake_all.py, until every car is overtaken. --mp4 writes an MP4 instead of a GIF,
for long episodes. --speed is how many times faster than real time it plays (2 by default).

Do not set SDL_VIDEODRIVER=dummy: the frames come out black.
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pygame
from PIL import Image
from stable_baselines3 import PPO

from baseline_dynamic_waypoint.rendering import GREEN, MAGENTA, SingleCarViewer
from traffic_tasks.environment import make_env
from traffic_tasks.overtake_all import make_overtake_env


class TrafficViewer(SingleCarViewer):
    """Every car's number, the target car in magenta and its goal box in green."""
    def __init__(self, env, sequence, label):
        super().__init__(env, sequence.base)
        self.sequence, self.label = sequence, label
        self.small_font = pygame.font.Font(None, 21)

    def _draw_goal(self):
        base, surface, task = self.task, self.sim_surface, self.sequence.current_task
        target = None if task.car_id is None else base.anchor
        for number, car in enumerate(self.env.road.vehicles):
            x, y = surface.pos2pix(*car.position)
            image = self.small_font.render('EGO' if car is self.env.vehicle else f'#{number}', True,
                                           MAGENTA if car is target else (245, 245, 255))
            surface.blit(image, (x + 21, y - image.get_height() // 2))  # Beside the car, inside its lane.
            if car is target:
                pygame.draw.rect(surface, MAGENTA, (x - 19, y - 10, 38, 20), 3)
        if getattr(self.sequence, 'all_overtaken', False):
            return
        lane = self.env.road.network.get_lane(base.slot_lane_index)
        along, _ = lane.local_coordinates(base.goal_position)
        radius, across = base.goal_config['radius'], base.goal_config['lateral_tolerance']
        pygame.draw.polygon(surface, GREEN, self._world_polygon(lane, (along - radius, along + radius),
                                                                (-across, across)), 3)

    def _draw_hud(self):
        sequence, surface, task = self.sequence, self.sim_surface, self.sequence.current_task
        white, width = (225, 232, 245), surface.get_width()
        pygame.draw.rect(surface, (20, 27, 40), (0, 0, width, 70))
        car = '' if task.car_id is None else f' of car #{task.car_id}'
        left = max(0.0, sequence.timeout - (self.env.time - sequence.task_started_at))
        title = (f'{sequence.task_index} done   |   Now: {task.slot.upper().replace("_", " ")}{car}   |   '
                 f'{left:.1f} of {sequence.timeout:.1f} s left')
        if hasattr(sequence, 'overtaken'):
            cars, count = len(self.task.traffic), len(sequence.overtaken)
            title = (f'ALL {cars} CARS OVERTAKEN' if count == cars
                     else title.replace(f'{sequence.task_index} done', f'{count} of {cars} overtaken', 1))
        failed = self.task.status in ('COLLISION', 'TASK TIMED OUT')
        title += f'   |   {self.task.status}' if failed else ''
        surface.blit(self.title_font.render(title, True, (255, 105, 105) if failed else GREEN), (14, 8))
        surface.blit(self.font.render(f'Time {self.env.time:.1f} s   |   '
                                      f'{len(self.task.traffic)} cars   |   {self.label}', True, white), (14, 42))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--seed', type=int, default=10020)
    parser.add_argument('--max-tasks', type=int, default=6)
    parser.add_argument('--overtake-all', action='store_true')
    parser.add_argument('--mp4', action='store_true')
    parser.add_argument('--speed', type=int, default=2)
    parser.add_argument('--name', help='File name, instead of seed<SEED>.')
    parser.add_argument('--label', default='PPO')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results') / 'scenarios')
    args = parser.parse_args()
    name = args.name or f'seed{args.seed}'
    args.output.mkdir(parents=True, exist_ok=True)
    model = PPO.load(args.model, device='cpu')
    env = (make_overtake_env if args.overtake_all else make_env)(render_mode='rgb_array')
    writer = imageio.get_writer(args.output / f'{name}.mp4', fps=20, macro_block_size=8) if args.mp4 else None
    frames = []

    def add_frame():
        frame = env.render()
        if writer:
            writer.append_data(np.asarray(frame))
        if not writer or not frames:  # An MP4 is written as it goes: long episodes do not fit in memory.
            frames.append(Image.fromarray(frame))

    try:
        obs, _ = env.reset(seed=args.seed)
        env.base.highway.viewer = TrafficViewer(env.base.highway, env, args.label)
        ended, step = False, 0
        every = max(1, args.speed // 2) if writer else args.speed  # 10 decisions/s; 20 (MP4) or 10 (GIF) frames/s.
        add_frame()
        for number, car in enumerate(env.base.highway.road.vehicles):
            gap = car.position[0] - env.base.highway.vehicle.position[0]
            print(f'car {number}: lane {car.lane_index[2]}, {gap:+.0f} m, {car.speed:.1f} m/s')
        while not ended and not (env.all_overtaken if args.overtake_all else env.task_index >= args.max_tasks):
            obs, _, ended, _, info = env.step(int(model.predict(obs, deterministic=True)[0]))
            step += 1
            if step % every == 0 or ended or (info['is_success'] and not writer):
                add_frame()
        for draw in env.draws[:env.task_index + ended]:
            print(draw['task_index'] + 1, draw['slot'], 'car', draw['car_id'], f'goal {draw["goal_distance"]:.0f} m away, '
                  f'limit {draw["time_limit"]:.1f} s, starts at {draw["started_at"]:.1f} s')
        if args.overtake_all and not ended:
            add_frame()
        for _ in range(40 if writer else 0):  # Hold the ending for 2 s.
            add_frame()
        print(env.base.status if ended else 'all overtaken' if args.overtake_all else 'stopped at --max-tasks', f'{env.task_index} tasks done',
              f'{env.base.highway.time:.1f} s')
    finally:
        env.close()
        if writer:
            writer.close()
    frames[0].save(args.output / f'{name}_start.png')
    if writer:
        return
    # One palette for the whole GIF, without dithering, so each car keeps its colour.
    size = (900, round(900 * frames[0].height / frames[0].width))
    ends = Image.new('RGB', (size[0], 2 * size[1]))
    for row, frame in enumerate((frames[0], frames[-1])):
        ends.paste(frame.resize(size), (0, row * size[1]))
    palette = ends.quantize(256, method=Image.Quantize.MAXCOVERAGE)
    small = [frame.resize(size, Image.LANCZOS).quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    small[0].save(args.output / f'{name}.gif', save_all=True, append_images=small[1:],
                  duration=[1500] + [100] * (len(small) - 2) + [2500], loop=0)


if __name__ == '__main__':
    main()
