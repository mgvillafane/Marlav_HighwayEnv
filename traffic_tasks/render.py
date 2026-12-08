"""Draw one scenario (start picture and GIF):  python -B -m traffic_tasks.render MODEL.zip --seed 10042 --label "PPO"

Do not set SDL_VIDEODRIVER=dummy: the frames come out black.
"""
import argparse
from pathlib import Path

import pygame
from PIL import Image
from stable_baselines3 import PPO

from baseline_dynamic_waypoint.rendering import GREEN, MAGENTA, SingleCarViewer
from traffic_tasks.environment import make_env


class TrafficViewer(SingleCarViewer):
    """Every car's number and speed (m/s), the target car in magenta and its goal box in green."""
    def __init__(self, env, sequence, label):
        super().__init__(env, sequence.base)
        self.sequence, self.label = sequence, label
        self.small_font = pygame.font.Font(None, 21)

    def _draw_goal(self):
        base, surface, task = self.task, self.sim_surface, self.sequence.current_task
        target = None if task is None or task.car_id is None else base.anchor
        for number, car in enumerate(self.env.road.vehicles):
            x, y = surface.pos2pix(*car.position)
            text = 'EGO' if car is self.env.vehicle else f'#{number}'
            image = self.small_font.render(f'{text} {car.speed:.1f}', True,
                                           MAGENTA if car is target else (245, 245, 255))
            surface.blit(image, (x + 21, y - image.get_height() // 2))  # Beside the car, inside its lane.
            if car is target:
                pygame.draw.rect(surface, MAGENTA, (x - 19, y - 10, 38, 20), 3)
        if task is None:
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
        if task is None:
            title = 'ALL SIX TASKS COMPLETE'
        else:
            car = '' if task.car_id is None else f' of car #{task.car_id}'
            left = max(0.0, sequence.timeout - (self.env.time - sequence.task_started_at))
            title = (f'Task {sequence.task_index + 1}/{sequence.task_count}: '
                     f'{task.slot.upper().replace("_", " ")}{car}   |   {left:.1f} of {sequence.timeout:.1f} s left')
        failed = self.env.vehicle.crashed or self.task.status in ('TASK TIMED OUT', 'PASS ROUTE VIOLATION')
        title += f'   |   {self.task.status}' if failed else ''
        surface.blit(self.title_font.render(title, True, (255, 105, 105) if failed else GREEN), (14, 8))
        surface.blit(self.font.render(f'Time {self.env.time:.1f} s   |   Ego {self.env.vehicle.speed:.1f} m/s   |   '
                                      f'{len(self.task.traffic)} cars   |   {self.label}', True, white), (14, 42))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--seed', type=int, default=10042)
    parser.add_argument('--label', default='PPO')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results') / 'scenarios')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, env = PPO.load(args.model, device='cpu'), make_env(render_mode='rgb_array')
    try:
        obs, info = env.reset(seed=args.seed)
        env.base.highway.viewer = TrafficViewer(env.base.highway, env, args.label)
        frames, done, step = [Image.fromarray(env.render())], False, 0
        for number, car in enumerate(env.base.highway.road.vehicles):
            gap = car.position[0] - env.base.highway.vehicle.position[0]
            print(f'car {number}: lane {car.lane_index[2]}, {gap:+.0f} m, {car.speed:.1f} m/s')
        while not done:
            obs, _, terminated, truncated, info = env.step(int(model.predict(obs, deterministic=True)[0]))
            done, step = terminated or truncated, step + 1
            if step % 2 == 0 or done or info['task_completed']:
                frames.append(Image.fromarray(env.render()))
    finally:
        env.close()
    frames[0].save(args.output / f'seed{args.seed}_start.png')
    # One palette for the whole GIF, without dithering, so each car keeps its colour.
    size = (900, round(900 * frames[0].height / frames[0].width))
    ends = Image.new('RGB', (size[0], 2 * size[1]))
    for row, frame in enumerate((frames[0], frames[-1])):
        ends.paste(frame.resize(size), (0, row * size[1]))
    palette = ends.quantize(256, method=Image.Quantize.MAXCOVERAGE)
    small = [frame.resize(size, Image.LANCZOS).quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    small[0].save(args.output / f'seed{args.seed}.gif', save_all=True, append_images=small[1:],
                  duration=[1500] + [100] * (len(small) - 2) + [2500], loop=0)
    for draw in info['sampled_tasks']:
        print(draw['task_index'] + 1, draw['slot'], 'car', draw['car_id'], f'goal {draw["goal_distance"]:.0f} m away, limit {draw["time_limit"]:.1f} s, '
              f'starts at {draw["started_at"]:.1f} s')
    print(info['termination_reason'], f'{info["completed_tasks"]}/6', f'{info["elapsed_time"]:.1f} s', len(frames), 'frames')


if __name__ == '__main__':
    main()
