"""Display the active goal, ordered plan, and stable vehicle IDs."""
import pygame

from baseline_dynamic_waypoint.rendering import SingleCarViewer


class TaskSequenceViewer(SingleCarViewer):
    def __init__(self, env, task, sequence):
        self.sequence = sequence
        super().__init__(env, task)

    def _draw_goal(self):
        if self.sequence.current_task is not None and self.sequence.current_task.is_pass:
            base, surface = self.task, self.sim_surface
            lane = self.env.road.network.get_lane(base.pass_lane_index)
            anchor_s, _ = lane.local_coordinates(base.anchor.position)
            s = anchor_s + self.sequence.current_task.pass_clearance
            tolerance = base.goal_config["lateral_tolerance"]
            points = [surface.pos2pix(*lane.position(s, lateral)) for lateral in (-tolerance, tolerance)]
            pygame.draw.line(surface, (65, 245, 125), points[0], points[1], 5)
            text = self.font.render(f"{self.sequence.current_task.slot.upper()}: +{self.sequence.current_task.pass_clearance:g} m", True, (65, 245, 125))
            surface.blit(text, (points[0][0] - text.get_width() // 2, min(p[1] for p in points) - 27))
        else:
            super()._draw_goal()
        for car_id, car in self.sequence.vehicle_registry.items():
            if car not in self.env.road.vehicles:
                continue
            x, y = self.sim_surface.pos2pix(*car.position)
            label = "EGO #" if car is self.env.vehicle else "CAR #"
            text = self.font.render(label + str(car_id), True, (245, 245, 255))
            label_y = y + 18 if car is self.env.vehicle else y - 32
            self.sim_surface.blit(text, (x - text.get_width() // 2, label_y))

    def _draw_hud(self):
        seq, base, surface = self.sequence, self.task, self.sim_surface
        green, amber, gray = (95, 240, 150), (255, 215, 105), (175, 190, 215)
        pygame.draw.rect(surface, (20, 27, 40), (0, 0, surface.get_width(), 100))
        done = seq.task_index == len(seq.tasks)
        title = "SEQUENCE COMPLETE" if done else (
            f"TASK {seq.task_index + 1}/{len(seq.tasks)}: {seq.resolved_slot.upper()} of car #{base.anchor_id}")
        title += f"    |    {self.env.time:.1f} s"
        if not done:
            title += f"    |    {base.status}"
        color = (255, 100, 100) if self.env.vehicle.crashed or getattr(base, "route_failed", False) else green
        surface.blit(self.font.render(title, True, color), (14, 8))
        x = 14
        for index, task in enumerate(seq.tasks):
            chosen = seq.resolved_slot if index == seq.task_index else task.slot
            text = f"{index + 1}. {chosen.upper().replace('_OR_', '/')} #{task.car_id}"
            color = green if index < seq.task_index else amber if index == seq.task_index else gray
            label = self.font.render(text + ("   >   " if index < len(seq.tasks) - 1 else ""), True, color)
            surface.blit(label, (x, 38))
            x += label.get_width()
        hold = base.hold_steps / base.env_config["policy_frequency"]
        detail = (f"Hold {hold:.1f}/{base.goal_config['hold_seconds']:.1f} s  |  "
                  f"Ego {self.env.vehicle.speed:.1f} m/s  |  Target {base.anchor.speed:.1f} m/s  |  "
                  f"Completed {len(seq.history)}/{len(seq.tasks)}")
        surface.blit(self.font.render(detail, True, gray), (14, 70))
        pygame.draw.rect(surface, (20, 27, 40), (0, surface.get_height() - 30, surface.get_width(), 30))
        caption = f"{seq.controller_label}  |  Continuous episode; goals advance only after completion"
        surface.blit(self.font.render(caption, True, gray), (14, surface.get_height() - 25))
