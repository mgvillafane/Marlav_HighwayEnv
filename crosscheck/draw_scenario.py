"""Draw the single-car scenario and its four tasks to scale: python -B -m crosscheck.draw_scenario

Distances come from base's saved configuration. Everything is drawn relative to the traffic car.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as Curve

from crosscheck.setups import BASE_METADATA, ROOT

ENV, GOAL = (BASE_METADATA["environment"][key] for key in ("env_config", "goal_config"))
LANE, LANES = GOAL["maneuver_guidance"]["lane_width"], ENV["lanes_count"]
GAP, FRONT, BACK = ENV["lead_vehicle_gap"], GOAL["slot_offsets"]["front"], GOAL["slot_offsets"]["back"]
ALONG, ACROSS = GOAL["radius"], GOAL["lateral_tolerance"]
LOW, HIGH = ENV["traffic_speed_range"]
CAR_LENGTH, CAR_WIDTH = 5.0, 2.0
EGO, TRAFFIC, TARGET, INK, MUTED = "#1f6feb", "#4b5563", "#15803d", "#111827", "#5b6472"
# Goal centre relative to the traffic car; y points to the driver's left, traffic car in the middle lane.
GOALS = {"FRONT": (FRONT, 0), "BACK": (-BACK, 0), "LEFT": (0, LANE), "RIGHT": (0, -LANE)}
number = lambda value: f"{value:g}"


def road(ax, left, right):
    half = LANES * LANE / 2
    ax.add_patch(Rectangle((left, -half), right - left, 2 * half, color="#e9ebee", lw=0, zorder=0))
    for k in range(LANES + 1):
        edge = k in (0, LANES)
        ax.plot([left, right], [-half + k * LANE] * 2, color="#6b7280" if edge else "white",
                lw=1.8 if edge else 2.2, ls="-" if edge else (0, (6, 5)), zorder=1)
    ax.set_xlim(left, right)
    ax.set_aspect("equal")
    ax.axis("off")


def car(ax, x, y, color, label=None, ghost=False):
    ax.add_patch(FancyBboxPatch((x - CAR_LENGTH / 2 + .4, y - CAR_WIDTH / 2 + .4), CAR_LENGTH - .8, CAR_WIDTH - .8,
                                boxstyle="round,pad=0.4", fc="none" if ghost else color, ec=color,
                                lw=1.3, ls=(0, (3, 2)) if ghost else "-", zorder=5))
    if label:
        ax.text(x, y - .05, label, color="white", ha="center", va="center", fontsize=9.5, weight="bold", zorder=6)


def target(ax, x, y, label=None):
    ax.add_patch(Rectangle((x - ALONG, y - ACROSS), 2 * ALONG, 2 * ACROSS, fc="#bbf7d0", ec=TARGET, lw=1.8,
                           alpha=.9, zorder=2))
    if label:
        ax.text(x, y, label, color="#14532d", ha="center", va="center", fontsize=11.5, weight="bold", zorder=7)


def measure(ax, x0, x1, y, text):
    ax.annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2, y - .5, text, ha="center", va="top", fontsize=11, color=INK)


def route(ax, points):
    """Smooth lane changes between (x, y) points."""
    vertices, codes = [points[0]], [Curve.MOVETO]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        middle = (x0 + x1) / 2
        vertices += [(middle, y0), (middle, y1), (x1, y1)]
        codes += [Curve.CURVE4] * 3
    ax.add_patch(FancyArrowPatch(path=Curve(vertices, codes), arrowstyle="-|>", mutation_scale=17, color=EGO,
                                 lw=2.4, zorder=4, capstyle="butt"))


def main():
    fig = plt.figure(figsize=(14, 9.6), facecolor="white")
    plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
    fig.text(.035, .962, "The training scenario and its four tasks", fontsize=21, weight="bold", color=INK)
    fig.text(.035, .930, f"One trained car and one traffic car on a straight {LANES}-lane road. Each episode asks for one "
             f"task, chosen at random, within {number(ENV['duration'])} seconds.", fontsize=12.5, color=MUTED)

    ax = fig.add_axes([.035, .555, .93, .339])
    road(ax, -44, 34)
    ax.set_ylim(-10, 9.5)
    for lane in (LANE, -LANE):
        car(ax, -GAP, lane, EGO, ghost=True)
    for name, (x, y) in GOALS.items():
        target(ax, x, y, name)
    car(ax, -GAP, 0, EGO, "MODEL")
    car(ax, 0, 0, TRAFFIC, "CAR")
    measure(ax, -GAP, 0, -7.1, f"{number(GAP)} m at the start")
    measure(ax, 0, FRONT, -7.1, f"{number(FRONT)} m")
    ax.annotate("", (-BACK, 7.1), (0, 7.1), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
    ax.text(-BACK / 2, 7.6, f"{number(BACK)} m", ha="center", va="bottom", fontsize=11, color=INK)
    ax.text(-44, 7.1, f"Trained car: starts at {number(GOAL['initial_speed'])} m/s, in any lane", color=EGO, fontsize=12,
            ha="left", va="bottom", weight="bold")
    ax.text(1.8, 7.1, f"Traffic car: constant {number(LOW)}–{number(HIGH)} m/s, keeps its lane", color=TRAFFIC,
            fontsize=12, ha="left", va="bottom", weight="bold")
    ax.annotate("", (33, 0), (28, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))
    ax.text(30.3, .45, "driving", color=MUTED, fontsize=10.5, ha="center", va="bottom")
    ax.text(33.6, -6.6, f"Lanes {number(LANE)} m wide", color=MUTED, fontsize=10.5, va="top", ha="right")

    tasks = [
        ("FRONT", "overtake and settle ahead", f"Change lane, pass, and return {number(FRONT)} m ahead of the car.",
         [(-GAP + 2.5, 0), (-15, LANE), (6, LANE), (FRONT, 0)]),
        ("BACK", "follow from behind", f"Close the gap, slow down, and stay {number(BACK)} m behind the car.",
         [(-GAP + 2.5, 0), (-BACK, 0)]),
        ("LEFT", "drive alongside on the left", "Move one lane to the left of the car and draw level with it.",
         [(-GAP + 2.5, 0), (-13, LANE), (0, LANE)]),
        ("RIGHT", "drive alongside on the right", "Move one lane to the right of the car and draw level with it.",
         [(-GAP + 2.5, 0), (-13, -LANE), (0, -LANE)])]
    for index, (name, title, text, points) in enumerate(tasks):
        left, bottom = .035 + .475 * (index % 2), .365 - .215 * (index // 2)
        ax = fig.add_axes([left, bottom, .455, .115])
        road(ax, -42, 30.7)
        ax.set_ylim(-6.3, 6.3)
        target(ax, *GOALS[name])
        car(ax, -GAP, 0, EGO)
        car(ax, 0, 0, TRAFFIC)
        route(ax, points)
        fig.text(left, bottom + .150, name, fontsize=14, weight="bold", color=TARGET)
        fig.text(left + .062, bottom + .150, title, fontsize=13, weight="bold", color=INK)
        fig.text(left, bottom + .126, text, fontsize=11.5, color=MUTED)

    fig.text(.035, .098, "Success", fontsize=13, weight="bold", color=TARGET)
    fig.text(.115, .098, f"Centre of the trained car inside the green box (±{number(ALONG)} m along, ±{number(ACROSS)} m across), "
             f"speed within {number(GOAL['speed_tolerance'])} m/s of the traffic car, for {number(GOAL['hold_seconds'])} s.",
             fontsize=12, color=INK)
    fig.text(.035, .068, "Failure", fontsize=13, weight="bold", color="#b91c1c")
    fig.text(.115, .068, f"A crash, or {number(ENV['duration'])} s without success. In MetaDrive, also leaving the road.",
             fontsize=12, color=INK)
    fig.text(.035, .028, "Drawn to scale, relative to the moving traffic car: the green boxes move with it. Blue routes are "
             "examples; the model chooses its own. The traffic car can be in any lane that leaves room for the task.",
             fontsize=10.5, color=MUTED)
    (ROOT / "figures").mkdir(exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(ROOT / f"figures/scenario_and_tasks.{suffix}", dpi=170)


if __name__ == "__main__":
    main()
