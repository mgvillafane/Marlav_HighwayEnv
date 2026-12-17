"""More timeout demos: Henry's-reward 10M model timing out, and Marcos's-reward 10M model on the same test episode.

Episodes are drawn at random (fixed seed, so it is not hand-picked): up to 2 per task type among all of Henry's
timeouts on the main test, preferring ones that time out within the first 3 tasks (shorter videos). Both models play
the episode up to the task Henry's model timed out on. Each case is one GIF, Henry's model on top.

    python -B -m long_runs.demos
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name('demos') / 'more'
SEEDS = (1007, 1107, 1207, 1307, 1407)
PER_TYPE = 2


def candidates():
    found = []
    for seed in SEEDS:
        henry = json.loads((ROOT / f'long_runs/test/main/pl_henry_seed{seed}.json').read_text())
        marcos = json.loads((ROOT / f'long_runs/test/main/pl_marcos_seed{seed}.json').read_text())
        last = {a['seed']: a for a in henry['attempts']}
        other = {(a['seed'], a['task_index']): a for a in marcos['attempts']}
        for row in henry['rows']:
            if row['timeout'] and row['completed'] <= 3:
                task = last[row['seed']]
                theirs = other.get((row['seed'], task['task_index']))
                same = theirs is not None and (theirs['slot'], theirs['car_id']) == (task['slot'], task['car_id'])
                marcos_outcome = ('done' if theirs['done'] else 'crash' if theirs['collision'] else 'timeout') if same \
                    else 'different task'
                found.append({'model_seed': seed, 'episode': row['seed'], 'slot': task['slot'],
                              'tasks_before': row['completed'], 'cars': row['cars'], 'marcos': marcos_outcome})
    return found


def choose(found, already):
    rng, chosen = random.Random(2026_12_16), []
    for slot in sorted({c['slot'] for c in found}):
        pool = [c for c in found if c['slot'] == slot and (c['model_seed'], c['episode']) not in already]
        chosen += rng.sample(pool, min(PER_TYPE, len(pool)))
    return chosen


def render(arm, case, name):
    label = f"{'Henry' if arm == 'henry' else 'Marcos'} reward, 10M, seed {case['model_seed']}"
    command = [sys.executable, '-B', '-m', 'traffic_tasks.render',
               str(ROOT / f"traffic_tasks/results/pl_{arm}_seed{case['model_seed']}/final.zip"),
               '--seed', str(case['episode']), '--max-tasks', str(case['tasks_before'] + 1), '--label', label,
               '--name', name, '--output', str(OUT / 'parts')]
    log = subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()
    return log[-1] if log else '?'


def frames(path):
    image, result = Image.open(path), []
    try:
        while True:
            result.append(image.convert('RGB').copy())
            image.seek(image.tell() + 1)
    except EOFError:
        return result


def stack(top, bottom, path):
    a, b = frames(top), frames(bottom)
    n = max(len(a), len(b))
    a, b = a + [a[-1]] * (n - len(a)), b + [b[-1]] * (n - len(b))
    w, h = a[0].size
    both = []
    for x, y in zip(a, b):
        frame = Image.new('RGB', (w, 2 * h + 6), (255, 255, 255))
        frame.paste(x, (0, 0)); frame.paste(y, (0, h + 6))
        both.append(frame)
    palette = Image.new('RGB', (w, 2 * (2 * h + 6)))
    palette.paste(both[0], (0, 0)); palette.paste(both[-1], (0, 2 * h + 6))
    palette = palette.quantize(256, method=Image.Quantize.MAXCOVERAGE)
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in both]
    small[0].save(path, save_all=True, append_images=small[1:], duration=[1500] + [100] * (n - 2) + [2500], loop=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    already = {(1007, 151016), (1407, 151080), (1407, 151025)}  # The first three demos.
    cases = choose(candidates(), already)
    jobs = []
    with ThreadPoolExecutor(8) as pool:
        for number, case in enumerate(cases, 1):
            case['name'] = f"{number:02d}_{case['slot']}_seed{case['model_seed']}_ep{case['episode']}"
            for arm in ('henry', 'marcos'):
                jobs.append((case, arm, pool.submit(render, arm, case, f"{case['name']}_{arm}")))
        for case, arm, job in jobs:
            case[f'{arm}_render'] = job.result()
    for case in cases:
        stack(OUT / 'parts' / f"{case['name']}_henry.gif", OUT / 'parts' / f"{case['name']}_marcos.gif",
              OUT / f"{case['name']}.gif")
    (OUT / 'cases.json').write_text(json.dumps(cases, indent=1) + '\n')
    for case in cases:
        print(case['name'], '| Henry:', case['henry_render'], '| Marcos:', case['marcos_render'], '| test said Marcos:', case['marcos'])


if __name__ == '__main__':
    main()
