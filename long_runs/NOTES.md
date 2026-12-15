# Round 3: longer training, curriculum, hints (pre-registered 2026-12-15, before any training)

Same as the earlier rounds: MDPPO (crosscheck `mdppo`, no changes), multi-car `traffic_tasks` (3-8 cars), seeds
1007-1407 paired across arms, deterministic test on 300 episodes (seeds 151000-151299, stopped at 10 tasks) and the
8-car test (152000-152299). Every comparison changes one thing.

| Comparison | Arm | Control | The one change |
|---|---|---|---|
| reward_at_10m | `pl_henry_seed<s>` | `pl_marcos_seed<s>` | Henry's reward instead of Marcos's, both trained to 10M |
| curriculum | `pl_henry_cur_seed<s>` | `pl_henry_seed<s>` | success-only reward (+1 per task, nothing else) for the first 5M decisions, then Henry's reward with a fresh optimizer state (Track B's success-first stage, `crosscheck/train.py`, at the same half-way point) |
| hints | `ph_no_hints_seed<s>` (4M) | `pc_mdppo_seed<s>` (4M, tested in reward_multicar/) | the 5 hand-made hint inputs set to zero, in training and in every test (`{"hide_guidance": true}`, ported unchanged from main) |

How the 10M runs are made:
- `pl_marcos` and `pl_henry` continue the reward test's 4M runs (`pc_mdppo`, `pr_henry`) from their 4M checkpoint,
  copied so the originals stay. Resuming restores the networks, the optimizer state and the adaptive KL coefficient
  (checked: 0.3 at 4M in `pc_mdppo_seed1007`); new episodes are seeded `seed + 1000`.
- The curriculum runs train 0-4M, stop, and resume to 10M the same way, so all three 10M arms share the same break.
- `traffic_tasks/train.py` refuses a resume whose settings differ from run.json.

The 5 hints (navigation inputs 7-11): `navigation_lateral_error` (staged route's lateral target),
`preferred_minus_ego_speed`, `preferred_speed`, `front_merge_fraction`, `front_pass_fraction`. Checked: hiding them
changes only those five inputs, which become 0. Other navigation inputs (lanes, gaps, crash risk, FRONT merge
clearance) stay.

Code checked before launch: the simulator speed-up (skipping observations in the feasibility-check copies, caching the
observation space) gives byte-identical observations, rewards and task draws on 40 episodes; a 60k smoke run of the
reward switch switched at the right step and resumed past it correctly.

**Decision rules** (as in the confirmation round), on tasks per episode, main test, paired by seed:
- reward_at_10m: a tie if the mean difference is under 0.5 tasks; otherwise the better reward is better at 10M.
- curriculum: helps if the mean gain is at least 0.5 and positive on at least 4 of 5 seeds; hurts the same way
  reversed; otherwise no clear effect.
- hints: needed if removing them drops at least 1.0 on all 5 seeds; not needed if the mean drop is under 0.5;
  otherwise small.

**Predictions:**
1. reward_at_10m: the gap shrinks from -0.33 at 4M (Henry's curve was still rising faster) and is a tie.
2. curriculum: no clear effect at 10M. Without it no seed failed to explore on the multi-car task, which is what the
   curriculum was for; the 5M without crash or time costs may even cost some safety.
3. hints: small (mean drop between 0.5 and 1.0). Marcos's single 1M run lost 1.4 tasks without them but "learns more
   slowly", so the gap should narrow by 4M.
