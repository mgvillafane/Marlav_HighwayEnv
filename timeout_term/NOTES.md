# Timeout term (pre-registered 2026-12-16, before any training)

**Question.** In round 3, Henry's reward lost to Marcos's by about 0.3 tasks per episode, with twice the timeouts and
fewer crashes. Henry's reward already has a larger time cost (0.004 vs 0.001 per decision), so the missing piece is
probably the explicit timeout penalty: with gamma 0.99 the agent looks about 100 decisions ahead, so the only cost of a
timeout in Henry's reward (losing the next tasks' +1) is mostly discounted away.

**One change:** Henry's reward with `timeout` 0 -> 0.5 (Marcos's value). Everything else as `pr_henry_seed<s>` in
reward_multicar: MDPPO, 4M decisions, seeds 1007-1407, same code (the simulator speed-up is byte-identical), same test
episodes (main 3-8 cars, dense 8 cars). Marcos's reward (`pc_mdppo_seed<s>`) is shown as a reference only.

**Known risk, stated before the run.** A task's time limit is 22.6 s at the median (226 decisions). With 0.004 per
decision, a timeout now costs 0.5 + time spent, so crashing becomes cheaper than timing out whenever failure is certain
more than 12.5 s before the deadline (before: 25 s; Marcos's reward: never). If the agent learns this, crashes rise.

**Decision rules** (main test, tasks per episode, paired by seed, against `pr_henry`):
- helps if the mean gain is at least 0.3 (the round-3 gap at 4M was 0.33) and positive on at least 4 of 5 seeds;
- hurts the same way reversed; otherwise no clear effect.
- Also report: timeouts, crash per attempted task, and the gap left to Marcos's reward.

**Predictions:**
1. Timeouts drop clearly, toward Marcos's 14.6% (from 25.6%).
2. Tasks per episode rise and most of the gap to Marcos's reward closes, but the gain is near the 0.3 bar.
3. Crash per attempted task rises a little (the risk above), from 5.4%.
