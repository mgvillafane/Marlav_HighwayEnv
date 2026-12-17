# Timeout anatomy (10M models, main test)

## Henry's reward: 360 timeouts (360 reproduced exactly)

- time spent in the wrong lane: 62% of timed-out task time; of that, level with the goal along the road: 29%; of that, next lane visibly open (>= 10 m both ways): 23%
- while level and the next lane is open: P(change toward goal) 0.23, P(IDLE) 0.52, P(faster/slower) 0.24; the lane change is the top action on 0% of decisions
- forced lane change toward the goal, then the policy drives on (1585 probes): done 53%, crash 25%, timeout 22%
  - when level and next lane open: done 85%, crash 0%, timeout 15%
- value estimate in the last 2 s before the timeout: +0.64 (first 2 s of the task: +0.52)

| Kind of timeout | Count | Share | Task types |
|---|---|---|---|
| wrong lane and not level (both directions off) | 172 | 48% | left 74, right 59, pass_right 14, back 10, pass_left 9, static 6 |
| in goal lane, not in box (along-road problem) | 118 | 33% | back 87, front 29, left 2 |
| level with goal, lane change would have worked | 60 | 17% | back 23, left 22, right 15 |
| level with goal, forced lane change fails | 10 | 3% | right 8, left 2 |

## Marcos's reward: 172 timeouts (172 reproduced exactly)

- time spent in the wrong lane: 40% of timed-out task time; of that, level with the goal along the road: 25%; of that, next lane visibly open (>= 10 m both ways): 15%
- while level and the next lane is open: P(change toward goal) 0.19, P(IDLE) 0.19, P(faster/slower) 0.47; the lane change is the top action on 31% of decisions
- forced lane change toward the goal, then the policy drives on (494 probes): done 51%, crash 27%, timeout 23%
  - when level and next lane open: done 86%, crash 0%, timeout 14%
- value estimate in the last 2 s before the timeout: +1.25 (first 2 s of the task: +1.23)

| Kind of timeout | Count | Share | Task types |
|---|---|---|---|
| in goal lane, not in box (along-road problem) | 92 | 53% | back 68, front 22, left 1, right 1 |
| wrong lane and not level (both directions off) | 56 | 33% | left 17, pass_right 13, pass_left 11, back 11, static 2, right 2 |
| level with goal, lane change would have worked | 17 | 10% | right 11, back 3, front 2, left 1 |
| level with goal, forced lane change fails | 7 | 4% | right 7 |

