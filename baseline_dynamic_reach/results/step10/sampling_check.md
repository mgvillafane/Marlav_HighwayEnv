# Step 10a: the goal samplers on 2,000 traffic seeds (10,000-11,999)

Resets only, no policy. Task: the adopted recipe's (full task). Both samplers see the same traffic seed, so differences are the sampler's.

## Slot marginal

| Slot | anchor_first | slot_first |
|---|---|---|
| FRONT | 626 (31.3%, 95% 29.3-33.4) | 503 (25.1%, 95% 23.3-27.1) |
| BACK | 607 (30.3%, 95% 28.4-32.4) | 513 (25.7%, 95% 23.8-27.6) |
| LEFT | 386 (19.3%, 95% 17.6-21.1) | 514 (25.7%, 95% 23.8-27.7) |
| RIGHT | 381 (19.1%, 95% 17.4-20.8) | 470 (23.5%, 95% 21.7-25.4) |
| chi-square vs 25% each (df 3) | 109.0, p 1.8e-23 | 2.55, p 0.47 |

## Slot x anchor lane

| Slot | anchor_first lane 0 | anchor_first lane 1 | anchor_first lane 2 | slot_first lane 0 | slot_first lane 1 | slot_first lane 2 |
|---|---:|---:|---:|---:|---:|---:|
| FRONT | 221 | 176 | 229 | 174 | 169 | 160 |
| BACK | 213 | 169 | 225 | 159 | 174 | 180 |
| LEFT | 0 | 167 | 219 | 0 | 242 | 272 |
| RIGHT | 218 | 163 | 0 | 240 | 230 | 0 |

Legal (slot, anchor lane) pairs occupied: anchor_first 10 of 10, slot_first 10 of 10.

## Traffic redraws (slot_first)

1.7% of episodes needed more than one traffic draw (most draws in one episode: 3). By slot: FRONT 0, BACK 0, LEFT 9, RIGHT 25. anchor_first never redraws.

## Distance and lane changes

| Slot | median distance, anchor_first (m) | slot_first (m) | lane changes 0/1/2, anchor_first | slot_first |
|---|---:|---:|---|---|
| FRONT | 103 | 104 | 368/161/97 | 278/149/76 |
| BACK | 54 | 54 | 341/157/109 | 292/142/79 |
| LEFT | 69 | 68 | 88/263/35 | 112/360/42 |
| RIGHT | 69 | 69 | 84/269/28 | 117/322/31 |

## Episode mix

- The inherited lead car is the anchor in 33.9% of anchor_first episodes and 35.0% of slot_first episodes (by slot, slot_first: FRONT 183, BACK 169, LEFT 191, RIGHT 157).
- BACK/LEFT/RIGHT goals blocked at reset: 29.5% (anchor_first), 30.9% (slot_first).
- The two samplers draw the same goal (slot and anchor) in 21.5% of seeds.
