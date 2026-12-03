# Steps 10a/10b: the adopted recipe re-scored, no training

O3_c1w0t4_n256, 8 seeds x 500 episodes (seeds 60,000-60,499, the 8f test set). The control reproduces 8f's saved evaluation episode by episode (outcome, length and return).

| Condition | PPO success (8 x 500) | vs control (paired by seed) | crash | timeout | scripted success | FRONT | BACK | LEFT | RIGHT |
|---|---|---|---|---|---|---|---|---|---|
| control | 3580 (89.5%, 88.5%-90.4%) |  | 10.3% | 0.1% | 78.2% | 76.1% (1224) | 97.2% (1200) | 93.1% (696) | 94.8% (880) |
| slot_first | 3588 (89.7%, 88.7%-90.6%) | +0.2 pts, p 0.39, ahead 5/8 | 10.2% | 0.1% | 73.8% | 77.2% (1000) | 95.6% (992) | 93.8% (912) | 92.4% (1096) |
| hold05 | 2872 (71.8%, 70.4%-73.2%) | -17.7 pts, p 1.2e-05, ahead 0/8 | 20.2% | 8.1% | 77.8% | 55.8% (1224) | 84.1% (1200) | 74.0% (696) | 75.6% (880) |
| hold10 | 733 (18.3%, 17.2%-19.6%) | -71.2 pts, p 6.7e-06, ahead 0/8 | 54.3% | 27.4% | 77.2% | 9.9% (1224) | 16.6% (1200) | 27.2% (696) | 25.5% (880) |
| hold20 | 468 (11.7%, 10.7%-12.7%) | -77.8 pts, p 2.6e-07, ahead 0/8 | 54.8% | 33.5% | 77.0% | 6.5% (1224) | 12.2% (1200) | 17.5% (696) | 13.6% (880) |
| hold10_g03 | 750 (18.8%, 17.6%-20.0%) | -70.8 pts, p 8.3e-06, ahead 0/8 | 54.4% | 26.9% | 77.2% | 10.5% (1224) | 16.9% (1200) | 27.3% (696) | 25.9% (880) |
| hold10_mask | 743 (18.6%, 17.4%-19.8%) | -70.9 pts, p 7.5e-06, ahead 0/8 | 54.1% | 27.3% | - | 10.0% (1224) | 16.6% (1200) | 27.9% (696) | 25.9% (880) |

10a: the control's per-slot rates, weighted by slot_first's slot mix, predict 90.3%; slot_first measures 89.7%.

## How episodes end (PPO, all 8 seeds)

| Condition | entered the box | median speed over the anchor at first entry (m/s) | entries > 5 m/s faster | median longest stay (decisions) | first exit: overshoot / fell back / sideways |
|---|---|---|---|---|---|
| control | 89.5% | +12.2 | 99.9% | 1.0 | 0 / 0 / 0 |
| slot_first | 89.7% | +12.2 | 99.9% | 1.0 | 0 / 0 / 0 |
| hold05 | 89.5% | +12.2 | 99.9% | 5.0 | 776 / 0 / 44 |
| hold10 | 89.5% | +12.2 | 99.9% | 5.0 | 3427 / 0 / 57 |
| hold20 | 89.5% | +12.2 | 99.9% | 5.0 | 3441 / 0 / 61 |
| hold10_g03 | 89.5% | +12.2 | 99.9% | 5.0 | 3427 / 0 / 57 |
| hold10_mask | 89.5% | +12.2 | 99.9% | 5.0 | 3421 / 0 / 62 |

## Failure modes (PPO, all 8 seeds; counts of 4,000)

- **control:** crash before reaching 414, never reached 6
- **slot_first:** crash before reaching 408, never reached 4
- **hold05:** crash before reaching 414, crash after leaving 335, left the box (overshoot) 300, crash in box 57, left the box (sideways) 16, never reached 6
- **hold10:** crash after leaving 1651, left the box (overshoot) 1071, crash before reaching 414, crash in box 107, left the box (sideways) 18, never reached 6
- **hold20:** crash after leaving 1657, left the box (overshoot) 1308, crash before reaching 414, crash in box 121, left the box (sideways) 26, never reached 6
- **hold10_g03:** crash after leaving 1655, left the box (overshoot) 1052, crash before reaching 414, crash in box 106, left the box (sideways) 17, never reached 6
- **hold10_mask:** crash after leaving 1648, left the box (overshoot) 1068, crash before reaching 414, crash in box 102, left the box (sideways) 19, never reached 6
