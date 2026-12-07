# Transitions on 42,000–42,299

Written by `track_b/checks/transitions.py`. Success (attempts) of a task by the task finished just before it; "start" is the first task, from 35 m behind the car.

## Mechanism measures, per training seed

| Policy | Seed | Crossing LEFT↔RIGHT | BACK after LEFT | BACK after RIGHT |
|---|---:|---|---|---|
| practice starts (B3) | 7 | 0% (33) | 0% (20) | 100% (19) |
| practice starts (B3) | 107 | 0% (37) | 0% (20) | 100% (19) |
| practice starts (B3) | 207 | 0% (34) | 100% (17) | 0% (20) |
| practice starts (B3) | 307 | 0% (34) | 100% (16) | 0% (20) |
| practice starts (B3) | 407 | 0% (30) | 100% (15) | 0% (19) |
| natural starts (B2) | 7 | 0% (30) | 0% (16) | 0% (16) |
| natural starts (B2) | 107 | 0% (29) | 0% (17) | 0% (17) |
| natural starts (B2) | 207 | 0% (31) | 100% (17) | 0% (21) |
| natural starts (B2) | 307 | 0% (26) | 100% (14) | 0% (20) |
| natural starts (B2) | 407 | 0% (28) | 0% (15) | 0% (16) |
| his (B1) | 7 | 0% (27) | 0% (15) | 0% (7) |
| his (B1) | 107 | 0% (29) | 0% (13) | 0% (16) |
| his (B1) | 207 | 0% (23) | 0% (13) | 0% (15) |
| his (B1) | 307 | 0% (18) | 0% (11) | 0% (5) |
| his (B1) | 407 | 0% (24) | 0% (15) | 0% (14) |

## Key transitions, seeds pooled: success, crash (attempts)

| Previous → next | practice starts (B3) | natural starts (B2) | his (B1) |
|---|---|---|---|
| start → FRONT | 97%, 3% (185) | 97%, 3% (185) | 91%, 2% (185) |
| start → BACK | 100%, 0% (215) | 100%, 0% (215) | 100%, 0% (215) |
| start → LEFT | 98%, 0% (205) | 90%, 0% (205) | 89%, 0% (205) |
| start → RIGHT | 98%, 1% (165) | 99%, 1% (165) | 72%, 0% (165) |
| start → PASS | 95%, 5% (435) | 97%, 3% (435) | 97%, 3% (435) |
| start → STATIC | 99%, 1% (295) | 100%, 0% (295) | 97%, 0% (295) |
| LEFT → RIGHT | 0%, 100% (97) | 0%, 100% (84) | 0%, 100% (80) |
| RIGHT → LEFT | 0%, 100% (71) | 0%, 100% (60) | 0%, 100% (41) |
| LEFT → BACK | 55%, 45% (88) | 39%, 42% (79) | 0%, 39% (67) |
| RIGHT → BACK | 39%, 61% (97) | 0%, 100% (90) | 0%, 77% (57) |
| LEFT → FRONT | 100%, 0% (113) | 78%, 22% (99) | 59%, 14% (88) |
| RIGHT → FRONT | 100%, 0% (92) | 100%, 0% (93) | 89%, 0% (66) |
| FRONT → BACK | 100%, 0% (116) | 42%, 58% (114) | 0%, 0% (87) |
| PASS → BACK | 100%, 0% (175) | 41%, 51% (167) | 0%, 1% (140) |
| STATIC → BACK | 97%, 3% (209) | 50%, 44% (200) | 18%, 3% (172) |
| BACK → FRONT | 73%, 27% (111) | 93%, 7% (61) | 72%, 17% (29) |
| FRONT → LEFT | 100%, 0% (128) | 100%, 0% (105) | 100%, 0% (77) |
| FRONT → RIGHT | 100%, 0% (114) | 100%, 0% (109) | 100%, 0% (74) |
