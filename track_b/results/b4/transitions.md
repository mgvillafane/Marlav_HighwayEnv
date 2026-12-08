# Transitions on 43,000–43,299

Written by `track_b/checks/transitions.py`. Success (attempts) of a task by the task finished just before it; "start" is the first task, from 35 m behind the car.

## Mechanism measures, per training seed

| Policy | Seed | Crossing LEFT↔RIGHT | BACK after LEFT | BACK after RIGHT |
|---|---:|---|---|---|
| task-end starts (B4) | 7 | 0% (45) | 100% (15) | 0% (23) |
| task-end starts (B4) | 107 | 0% (51) | 0% (19) | 100% (21) |
| task-end starts (B4) | 207 | 0% (51) | 100% (18) | 0% (24) |
| task-end starts (B4) | 307 | 0% (52) | 100% (19) | 0% (24) |
| task-end starts (B4) | 407 | 0% (50) | 100% (16) | 0% (23) |
| uniform starts (B3) | 7 | 0% (53) | 0% (17) | 100% (21) |
| uniform starts (B3) | 107 | 0% (54) | 0% (21) | 100% (21) |
| uniform starts (B3) | 207 | 0% (54) | 100% (18) | 0% (24) |
| uniform starts (B3) | 307 | 0% (52) | 100% (19) | 0% (22) |
| uniform starts (B3) | 407 | 0% (48) | 100% (18) | 0% (24) |
| his (B1) | 7 | 0% (38) | 0% (18) | 0% (13) |
| his (B1) | 107 | 0% (43) | 0% (17) | 0% (21) |
| his (B1) | 207 | 0% (43) | 0% (13) | 0% (20) |
| his (B1) | 307 | 0% (26) | 0% (13) | 0% (6) |
| his (B1) | 407 | 0% (43) | 0% (19) | 0% (19) |

## Key transitions, seeds pooled: success, crash (attempts)

| Previous → next | task-end starts (B4) | uniform starts (B3) | his (B1) |
|---|---|---|---|
| start → FRONT | 89%, 11% (175) | 96%, 4% (175) | 92%, 4% (175) |
| start → BACK | 100%, 0% (220) | 100%, 0% (220) | 100%, 0% (220) |
| start → LEFT | 93%, 0% (180) | 96%, 0% (180) | 83%, 0% (180) |
| start → RIGHT | 100%, 0% (235) | 99%, 0% (235) | 71%, 0% (235) |
| start → PASS | 94%, 6% (425) | 95%, 5% (425) | 97%, 3% (425) |
| start → STATIC | 100%, 0% (265) | 100%, 0% (265) | 97%, 0% (265) |
| LEFT → RIGHT | 0%, 100% (91) | 0%, 100% (98) | 0%, 100% (82) |
| RIGHT → LEFT | 0%, 100% (158) | 0%, 100% (163) | 0%, 100% (111) |
| LEFT → BACK | 78%, 22% (87) | 59%, 41% (93) | 0%, 39% (80) |
| RIGHT → BACK | 18%, 82% (115) | 38%, 62% (112) | 0%, 76% (79) |
| LEFT → FRONT | 79%, 21% (87) | 100%, 0% (86) | 61%, 10% (83) |
| RIGHT → FRONT | 100%, 0% (107) | 100%, 0% (107) | 92%, 0% (72) |
| FRONT → BACK | 100%, 0% (114) | 100%, 0% (115) | 0%, 0% (82) |
| PASS → BACK | 100%, 0% (244) | 100%, 0% (253) | 0%, 2% (189) |
| STATIC → BACK | 90%, 10% (108) | 96%, 4% (115) | 8%, 8% (88) |
| BACK → FRONT | 89%, 11% (97) | 87%, 13% (101) | 86%, 9% (35) |
| FRONT → LEFT | 100%, 0% (97) | 100%, 0% (100) | 100%, 0% (75) |
| FRONT → RIGHT | 100%, 0% (99) | 99%, 0% (110) | 100%, 0% (64) |
