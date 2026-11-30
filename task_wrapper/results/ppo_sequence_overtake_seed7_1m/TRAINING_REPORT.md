# Sequential overtaking: 1M-step result

Completed 1,000,000 additional PPO decisions in 29.3 minutes, training seed 7.

Initialized from the final 2M full-guidance model. Actor and critic weights were retained; four stage-progress inputs were added with zero weights (69 → 73 inputs). Initial action probabilities and value estimates were verified unchanged. The optimizer was reset for the expanded input layers.

Each episode samples BACK → LEFT or RIGHT → FRONT of car #1. The side is uniform, the target lane is sampled from legal lanes for that side, ego's lane and traffic speed are randomized, and the shared deadline is 60 seconds. The saved reward, position/speed tolerances, 0.5-second holds and 0.3-second hold grace are retained.

Passing-side limitation: LEFT/RIGHT labels identify the required side-slot visit. The subsequent FRONT task allows either passing route. In the fixed 750k LEFT example, the policy visits LEFT, returns behind the target, and passes on RIGHT. Sequence success therefore does not establish a left-side overtake.

## Paired deterministic monitoring evaluation

100 scenarios, seeds 10000–10099, 50 explicit LEFT plans and 50 RIGHT plans; the same scenarios before and after training. Percentages below refer to whole sequences.

| Policy | Overall success | LEFT | RIGHT | Collision | Timeout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before training | 24% | 8% | 40% | 36% | 40% |
| Best monitored (750,000) | 78% | 56% | 100% | 0% | 22% |
| Final at 1M | 55% | 10% | 100% | 1% | 44% |

Best monitored checkpoint: 750,000 additional steps, 78% success and 0% collisions. Selection used these same monitoring cases and is not an independent test. The final result above always uses the 1M checkpoint.

The final policy regressed from the best monitored checkpoint. The earlier checkpoint is retained separately; it has not been substituted for the requested final 1M-step model.

| Stage reached | Before | Final at 1M |
| --- | ---: | ---: |
| BACK | 100% | 100% |
| SIDE | 61% | 64% |
| FRONT | 24% | 55% |

## Independent paired scenarios

100 additional scenarios starting at seed 20000, unused in checkpoint selection. Same scenario seeds, alternating explicit passing sides.

| Policy | Success | Collision | Timeout |
| --- | ---: | ---: | ---: |
| Before training | 17% | 27% | 56% |
| Best monitored (750,000) | 78% | 0% | 22% |
| Final at 1M | 61% | 0% | 39% |

## Artifacts

- [Live TensorBoard](http://127.0.0.1:6021/live)
- [Training and evaluation plots](training_summary.png), [PDF](training_summary.pdf)
- [Run configuration](run.json), [training episode CSV](training_episodes.csv)
- [Before evaluation](evaluation_before.json), [final evaluation](evaluation.json)
- [LEFT example](videos/left/sequence.mp4), [RIGHT example](videos/right/sequence.mp4)

Training curves use sampled actions and changing policies. Evaluation uses deterministic actions. The videos use fixed demonstration scenarios, not a success-rate estimate. All stage events and per-episode evaluation outcomes are saved.

[Separate LEFT replay of the best 750,000-step checkpoint](videos/best_left/sequence.mp4).
