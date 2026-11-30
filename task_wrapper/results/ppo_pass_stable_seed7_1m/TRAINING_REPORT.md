# Strict PASS LEFT / PASS RIGHT: training result

Completed 1,000,000 additional decisions in 26.5 minutes, seed 7.

Plan: BACK → LEFT/RIGHT → PASS LEFT/RIGHT → FRONT of car #1. PASS requires at least a 15 m lead while remaining in the chosen adjacent lane. Exiting that lane before PASS completes ends the episode with a -50 route-violation penalty. Actions are never masked. PASS does not require matching the target's speed; one 0.1 s decision beyond the clearance completes it. Other stages retain the 0.5 s hold and speed checks.

The policy has 76 inputs: the original 69, five stage-progress entries and two persistent passing-side entries. Warm start: the previous best 750k sequence checkpoint. Actor and critic inputs are remapped by semantics; the old FRONT stage weights initialize PASS and FRONT, and the new side-input weights start at zero. Initial action/value equivalence was checked; the optimizer is reset.

## Hyperparameters

| Setting | Previous | Conservative run |
| --- | ---: | ---: |
| Learning rate | constant 1e-4 | linear 3e-5 → 1e-5 |
| Rollout transitions | 1,000 | 4,000 |
| Minibatch | 250 | 500 |
| Epochs | 5 | 3 |
| Clip range | 0.2 | 0.1 |
| Target KL | none | 0.01 |
| Actor/critic dropout | 0.05 | 0 |

The previous learning rate was constant: its fluctuations were in performance/loss curves. The changes target smaller, less variable updates; raw training and deterministic evaluation are shown separately. [SB3 PPO parameter definitions](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).

## Paired monitoring evaluation

100 scenarios, seeds 10000–10099, 50 LEFT and 50 RIGHT. All policies below are evaluated on the NEW strict task. The older 78% three-stage result measured a different success condition and is not a direct comparison.

| Policy | Success | LEFT | RIGHT | Collision | Route violation | Timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before training | 0% | 0% | 0% | 0% | 0% | 100% |
| Best (1,000,000) | 100% | 100% | 100% | 0% | 0% | 0% |
| Final 1M | 100% | 100% | 100% | 0% | 0% | 0% |

The best checkpoint is selected using monitoring cases; it is retained separately from the final model.

## Independent evaluation

100 further paired scenarios, seeds 20000–20099, unused in checkpoint selection.

| Policy | Success | LEFT | RIGHT | Collision | Route violation | Timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0% | 0% | 0% | 0% | 0% | 100% |
| Final 1M | 100% | 100% | 100% | 0% | 0% | 0% |

## Controlled 20k pilots on the same strict task

Same source weights, seed and tasks. Each setting bundle has one pilot; this is a short check, not a multi-seed hyperparameter study. The number of PPO updates differs because rollout sizes differ.

| Settings | Mean approximate KL | Max KL | Mean clip fraction | Final success (20 cases) |
| --- | ---: | ---: | ---: | ---: |
| original | 0.01700 | 0.03278 | 0.183 | 0% |
| conservative | 0.00102 | 0.00128 | 0.027 | 0% |

## Artifacts

- [Live TensorBoard](http://127.0.0.1:6022/live)
- [Plots](training_summary.png), [PDF](training_summary.pdf), [configuration](run.json)
- [Final LEFT example](videos/left/sequence.mp4), [final RIGHT example](videos/right/sequence.mp4)
- [Best-checkpoint LEFT example](videos/best_left/sequence.mp4)

Replays use the fixed seed-7, center-lane, 15 m/s target scenario; they are examples, not success-rate estimates.
