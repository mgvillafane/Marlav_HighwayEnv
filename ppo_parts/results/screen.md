| Arm | Set back to conservative | Tasks per episode (of 10) | Per seed | Minus mdppo (seed range) | Crash per attempted task | Timeout |
|---|---|---|---|---|---|---|
| `no_minibatch` | minibatch size: 256 -> {'batch_size': 500} | 6.31 | [6.09, 6.43, 6.41] | +0.58 [-0.33, +1.25] | 5.9% | 13.3% |
| `no_clip` | policy clip range: 0.3 -> {'clip_range': 0.1} | 5.89 | [6.16, 5.86, 5.65] | +0.16 [-0.26, +0.67] | 6.1% | 23.2% |
| `no_grad_clip` | gradient-norm clip: none -> {'max_grad_norm': 0.5} | 5.85 | [4.96, 6.0, 6.59] | +0.12 [-1.46, +1.01] | 6.0% | 21.0% |
| `mdppo` | nothing | 5.73 | [6.42, 5.18, 5.58] | +0.00 [+0.00, +0.00] | 5.9% | 24.5% |
| `no_value_clip` | value loss per sample: clipped at 10 -> {'vf_loss_clip': None} | 5.72 | [6.1, 5.66, 5.4] | -0.01 [-0.32, +0.48] | 6.5% | 22.8% |
| `no_entropy` | entropy bonus: 0 -> {'ent_coef': 0.01} | 5.69 | [5.74, 5.12, 6.21] | -0.04 [-0.68, +0.62] | 5.5% | 28.7% |
| `no_value_weight` | value-loss weight: 1.0 -> {'vf_coef': 0.5} | 5.49 | [5.03, 5.36, 6.08] | -0.24 [-1.39, +0.50] | 6.2% | 29.5% |
| `no_dropout` | network dropout: 0.05 -> {'dropout_rate': 0.0} | 5.18 | [4.74, 5.45, 5.37] | -0.54 [-1.68, +0.27] | 7.5% | 26.0% |
| `no_gamma` | discount per decision: 0.99 -> {'gamma': 0.995} | 4.69 | [4.93, 5.9, 3.25] | -1.03 [-2.33, +0.72] | 5.9% | 43.0% |
| `no_rollout` | decisions per update: 4,000 x 5 = 20,000 -> {'n_steps': 800} | 4.45 | [3.98, 4.11, 5.25] | -1.28 [-2.44, -0.33] | 7.7% | 39.7% |
| `no_epochs` | passes over each update: 10 -> {'n_epochs': 3} | 3.71 | [2.19, 5.33, 3.6] | -2.02 [-4.23, +0.15] | 7.8% | 49.7% |
| `no_learning_rate` | learning rate: 3e-4, constant -> {'learning_rate': 3e-05, 'learning_rate_final': 1e-05} | 1.93 | [1.77, 1.87, 2.13] | -3.80 [-4.64, -3.31] | 11.9% | 62.2% |
| `conservative` | all twelve | 1.23 | [0.2, 1.51, 1.97] | -4.50 [-6.21, -3.61] | 14.6% | 63.7% |
| `no_kl_control` | how KL is kept small: adaptive penalty 0.2, target 0.01 -> {'kl_coeff': 0.0, 'target_kl': 0.01} | 0.19 | [0.17, 0.2, 0.19] | -5.54 [-6.25, -4.98] | 8.8% | 89.7% |
