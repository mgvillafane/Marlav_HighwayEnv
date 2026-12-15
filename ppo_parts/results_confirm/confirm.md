| Arm | Set back to conservative | Tasks per episode (of 10) | Per seed | Minus mdppo (seed range) | Crash per attempted task | Timeout |
|---|---|---|---|---|---|---|
| `mdppo` | nothing | 6.27 | [5.96, 6.62, 5.39, 6.7, 6.66] | +0.00 [+0.00, +0.00] | 6.1% | 14.6% |
| `no_rollout` | decisions per update: 4,000 x 5 = 20,000 -> {'n_steps': 800} | 5.88 | [6.11, 6.32, 4.76, 6.08, 6.11] | -0.39 [-0.63, +0.15] | 6.2% | 20.3% |
| `no_kl_penalty` | KL penalty 0.2 -> 0 (no early stop) | 5.71 | [6.24, 4.47, 6.89, 4.87, 6.09] | -0.55 [-2.15, +1.50] | 5.6% | 27.5% |
| `no_gamma` | discount per decision: 0.99 -> {'gamma': 0.995} | 5.63 | [5.32, 6.25, 5.43, 6.12, 5.01] | -0.64 [-1.65, +0.05] | 5.2% | 30.3% |
| `no_epochs` | passes over each update: 10 -> {'n_epochs': 3} | 5.05 | [5.31, 5.6, 4.65, 4.3, 5.39] | -1.22 [-2.41, -0.66] | 6.1% | 36.1% |
| `no_dropout` | network dropout: 0.05 -> {'dropout_rate': 0.0} | 4.78 | [4.79, 5.38, 4.89, 4.03, 4.81] | -1.49 [-2.67, -0.50] | 7.6% | 32.5% |
| `no_learning_rate` | learning rate: 3e-4, constant -> {'learning_rate': 3e-05, 'learning_rate_final': 1e-05} | 3.76 | [3.88, 4.1, 3.14, 3.55, 4.14] | -2.50 [-3.15, -2.08] | 8.0% | 47.1% |
