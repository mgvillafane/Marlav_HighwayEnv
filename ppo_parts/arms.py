"""Which of MDPPO's settings make it learn? Twelve settings differ between MDPPO (crosscheck's `mdppo`, RLlib 2.2's
PPO) and the Stable-Baselines3 settings Track B and task_wrapper trained with (`--hyperparameters conservative`).

Each arm `no_<part>` is MDPPO with exactly one part set back to the conservative value (leave one out). `mdppo` and
`conservative` (all twelve set back) are the two ends. The environment, reward, network, 5 environments, budget and
seeds are the same in every arm.
"""

# part: (what it is, MDPPO's value, the conservative value as changes to MDPPO's settings)
PARTS = {
    'learning_rate': ('learning rate', '3e-4, constant',
                      {'learning_rate': 3e-5, 'learning_rate_final': 1e-5}),
    'rollout': ('decisions per update', '4,000 x 5 = 20,000', {'n_steps': 800}),  # 800 x 5 = 4,000
    'minibatch': ('minibatch size', '256', {'batch_size': 500}),
    'epochs': ('passes over each update', '10', {'n_epochs': 3}),
    'gamma': ('discount per decision', '0.99', {'gamma': 0.995}),
    'clip': ('policy clip range', '0.3', {'clip_range': 0.1}),
    'entropy': ('entropy bonus', '0', {'ent_coef': 0.01}),
    'value_weight': ('value-loss weight', '1.0', {'vf_coef': 0.5}),
    'grad_clip': ('gradient-norm clip', 'none', {'max_grad_norm': 0.5}),
    'kl_control': ('how KL is kept small', 'adaptive penalty 0.2, target 0.01',
                   {'kl_coeff': 0.0, 'target_kl': 0.01}),  # Early stop at 1.5 x 0.01, as Stable-Baselines3.
    'value_clip': ('value loss per sample', 'clipped at 10', {'vf_loss_clip': None}),
    'dropout': ('network dropout', '0.05', {'dropout_rate': 0.0}),
}

ARMS = {'mdppo': {}, **{f'no_{part}': changes for part, (_, _, changes) in PARTS.items()}}
ARMS['conservative'] = {key: value for _, _, changes in PARTS.values() for key, value in changes.items()}
# Confirmation only: removes the KL penalty and nothing else. The screen's `no_kl_control` also added Track B's early
# stop, which at MDPPO's learning rate ended every update after about one pass (see NOTES.md).
ARMS['no_kl_penalty'] = {'kl_coeff': 0.0}

SCREEN_SEEDS = (7, 107, 207)
SCREEN_DECISIONS = 2_000_000
TEST_SEEDS = (150_000, 150_200)  # 200 test episodes; unused anywhere else in the repository (checked 2026-12-11).
TEST_MAX_TASKS = 10

# Confirmation round (agreed 2026-12-13): the parts the screen left unclear or needed, more seeds, longer, new tests.
CONFIRM_ARMS = ('mdppo', 'no_learning_rate', 'no_epochs', 'no_rollout', 'no_gamma', 'no_dropout', 'no_kl_penalty')
CONFIRM_SEEDS = (1007, 1107, 1207, 1307, 1407)  # new training seeds
CONFIRM_DECISIONS = 4_000_000
CONFIRM_TEST_SEEDS = (151_000, 151_300)  # 300 test episodes; unused anywhere else in the repository (checked 2026-12-13).

ROUNDS = {
    'screen': {'prefix': 'pp', 'arms': tuple(a for a in ARMS if a != 'no_kl_penalty'), 'seeds': SCREEN_SEEDS,
               'decisions': SCREEN_DECISIONS, 'test_seeds': TEST_SEEDS, 'results': 'results', 'table': 'screen'},
    'confirm': {'prefix': 'pc', 'arms': CONFIRM_ARMS, 'seeds': CONFIRM_SEEDS, 'decisions': CONFIRM_DECISIONS,
                'test_seeds': CONFIRM_TEST_SEEDS, 'results': 'results_confirm', 'table': 'confirm'},
}


def run_name(arm, seed, prefix='pp'):
    return f'{prefix}_{arm}_seed{seed}'
