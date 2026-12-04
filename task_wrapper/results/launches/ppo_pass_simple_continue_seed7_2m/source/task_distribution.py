"""Seeded categorical plans and learned task embeddings for the single-car experiment."""
from copy import deepcopy
import numpy as np
from gymnasium import spaces
from torch import nn
from stable_baselines3.common.torch_layers import CombinedExtractor
from task_wrapper import RelativeTask
from task_wrapper.passing import PassingSequenceEnv

TOKENS = ('done', 'back', 'left', 'right', 'pass_left', 'pass_right', 'front')


class TokenEmbedding(nn.Module):
    def __init__(self, count, dimension=8):
        super().__init__()
        self.output_dim = count * dimension
        self.embedding = nn.Embedding(len(TOKENS), dimension)

    def forward(self, tokens):
        return self.embedding(tokens.long()).flatten(start_dim=1)


class TaskEmbeddingExtractor(CombinedExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space)
        for key in ('active_task_token', 'task_tokens'):
            count = observation_space[key].shape[0]
            self.extractors[key] = TokenEmbedding(count)
            self._features_dim += count * 7  # Replace count raw inputs with count * 8 learned features.


def validate_distribution(settings):
    plans = settings['plans']
    if not plans or len({p['name'] for p in plans}) != len(plans):
        raise ValueError('Plans must have unique names.')
    weights = np.array([p['probability'] for p in plans], dtype=float)
    if not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Plan probabilities must be positive and sum to one.')
    for plan in plans:
        slots = plan['tasks']
        if len(slots) != 4 or slots[0] != 'back':
            raise ValueError('This experiment uses four-stage plans starting at BACK.')
        for i, slot in enumerate(slots):
            if slot not in ('back', 'front', 'side', 'pass'):
                raise ValueError('Unknown task.')
            if slot == 'pass' and (i == 0 or slots[i-1] != 'side'):
                raise ValueError('PASS must immediately follow SIDE.')
    return weights


class SampledTaskEnv(PassingSequenceEnv):
    def __init__(self, configuration, **kwargs):
        self.distribution = deepcopy(configuration['goal_config']['task_distribution'])
        self.probabilities = validate_distribution(self.distribution)
        self.plan_index = 0
        super().__init__(configuration, **kwargs)
        self.observation_space = spaces.Dict({**self.observation_space.spaces,
            'task_tokens': spaces.Box(0, len(TOKENS)-1, (4,), np.int64),
            'active_task_token': spaces.Box(0, len(TOKENS)-1, (1,), np.int64)})

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        # A separate seeded stream leaves the original traffic distribution unchanged.
        if seed is not None or not hasattr(self, 'plan_rng'):
            self.plan_rng = np.random.default_rng(None if seed is None else np.random.SeedSequence([seed, 917]))
        forced = options.pop('plan_index', None)
        self.plan_index = int(self.plan_rng.choice(len(self.probabilities), p=self.probabilities) if forced is None else forced)
        if not 0 <= self.plan_index < len(self.probabilities):
            raise ValueError('Invalid plan_index.')
        _, initial_info = super().reset(seed=seed, options=options)
        side = self.base.passing_side
        slots = self.distribution['plans'][self.plan_index]['tasks']
        self.tasks = tuple(RelativeTask(1, side if slot == 'side' else 'pass_' + side if slot == 'pass' else slot)
                           for slot in slots)
        for task in self.tasks:
            self._slot_for(task, self._target(task))
        self._activate()
        info = self._info({**initial_info, **self.base._info(False, False, False)})
        return self._observation(), info

    def _observation(self, observation=None):
        obs = super()._observation(observation)
        obs['task_tokens'] = np.array([TOKENS.index(self.base.passing_side if task.slot == 'left_or_right' else task.slot)
                                      for task in self.tasks], dtype=np.int64)
        obs['active_task_token'] = np.array([TOKENS.index(self.current_task.slot) if self.current_task else 0], dtype=np.int64)
        return obs

    def _info(self, info, **kwargs):
        info = super()._info(info, **kwargs)
        info['sampled_plan'] = self.distribution['plans'][self.plan_index]['name']
        return info
