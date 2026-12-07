"""Stable-Baselines3 PPO with the two parts of RLlib 2.2's PPO loss that it lacks.

  * a penalty on KL(old policy || new policy) whose coefficient adapts after every update;
  * a value loss clipped at `vf_loss_clip` per sample (RLlib's vf_clip_param), which is not the same
    as Stable-Baselines3's clip_range_vf.
Gradients are not clipped when max_grad_norm is None, and incomplete minibatches are dropped, as in RLlib.
Everything that did not differ between MetaDrive's `base` and `mdppo` stays Stable-Baselines3's
(initialisation, Adam epsilon, advantage normalisation, handling of the time limit).
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
import torch
from torch.distributions import kl_divergence


def next_kl_coeff(coefficient, kl, target):
    if kl > 2.0 * target:
        return coefficient * 1.5
    if kl < 0.5 * target:
        return coefficient * 0.5
    return coefficient


class RLlibStylePPO(PPO):
    def __init__(self, *args, kl_coeff=0.2, kl_target=0.01, vf_loss_clip=10.0, **kwargs):
        self.kl_coeff, self.kl_target, self.vf_loss_clip = kl_coeff, kl_target, vf_loss_clip
        super().__init__(*args, **kwargs)

    def minibatch_loss(self, batch, old_logits):
        distribution = self.policy.get_distribution(batch.observations).distribution
        values = self.policy.predict_values(batch.observations).flatten()
        log_prob = distribution.log_prob(batch.actions.long().flatten())
        advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
        ratio = torch.exp(log_prob - batch.old_log_prob)
        clip = self.clip_range(self._current_progress_remaining)
        policy_loss = -torch.min(advantages * ratio, advantages * ratio.clamp(1 - clip, 1 + clip)).mean()
        value_loss = (values - batch.returns).pow(2).clamp(0, self.vf_loss_clip).mean()
        kl = kl_divergence(torch.distributions.Categorical(logits=old_logits), distribution).mean()
        entropy = distribution.entropy().mean()
        loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy + self.kl_coeff * kl
        return loss, {"policy_gradient_loss": policy_loss.item(), "value_loss": value_loss.item(),
                      "kl": kl.item(), "entropy_loss": -entropy.item(),
                      "clip_fraction": (torch.abs(ratio - 1) > clip).float().mean().item()}

    def train(self):
        self._update_learning_rate(self.policy.optimizer)
        buffer = self.rollout_buffer
        next(buffer.get(self.batch_size))  # The first call flattens the buffer across environments.
        size = buffer.buffer_size * buffer.n_envs
        self.policy.set_training_mode(False)  # Actions were collected without dropout.
        with torch.no_grad():
            everything = buffer._get_samples(np.arange(size))
            old_logits = self.policy.get_distribution(everything.observations).distribution.logits
        self.policy.set_training_mode(True)
        records = []
        for _ in range(self.n_epochs):
            order = np.random.permutation(size)
            for start in range(0, size - self.batch_size + 1, self.batch_size):
                indices = order[start:start + self.batch_size]
                loss, record = self.minibatch_loss(buffer._get_samples(indices), old_logits[indices])
                self.policy.optimizer.zero_grad()
                loss.backward()
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                records.append(record)
            self._n_updates += 1
        for name in records[0]:
            self.logger.record(f"train/{name}", np.mean([record[name] for record in records]))
        self.logger.record("train/kl_coeff", self.kl_coeff)
        self.logger.record("train/explained_variance",
                           explained_variance(buffer.values.flatten(), buffer.returns.flatten()))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.kl_coeff = next_kl_coeff(self.kl_coeff, np.mean([record["kl"] for record in records]), self.kl_target)
