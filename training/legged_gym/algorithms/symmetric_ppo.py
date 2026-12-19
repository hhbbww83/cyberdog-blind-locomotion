"""PPO with left-right symmetry for the blind rough-terrain policy.

V7 evaluated in MuJoCo turned right by itself on stairs (-0.14 rad/s on
ascent) and walked off the staircase; running the same network through a
left-right mirror wrapper turned it left by the same amount (+0.16 rad/s), so
the bias lives in the policy, not in the simulator.  Nothing in plain PPO
prevents such a bias from emerging on terrain the robot cannot see.

Two standard remedies (Mittal et al., "Symmetry considerations for learning
task symmetric robot policies", ICRA 2024; the same scheme as rsl_rl >= 2.1):

* data augmentation: every minibatch is extended with its mirror image
  (mirrored observation, mirrored action, same advantage), so the surrogate
  sees both sides of every experience;
* mirror loss: || pi(M_o o) - M_a pi(o) ||^2 on the action mean, with the
  mirrored target detached.

The critic keeps its privileged, un-mirrored input; the value loss uses the
original samples only.  The per-joint action noise is projected onto its
mirror-symmetric part after every step so that left and right joints explore
alike.
"""

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO


class SymmetricPPO(PPO):

    def __init__(self, actor_critic, symmetry_data_augmentation=True,
                 symmetry_mirror_loss_coef=1.0, symmetric_action_std=True,
                 **kwargs):
        super().__init__(actor_critic, **kwargs)
        if actor_critic.is_recurrent:
            raise ValueError("SymmetricPPO supports feed-forward policies only")
        self.symmetry_data_augmentation = bool(symmetry_data_augmentation)
        self.symmetry_mirror_loss_coef = float(symmetry_mirror_loss_coef)
        self.symmetric_action_std = bool(symmetric_action_std)
        self.mirror = None
        self.mean_mirror_loss = 0.0

    def set_mirror(self, mirror):
        self.mirror = mirror

    def _symmetrize_action_std(self):
        std = self.actor_critic.std
        with torch.no_grad():
            std.copy_(0.5 * (std + std[self.mirror.action_index]))

    def update(self):
        if self.mirror is None:
            raise RuntimeError("SymmetricPPO.update() called before set_mirror()")
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_mirror_loss = 0.0
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )
        for (obs_batch, critic_obs_batch, actions_batch, target_values_batch,
             advantages_batch, returns_batch, old_actions_log_prob_batch,
             old_mu_batch, old_sigma_batch) in generator:

            batch = obs_batch.shape[0]
            if self.symmetry_data_augmentation:
                obs_all = torch.cat((obs_batch, self.mirror.obs(obs_batch)), dim=0)
                actions_all = torch.cat(
                    (actions_batch, self.mirror.actions(actions_batch)), dim=0
                )
            else:
                obs_all, actions_all = obs_batch, actions_batch
            copies = obs_all.shape[0] // batch

            self.actor_critic.act(obs_all)
            actions_log_prob = self.actor_critic.get_actions_log_prob(actions_all)
            mu_all = self.actor_critic.action_mean
            sigma_all = self.actor_critic.action_std
            entropy = self.actor_critic.entropy[:batch]
            value_batch = self.actor_critic.evaluate(critic_obs_batch)
            mu_batch = mu_all[:batch]
            sigma_batch = sigma_all[:batch]

            # KL on the original samples, as in PPO
            if self.desired_kl is not None and self.schedule == 'adaptive':
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate

            # Surrogate loss over original + mirrored samples; a mirrored
            # sample reuses the advantage and behaviour log-probability of
            # its original (equal under a symmetric behaviour policy).
            old_log_prob = torch.squeeze(old_actions_log_prob_batch).repeat(copies)
            advantages = torch.squeeze(advantages_batch).repeat(copies)
            ratio = torch.exp(actions_log_prob - old_log_prob)
            surrogate = -advantages * ratio
            surrogate_clipped = -advantages * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss (original samples)
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (
                    value_batch - target_values_batch
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # Mirror loss on the action mean
            if copies > 1:
                mirrored_mean = mu_all[batch:]
            else:
                mirrored_mean = self.actor_critic.act_inference(self.mirror.obs(obs_batch))
            mirror_target = self.mirror.actions(mu_batch).detach()
            mirror_loss = (mirrored_mean - mirror_target).pow(2).mean()

            loss = (surrogate_loss + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy.mean())
            if self.symmetry_mirror_loss_coef > 0.0:
                loss = loss + self.symmetry_mirror_loss_coef * mirror_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if hasattr(self.actor_critic, "project_action_std"):
                self.actor_critic.project_action_std()
            if self.symmetric_action_std:
                self._symmetrize_action_std()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_mirror_loss += mirror_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.mean_mirror_loss = mean_mirror_loss / num_updates
        self.storage.clear()
        return mean_value_loss, mean_surrogate_loss
