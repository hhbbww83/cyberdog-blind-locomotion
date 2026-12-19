"""On-policy runner for SymmetricPPO with resumable curricula.

Besides constructing SymmetricPPO and its mirror from the environment's joint
names, this runner fixes two rsl_rl 1.0.2 behaviours that made interrupting
and resuming a long blind-stair run unsafe:

* intermediate checkpoints were saved with ``iter = 0`` (only the final one
  carried the real iteration), so a resumed run restarted its numbering;
* ``env.common_step_counter`` -- which drives every step-based schedule
  (reward curriculum groups, stair speed unlocks, level replay, termination
  warm-ups, riser margin) -- was not saved, so every schedule restarted from
  zero on resume.

Checkpoints written here store the number of completed iterations, the step
counter, the terrain levels and the command ranges; ``load`` restores them.
With ``runner.max_iterations_is_total`` the ``max_iterations`` budget is the
total, so ``--resume`` continues to the same end point.
"""

import copy

import torch

from rsl_rl.modules import ActorCritic
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from legged_gym.algorithms import SymmetricPPO
from legged_gym.utils.symmetry import ProprioceptiveMirror

CURRICULUM_STATE_VERSION = 1


class SymmetricOnPolicyRunner(OnPolicyRunner):

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        if self.cfg.get("policy_class_name") != "ActorCritic":
            raise ValueError("SymmetricOnPolicyRunner requires policy_class_name='ActorCritic'")
        if self.cfg.get("algorithm_class_name") != "SymmetricPPO":
            raise ValueError("SymmetricOnPolicyRunner requires algorithm_class_name='SymmetricPPO'")

        num_critic_obs = (
            self.env.num_privileged_obs
            if self.env.num_privileged_obs is not None
            else self.env.num_obs
        )
        actor_critic = ActorCritic(
            self.env.num_obs, num_critic_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)
        self.alg = SymmetricPPO(actor_critic, device=self.device, **self.alg_cfg)
        self.mirror = ProprioceptiveMirror(
            self.env.dof_names, self.env.frame_stack, self.env.num_single_obs,
            device=self.device,
        )
        if self.mirror.num_obs != self.env.num_obs:
            raise ValueError(
                f"mirror covers {self.mirror.num_obs} actor inputs, env has {self.env.num_obs}"
            )
        self.alg.set_mirror(self.mirror)
        if self.alg.symmetric_action_std:
            self.alg._symmetrize_action_std()
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        self.alg.init_storage(
            self.env.num_envs, self.num_steps_per_env,
            [self.env.num_obs], [self.env.num_privileged_obs], [self.env.num_actions],
        )

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self._logged_iteration = None

        _, _ = self.env.reset()

    # ------------------------------------------------------------------
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.cfg.get("max_iterations_is_total", False):
            num_learning_iterations = max(
                int(num_learning_iterations) - int(self.current_learning_iteration), 0
            )
            print(f"[SymmetricOnPolicyRunner] iteration {self.current_learning_iteration}: "
                  f"{num_learning_iterations} iterations to go")
        return super().learn(num_learning_iterations, init_at_random_ep_len)

    def log(self, locs, width=80, pad=35):
        self._logged_iteration = int(locs["it"])
        super().log(locs, width=width, pad=pad)
        if self.writer is not None:
            self.writer.add_scalar("Loss/mirror", self.alg.mean_mirror_loss, locs["it"])
            self.writer.add_scalar(
                "Policy/common_step_counter", float(self.env.common_step_counter), locs["it"]
            )

    # ------------------------------------------------------------------
    def _completed_iterations(self):
        """rsl_rl saves model_{it}.pt after the update of iteration ``it``
        (it + 1 updates done); the final save follows the loop."""
        done = int(self.current_learning_iteration)
        if self._logged_iteration is not None:
            done = max(done, self._logged_iteration + 1)
        return done

    def _curriculum_state(self):
        env = self.env
        state = dict(version=CURRICULUM_STATE_VERSION,
                     common_step_counter=int(env.common_step_counter))
        if hasattr(env, "terrain_levels"):
            state["terrain_levels"] = env.terrain_levels.detach().cpu().clone()
        if hasattr(env, "command_ranges"):
            state["command_ranges"] = copy.deepcopy(
                {k: [float(x) for x in v] for k, v in env.command_ranges.items()}
            )
        return state

    def save(self, path, infos=None):
        checkpoint_infos = dict(curriculum_state=self._curriculum_state())
        if infos is not None:
            checkpoint_infos["caller_infos"] = infos
        torch.save({
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self._completed_iterations(),
            "infos": checkpoint_infos,
        }, path)

    def load(self, path, load_optimizer=True):
        loaded = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded["model_state_dict"])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        self.current_learning_iteration = int(loaded["iter"])
        infos = loaded.get("infos")
        state = infos.get("curriculum_state") if isinstance(infos, dict) else None
        if self.cfg.get("restore_curriculum_on_resume", True):
            self._restore_curriculum(state)
        return infos.get("caller_infos") if isinstance(infos, dict) else infos

    def _restore_curriculum(self, state):
        env = self.env
        if not isinstance(state, dict) or state.get("version") != CURRICULUM_STATE_VERSION:
            # A checkpoint from another runner: approximate the step counter
            # from the iteration and leave terrain/command curricula as reset.
            env.common_step_counter = self.current_learning_iteration * self.num_steps_per_env
            print(f"[SymmetricOnPolicyRunner] no curriculum state; step counter set to "
                  f"{env.common_step_counter} from iteration {self.current_learning_iteration}")
            return
        levels = state.get("terrain_levels")
        if levels is not None and hasattr(env, "terrain_levels"):
            if levels.shape != env.terrain_levels.shape:
                raise ValueError("checkpoint terrain_levels do not match num_envs")
            env.terrain_levels[:] = levels.to(env.terrain_levels.device)
            env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
        ranges = state.get("command_ranges")
        if ranges is not None and hasattr(env, "command_ranges"):
            for key, value in ranges.items():
                if key not in env.command_ranges:
                    continue
                if isinstance(env.command_ranges[key], list):
                    env.command_ranges[key][:] = value      # samplers keep the same list
                else:
                    env.command_ranges[key] = list(value)
        # Re-spawn every robot on its restored tile (the reset already sees
        # the restored schedules), then pin the counter exactly.
        env.common_step_counter = int(state["common_step_counter"])
        env.reset()
        env.common_step_counter = int(state["common_step_counter"])
        print(f"[SymmetricOnPolicyRunner] resumed at iteration {self.current_learning_iteration}, "
              f"common_step_counter {env.common_step_counter}")
