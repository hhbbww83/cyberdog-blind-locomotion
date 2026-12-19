# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR, envs
from time import time
from warnings import WarningMessage
import numpy as np
import os
import math

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
from collections import deque


import torch
from torch import Tensor
from typing import Tuple, Dict

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg

class LeggedRobot(BaseTask):
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        clip_actions = self.cfg.normalization.clip_actions
        # Keep the policy output before deployment-time clipping.  Existing
        # tasks continue to score the clipped action by default, while fresh
        # policies can opt into raw-output regularization.  Without this
        # buffer every value beyond +/-clip_actions is indistinguishable to
        # the reward and an actor can drift to very large, non-transferable
        # means while producing the same simulated torque target.
        self.raw_actions = actions.to(self.device)
        self.actions = torch.clip(
            self.raw_actions, -clip_actions, clip_actions
        )
        # step physics and render each frame
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        self._accumulate_curriculum_metrics()
        self._post_physics_step_callback()
        self._update_stand_command_time()
        # V3 stair tasks maintain a short, training-only recovery window after
        # a foot touches an ascent riser.  Update it before termination/reward
        # evaluation so the first impact frame is supervised immediately.
        self._update_stair_contact_recovery()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)

        # Preserve one policy-step foot sweeps for the opt-in analytic riser
        # detector.  Rigid-body tensors are stale immediately after an indexed
        # reset, so the first post-reset transition is deliberately ignored.
        if hasattr(self, "last_feet_world_pos"):
            self.last_feet_world_pos[:] = self.rigid_state[
                :, self.feet_indices, :3
            ]
            self.last_feet_position_valid[:] = True
            self.last_feet_position_valid[env_ids] = False
        if hasattr(self, "last_feet_world_velocity"):
            self.last_feet_world_velocity[:] = self.rigid_state[
                :, self.feet_indices, 7:10
            ]
            self.last_feet_velocity_valid[:] = True
            self.last_feet_velocity_valid[env_ids] = False

        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def check_termination(self):
        """ Check if environments need to be reset
        """
        termination_force_threshold = float(getattr(self.cfg.asset, "termination_force_threshold", 1.0))
        contact_reset = torch.any(
            torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1)
            > termination_force_threshold,
            dim=1
        )
        min_episode_length_steps = int(getattr(self.cfg.env, "min_episode_length_steps", 0))
        if min_episode_length_steps > 0:
            contact_reset &= (self.episode_length_buf >= min_episode_length_steps)

        if getattr(self.cfg.rewards, "terminate_on_low_base", False):
            base_height = self.root_states[:, 2] - self._get_heights_at_world_points(
                self.root_states[:, :3].unsqueeze(1)
            ).squeeze(1)
            low_base = base_height < float(self.cfg.rewards.low_base_height)
            if min_episode_length_steps > 0:
                low_base &= (self.episode_length_buf >= min_episode_length_steps)
            self.low_base_time = torch.where(
                low_base,
                self.low_base_time + self.dt,
                torch.zeros_like(self.low_base_time),
            )
            contact_reset |= self.low_base_time >= float(self.cfg.rewards.low_base_hold_s)
        if getattr(
            self.cfg.rewards,
            "terminate_on_hard_stair_riser_collision",
            False,
        ):
            ascent, descent = self._sensor_stair_reward_masks()
            ascent_only = bool(
                getattr(
                    self.cfg.rewards,
                    "stair_termination_ascent_only",
                    False,
                )
            )
            hard_contact = (
                (
                    self._stair_up_riser_collision_score()
                    >= float(self.cfg.rewards.hard_stair_riser_score_threshold)
                )
                & ascent
            )
            if not ascent_only:
                hard_contact |= (
                    self._stair_riser_collision_score()
                    >= float(self.cfg.rewards.hard_stair_riser_score_threshold)
                ) & descent
            self.hard_stair_riser_contact_steps = torch.where(
                hard_contact,
                self.hard_stair_riser_contact_steps + 1,
                torch.zeros_like(self.hard_stair_riser_contact_steps),
            )
            contact_reset |= self.hard_stair_riser_contact_steps >= int(
                self.cfg.rewards.hard_stair_riser_confirm_steps
            )
            if getattr(
                self.cfg.rewards,
                "terminate_on_stair_riser_sweep",
                False,
            ) and self.common_step_counter >= int(
                getattr(
                    self.cfg.rewards,
                    "stair_sweep_termination_warmup_steps",
                    0,
                )
            ):
                # A geometric sweep below the required clearance is already
                # the transition into a riser/edge; waiting for a second frame
                # would let the foot pass through the face before resetting.
                contact_reset |= (
                    self._stair_riser_sweep_score() > 0.0
                ) & (ascent if ascent_only else (ascent | descent))
        # V3 forward-only stair tasks treat sustained reverse motion and a
        # foot that remains loaded against a riser as failed exploration.  A
        # short recoil/touch is still allowed, which is important for a blind
        # proprioceptive policy that can only infer the step after contact.
        if getattr(self.cfg.rewards, "terminate_on_stair_reverse", False):
            ascent, descent = self._sensor_stair_reward_masks()
            active = ascent | descent
            reverse_threshold = max(
                float(
                    getattr(
                        self.cfg.rewards,
                        "stair_reverse_termination_speed_mps",
                        0.08,
                    )
                ),
                0.0,
            )
            warmup_steps = max(
                int(
                    getattr(
                        self.cfg.rewards,
                        "stair_reverse_termination_warmup_steps",
                        0,
                    )
                ),
                0,
            )
            episode_grace_steps = max(
                int(
                    round(
                        float(
                            getattr(
                                self.cfg.rewards,
                                "stair_reverse_termination_episode_grace_s",
                                0.5,
                            )
                        )
                        / self.dt
                    )
                ),
                0,
            )
            reverse = (
                active
                & (self.base_lin_vel[:, 0] < -reverse_threshold)
                & (self.episode_length_buf >= episode_grace_steps)
                & (self.common_step_counter >= warmup_steps)
            )
            self.stair_reverse_time[:] = torch.where(
                reverse,
                self.stair_reverse_time + self.dt,
                torch.zeros_like(self.stair_reverse_time),
            )
            contact_reset |= self.stair_reverse_time >= max(
                float(
                    getattr(
                        self.cfg.rewards,
                        "stair_reverse_termination_hold_s",
                        0.35,
                    )
                ),
                self.dt,
            )
        if getattr(self.cfg.rewards, "terminate_on_stair_stall", False):
            ascent, descent = self._sensor_stair_reward_masks()
            active = ascent | descent
            warmup_steps = max(
                int(
                    getattr(
                        self.cfg.rewards,
                        "stair_stall_termination_warmup_steps",
                        0,
                    )
                ),
                0,
            )
            episode_grace_steps = max(
                int(
                    round(
                        float(
                            getattr(
                                self.cfg.rewards,
                                "stair_stall_termination_episode_grace_s",
                                1.5,
                            )
                        )
                        / self.dt
                    )
                ),
                0,
            )
            minimum_progress_speed = max(
                float(
                    getattr(
                        self.cfg.rewards,
                        "stair_stall_termination_speed_mps",
                        0.05,
                    )
                ),
                0.0,
            )
            stalled = (
                active
                & (self.base_lin_vel[:, 0] < minimum_progress_speed)
                & (self.episode_length_buf >= episode_grace_steps)
                & (self.common_step_counter >= warmup_steps)
            )
            self.stair_stall_time[:] = torch.where(
                stalled,
                self.stair_stall_time + self.dt,
                torch.zeros_like(self.stair_stall_time),
            )
            contact_reset |= self.stair_stall_time >= max(
                float(
                    getattr(
                        self.cfg.rewards,
                        "stair_stall_termination_hold_s",
                        2.5,
                    )
                ),
                self.dt,
            )
        if getattr(
            self.cfg.rewards,
            "terminate_on_stair_riser_persistence",
            False,
        ):
            ascent, _ = self._sensor_stair_reward_masks()
            warmup_steps = max(
                int(
                    getattr(
                        self.cfg.rewards,
                        "stair_riser_persistence_termination_warmup_steps",
                        0,
                    )
                ),
                0,
            )
            persistence_limit = max(
                int(
                    getattr(
                        self.cfg.rewards,
                        "stair_riser_persistence_termination_steps",
                        15,
                    )
                ),
                1,
            )
            persistent = torch.amax(
                self.stair_riser_contact_consecutive_steps,
                dim=1,
            ) >= persistence_limit
            contact_reset |= (
                ascent
                & persistent
                & (self.common_step_counter >= warmup_steps)
            )
        if getattr(
            self.cfg.rewards,
            "terminate_on_stair_corridor_violation",
            False,
        ):
            ascent, _ = self._sensor_stair_reward_masks()
            corridor_limit = max(
                float(getattr(
                    self.cfg.rewards,
                    "stair_corridor_termination_half_width_m",
                    0.65,
                )),
                0.0,
            )
            lateral_offset = torch.abs(
                self.root_states[:, 1] - self.env_origins[:, 1]
            )
            contact_reset |= ascent & (lateral_offset > corridor_limit)
        self.reset_buf = contact_reset
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs
        # V4: a robot that has traversed a whole flight has finished the task.
        # Without this it keeps walking into the neighbouring tile -- which is
        # the opposite kind of staircase -- and the fall there is recorded as a
        # physical failure, which demotes it in _update_terrain_curriculum.
        # Measured on V3: 62-83 % of all stair failures happened after the
        # flight was already complete.  Marking completion as a time-out keeps
        # the PPO value bootstrap correct and stops the curriculum punishing
        # success.
        complete = self._stair_course_complete()
        if getattr(
            self.cfg.terrain, "stair_course_completion_mode", "reset"
        ) == "latch":
            # V7: record completion without ending the episode.  V4's reset
            # fixed the curriculum but cut stair episodes to ~3 s; in MuJoCo
            # that policy then failed long straight walks the Aug19 baseline
            # passes (flat 28 % vs 100 %, vx RMSE 0.26-0.48 vs 0.06-0.08).
            # The latch keeps the curriculum fix and the long episodes.
            self.stair_course_complete_buf[:] = (
                complete & ~self.stair_course_latched
            )
            self.stair_course_latched |= complete
        else:
            self.stair_course_complete_buf[:] = complete
            self.time_out_buf |= complete
        self.reset_buf |= self.time_out_buf

    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        stair_complete_stats = self._stair_completion_stats(env_ids)
        # Command limits are global. For the omnidirectional curriculum, gather
        # completed episodes across asynchronous resets before evaluating it.
        if self.cfg.commands.curriculum:
            if getattr(self.cfg.commands, "omnidirectional_curriculum", False):
                if getattr(self.cfg.commands, "axis_specific_curriculum", False):
                    self._update_axis_command_curriculum(env_ids)
                else:
                    if not hasattr(self, "_command_curriculum_lin_score_sum"):
                        self._command_curriculum_lin_score_sum = torch.zeros((), device=self.device)
                        self._command_curriculum_ang_score_sum = torch.zeros((), device=self.device)
                        self._command_curriculum_episode_count = 0

                    self._command_curriculum_lin_score_sum += torch.sum(
                        self.episode_sums["tracking_lin_vel"][env_ids]
                        / self.max_episode_length
                        / self.reward_scales["tracking_lin_vel"]
                    )
                    self._command_curriculum_ang_score_sum += torch.sum(
                        self.episode_sums["tracking_ang_vel"][env_ids]
                        / self.max_episode_length
                        / self.reward_scales["tracking_ang_vel"]
                    )
                    self._command_curriculum_episode_count += len(env_ids)

                    curriculum_due = (
                        self.common_step_counter - self._last_command_curriculum_step
                        >= self.max_episode_length
                    )
                    min_episodes = int(getattr(self.cfg.commands, "curriculum_min_episodes", 1))
                    if curriculum_due and self._command_curriculum_episode_count >= min_episodes:
                        lin_score = (
                            self._command_curriculum_lin_score_sum
                            / self._command_curriculum_episode_count
                        )
                        ang_score = (
                            self._command_curriculum_ang_score_sum
                            / self._command_curriculum_episode_count
                        )
                        self.update_command_curriculum(
                            env_ids,
                            lin_score=lin_score,
                            ang_score=ang_score,
                        )
                        self._command_curriculum_lin_score_sum.zero_()
                        self._command_curriculum_ang_score_sum.zero_()
                        self._command_curriculum_episode_count = 0
                        self._last_command_curriculum_step = self.common_step_counter
            elif self.common_step_counter % self.max_episode_length == 0:
                self.update_command_curriculum(env_ids)

        # Select optional mid-stair reset contexts before DOF/root state
        # initialization so both functions can use the same environment mask.
        self._prepare_stair_reset_context(env_ids)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        if getattr(self.cfg.commands, "command_ramp_enabled", False):
            self.commands[env_ids] = 0.0
            self.raw_commands[env_ids] = 0.0
            self.command_targets[env_ids] = 0.0
        self._resample_commands(env_ids)
        self._resample_pd_gains(env_ids)


        # reset buffers
        self.actions[env_ids] = 0.0
        self.raw_actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.
        self.last_last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.low_base_time[env_ids] = 0.
        self.stair_reverse_time[env_ids] = 0.
        self.stair_stall_time[env_ids] = 0.
        self.hard_stair_riser_contact_steps[env_ids] = 0
        self.stair_riser_contact_mask[env_ids] = False
        self.stair_riser_new_contact_mask[env_ids] = False
        self.stair_riser_contact_consecutive_steps[env_ids] = 0
        self.stair_riser_contact_release_score[env_ids] = 0.0
        self.last_stair_tread_contacts[env_ids] = False
        self.stair_recovery_steps_remaining[env_ids] = 0
        self.stair_surface_clearance_gain[env_ids] = 0.0
        self.last_stair_surface_clearance[env_ids] = 0.0
        self.last_stair_surface_clearance_valid[env_ids] = False
        self.last_feet_position_valid[env_ids] = False
        self.last_feet_velocity_valid[env_ids] = False
        self.stair_course_latched[env_ids] = False
        self.stand_command_time[env_ids] = 0.
        self.terrain_expected_distance[env_ids] = 0.0
        self.terrain_directed_distance[env_ids] = 0.0
        self.command_axis_score_sums[env_ids] = 0.0
        self.command_axis_score_counts[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
            if hasattr(self, "terrain_stair_mask"):
                stair_env_mask = self.terrain_stair_mask[
                    self.terrain_levels, self.terrain_types
                ]
                if torch.any(stair_env_mask):
                    stair_levels = self.terrain_levels[stair_env_mask].float()
                    self.extras["episode"]["stair_terrain_level"] = torch.mean(
                        stair_levels
                    )
                    hard_level = int(
                        getattr(
                            self.cfg.terrain,
                            "stair_hard_level_log_threshold",
                            max(self.max_terrain_level - 3, 0),
                        )
                    )
                    self.extras["episode"]["stair_hard_level_fraction"] = torch.mean(
                        (stair_levels >= hard_level).float()
                    )
        for key, value in stair_complete_stats.items():
            self.extras["episode"][key] = value
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
            if getattr(self.cfg.commands, "omnidirectional_curriculum", False):
                self.extras["episode"]["max_command_y"] = self.command_ranges["lin_vel_y"][1]
                self.extras["episode"]["max_command_yaw"] = self.command_ranges["ang_vel_yaw"][1]
                if getattr(self.cfg.commands, "axis_specific_curriculum", False):
                    for axis, score in zip(("x", "y", "yaw"), self._last_command_curriculum_scores):
                        if torch.isfinite(score):
                            self.extras["episode"][f"command_score_{axis}"] = float(score)
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf


        # ---------------- reset history stacking buffers ----------------
        # clear only the envs being reset (avoid history leakage across episodes)
        if hasattr(self, "obs_history"):
            for i in range(self.obs_history.maxlen):
                self.obs_history[i][env_ids] *= 0.0

        if hasattr(self, "critic_history"):
            for i in range(self.critic_history.maxlen):
                self.critic_history[i][env_ids] *= 0.0


    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        stair_safety_names = set(
            getattr(
                self.cfg.rewards,
                "stair_safety_curriculum_reward_names",
                (),
            )
        )
        stair_safety_scale = self._stair_safety_reward_curriculum_scale()
        group_scales = self._reward_group_curriculum_scales()
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]()
            if name in stair_safety_names:
                rew = rew * stair_safety_scale
            if name in group_scales:
                rew = rew * group_scales[name]
            rew = rew * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def _reward_group_curriculum_scales(self):
        """Opt-in: several independently scheduled reward groups.

        The single stair_safety curriculum can only express "penalties later".
        V7 needs an ordering -- climb first, then stop touching risers, then
        climb gently -- so each group has its own start and ramp.  Returns an
        empty mapping when unset, leaving every existing task unchanged.
        """
        groups = getattr(self.cfg.rewards, "reward_curriculum_groups", None)
        if not groups:
            return {}
        scales = {}
        for group in groups.values():
            start = float(group.get("scale_start", 0.0))
            final = float(group.get("scale_final", 1.0))
            begin = int(group.get("start_step", 0))
            steps = int(group.get("ramp_steps", 0))
            if steps <= 0:
                progress = 1.0 if self.common_step_counter >= begin else 0.0
            else:
                progress = float(np.clip(
                    (self.common_step_counter - begin) / float(steps), 0.0, 1.0
                ))
            value = start + progress * (final - start)
            for name in group["names"]:
                if name in scales:
                    raise ValueError(
                        "reward %s appears in two curriculum groups" % name
                    )
                scales[name] = value
        return scales

    def _stair_safety_reward_curriculum_scale(self):
        """Return an opt-in scalar for gradually enabling stair shaping.

        Existing tasks do not configure the curriculum and therefore retain
        exactly their historical reward values.  Fresh policies can start
        with weak safety shaping and reach the full configured scale only
        after basic locomotion has emerged.
        """
        start = float(
            getattr(self.cfg.rewards, "stair_safety_scale_start", 1.0)
        )
        final = float(
            getattr(self.cfg.rewards, "stair_safety_scale_final", start)
        )
        start_step = max(
            int(getattr(self.cfg.rewards, "stair_safety_start_step", 0)), 0
        )
        curriculum_steps = max(
            int(
                getattr(
                    self.cfg.rewards,
                    "stair_safety_curriculum_steps",
                    0,
                )
            ),
            0,
        )
        if curriculum_steps == 0:
            return final
        progress = np.clip(
            (self.common_step_counter - start_step) / float(curriculum_steps),
            0.0,
            1.0,
        )
        return start + float(progress) * (final - start)


    def compute_observations(self):
        """ Computes observations (with frame stacking for actor + privileged) """

        # ---------------- 1) single-frame actor obs ----------------
        obs_single = torch.cat((
            self.base_ang_vel * self.obs_scales.ang_vel,
            self.projected_gravity,
            self.commands[:, :3] * self.commands_scale,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
            self.actions,
        ), dim=-1)

        # ---------------- 2) single-frame privileged obs ----------------
        priv_single = torch.cat((
            self.base_lin_vel * self.obs_scales.lin_vel,
            self.base_ang_vel * self.obs_scales.ang_vel,
            self.projected_gravity,
            self.commands[:, :3] * self.commands_scale,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
            self.actions,
        ), dim=-1)

        if self.cfg.terrain.measure_heights:
            heights = torch.clip(
                self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights,
                -1, 1.
            ) * self.obs_scales.height_measurements
            # NOTE: your actor obs doesn't include heights, but privileged does (same as your original code)
            priv_single = torch.cat((priv_single, heights), dim=-1)

        # ---------------- domain-rand privileged info ----------------
        # Normalize each DR parameter to [-1, 1] using its configured range.
        # When DR is disabled the tensor stays at its init value (0 or 1),
        # which maps to 0 after normalisation — a neutral signal for the Critic.
        dr_cfg = self.cfg.domain_rand

        # ground friction (1 dim)
        if self.cfg.domain_rand.randomize_friction:
            fr_lo, fr_hi = dr_cfg.friction_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_ground_friction, fr_lo, fr_hi)), dim=-1)

        # joint friction (num_dof dims)
        if getattr(dr_cfg, 'randomize_joint_friction', False):
            jf_lo, jf_hi = dr_cfg.joint_friction_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_joint_friction, jf_lo, jf_hi)), dim=-1)

        # added base mass (1 dim)
        if dr_cfg.randomize_base_mass:
            am_lo, am_hi = dr_cfg.added_mass_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_added_mass, am_lo, am_hi)), dim=-1)

        # per-link mass scale, excluding trunk (num_bodies - 1 dims)
        if getattr(dr_cfg, 'randomize_link_mass', False):
            lm_lo, lm_hi = dr_cfg.link_mass_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_link_mass_scale, lm_lo, lm_hi)), dim=-1)

        # per-body COM offsets (num_bodies * 3 dims)
        if getattr(dr_cfg, "randomize_com", False):
            com_range = dr_cfg.com_range
            com_norm = torch.empty_like(self.dr_com_offsets)
            com_norm[..., 0] = self._norm_dr(self.dr_com_offsets[..., 0], com_range["x"][0], com_range["x"][1])
            com_norm[..., 1] = self._norm_dr(self.dr_com_offsets[..., 1], com_range["y"][0], com_range["y"][1])
            com_norm[..., 2] = self._norm_dr(self.dr_com_offsets[..., 2], com_range["z"][0], com_range["z"][1])
            priv_single = torch.cat((priv_single, com_norm.reshape(self.num_envs, -1)), dim=-1)

        # per-body inertia scale (num_bodies * 3 dims)
        if getattr(dr_cfg, "randomize_inertia", False):
            in_lo, in_hi = dr_cfg.inertia_scale_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_inertia_scales, in_lo, in_hi).reshape(self.num_envs, -1)), dim=-1)

        # Livox Avia payload randomization: mass(1) + COM(3) + inertia(3)
        if getattr(self, 'randomize_livox_avia_mass', False):
            lm_lo, lm_hi = dr_cfg.livox_avia_added_mass_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_livox_avia_added_mass, lm_lo, lm_hi)), dim=-1)

        if getattr(self, "randomize_livox_avia_com", False):
            com_range = dr_cfg.livox_avia_com_range
            livox_com_norm = torch.empty_like(self.dr_livox_avia_com_offsets)
            livox_com_norm[:, 0] = self._norm_dr(
                self.dr_livox_avia_com_offsets[:, 0], com_range["x"][0], com_range["x"][1])
            livox_com_norm[:, 1] = self._norm_dr(
                self.dr_livox_avia_com_offsets[:, 1], com_range["y"][0], com_range["y"][1])
            livox_com_norm[:, 2] = self._norm_dr(
                self.dr_livox_avia_com_offsets[:, 2], com_range["z"][0], com_range["z"][1])
            priv_single = torch.cat((priv_single, livox_com_norm), dim=-1)

        if getattr(self, "randomize_livox_avia_inertia", False):
            in_lo, in_hi = dr_cfg.livox_avia_inertia_scale_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_livox_avia_inertia_scales, in_lo, in_hi)), dim=-1)

        # Livox mount bracket randomization: mass(1) + COM(3) + inertia(3)
        if getattr(self, 'randomize_livox_mount_bracket_mass', False):
            bm_lo, bm_hi = dr_cfg.livox_mount_bracket_added_mass_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_livox_mount_bracket_added_mass, bm_lo, bm_hi)), dim=-1)

        if getattr(self, "randomize_livox_mount_bracket_com", False):
            com_range = dr_cfg.livox_mount_bracket_com_range
            bracket_com_norm = torch.empty_like(self.dr_livox_mount_bracket_com_offsets)
            bracket_com_norm[:, 0] = self._norm_dr(
                self.dr_livox_mount_bracket_com_offsets[:, 0], com_range["x"][0], com_range["x"][1])
            bracket_com_norm[:, 1] = self._norm_dr(
                self.dr_livox_mount_bracket_com_offsets[:, 1], com_range["y"][0], com_range["y"][1])
            bracket_com_norm[:, 2] = self._norm_dr(
                self.dr_livox_mount_bracket_com_offsets[:, 2], com_range["z"][0], com_range["z"][1])
            priv_single = torch.cat((priv_single, bracket_com_norm), dim=-1)

        if getattr(self, "randomize_livox_mount_bracket_inertia", False):
            in_lo, in_hi = dr_cfg.livox_mount_bracket_inertia_scale_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_livox_mount_bracket_inertia_scales, in_lo, in_hi)), dim=-1)

        # kp factor (num_dof dims)
        if getattr(dr_cfg, 'randomize_Kp_factor', False):
            kp_lo, kp_hi = dr_cfg.Kp_factor_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_kp_factor, kp_lo, kp_hi)), dim=-1)

        # kd factor (num_dof dims)
        if getattr(dr_cfg, 'randomize_Kd_factor', False):
            kd_lo, kd_hi = dr_cfg.Kd_factor_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_kd_factor, kd_lo, kd_hi)), dim=-1)

        # motor strength (num_dof dims)
        if getattr(dr_cfg, 'randomize_motor_strength', False):
            ms_lo, ms_hi = dr_cfg.motor_strength_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.dr_motor_strength, ms_lo, ms_hi)), dim=-1)

        # motor zero offsets (num_dof dims)
        if getattr(dr_cfg, 'randomize_motor_zero_offset', False):
            zo_lo, zo_hi = dr_cfg.motor_zero_offset_range
            priv_single = torch.cat((priv_single,
                self._norm_dr(self.motor_zero_offsets, zo_lo, zo_hi)), dim=-1)

        # ---------------- 3) noise on current frame only ----------------
        if self.add_noise:
            obs_now = obs_single + (2 * torch.rand_like(obs_single) - 1) * self.noise_scale_vec
        else:
            obs_now = obs_single

        # ---------------- 4) update histories ----------------
        if self.obs_history.maxlen > 1:
            self.obs_history.append(obs_now)

            obs_stack = torch.stack(
                [self.obs_history[i] for i in range(self.obs_history.maxlen)],
                dim=1
            )  # (N, T, K)
            self.obs_buf = obs_stack.reshape(self.num_envs, -1)  # (N, T*K)
        else:
            self.obs_buf = obs_now

        if self.critic_history.maxlen > 1:
            self.critic_history.append(priv_single)

            self.privileged_obs_buf = torch.cat(
                [self.critic_history[i] for i in range(self.critic_history.maxlen)],
                dim=1
            )  # (N, T*P)
        else:
            self.privileged_obs_buf = priv_single

    @staticmethod
    def _norm_dr(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
        """Normalise a DR parameter tensor to [-1, 1] given its sample range."""
        mean = (low + high) * 0.5
        half = max((high - low) * 0.5, 1e-5)
        return (x - mean) / half

    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = getattr(self, 'terrain_class', Terrain)(self.cfg.terrain, self.num_envs)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    #------------- Callbacks --------------
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id==0:
                # prepare friction randomization
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(friction_range[0], friction_range[1], (num_buckets,1), device='cpu')
                self.friction_coeffs = friction_buckets[bucket_ids]

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]

            # store for privileged obs
            if hasattr(self, 'dr_ground_friction'):
                self.dr_ground_friction[env_id, 0] = float(self.friction_coeffs[env_id, 0])
        return props

    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit

        # Joint-level (DOF) friction randomization — independent of ground/body friction.
        # PhysX dof_props["friction"] implements Coulomb friction at the joint, which
        # effectively models actuator dry friction (gear-train, bearings).
        if getattr(self.cfg.domain_rand, 'randomize_joint_friction', False):
            jf_low, jf_high = self.cfg.domain_rand.joint_friction_range
            for j in range(len(props)):
                val = float(np.random.uniform(jf_low, jf_high))
                props["friction"][j] = val
                if hasattr(self, 'dr_joint_friction'):
                    self.dr_joint_friction[env_id, j] = val
        return props

    def _process_rigid_body_props(self, props, env_id):
        # if env_id==0:
        #     sum = 0
        #     for i, p in enumerate(props):
        #         sum += p.mass
        #         print(f"Mass of body {i}: {p.mass} (before randomization)")
        #     print(f"Total mass {sum} (before randomization)")
        # randomize base mass
        if self.cfg.domain_rand.randomize_base_mass:
            rng = self.cfg.domain_rand.added_mass_range
            props[0].mass += np.random.uniform(rng[0], rng[1])
        return props

    def _dr_prepare_tables_once(self):
        """Prepare per-env random tables for COM offsets and inertia scales."""
        if getattr(self, "_dr_tables_ready", False):
            return

        n_envs = self.num_envs
        n_bodies = self.num_bodies

        if getattr(self.cfg.domain_rand, "randomize_com", False):
            com_range = self.cfg.domain_rand.com_range
            dx = torch_rand_float(com_range["x"][0], com_range["x"][1], (n_envs * n_bodies, 1), device="cpu")
            dy = torch_rand_float(com_range["y"][0], com_range["y"][1], (n_envs * n_bodies, 1), device="cpu")
            dz = torch_rand_float(com_range["z"][0], com_range["z"][1], (n_envs * n_bodies, 1), device="cpu")
            self._dr_com_offsets = torch.cat([dx, dy, dz], dim=-1).view(n_envs, n_bodies, 3)
            self.dr_com_offsets = self._dr_com_offsets.to(self.device)
        else:
            self._dr_com_offsets = None
            self.dr_com_offsets = torch.zeros(n_envs, n_bodies, 3, dtype=torch.float, device=self.device)

        if getattr(self.cfg.domain_rand, "randomize_inertia", False):
            inertia_scale_range = self.cfg.domain_rand.inertia_scale_range
            self._dr_inertia_scales = torch_rand_float(
                inertia_scale_range[0], inertia_scale_range[1], (n_envs * n_bodies, 3), device="cpu"
            ).view(n_envs, n_bodies, 3)
            self.dr_inertia_scales = self._dr_inertia_scales.to(self.device)
        else:
            self._dr_inertia_scales = None
            self.dr_inertia_scales = torch.ones(n_envs, n_bodies, 3, dtype=torch.float, device=self.device)

        if getattr(self, "randomize_livox_avia_com", False):
            com_range = self.cfg.domain_rand.livox_avia_com_range
            dx = torch_rand_float(com_range["x"][0], com_range["x"][1], (n_envs, 1), device="cpu")
            dy = torch_rand_float(com_range["y"][0], com_range["y"][1], (n_envs, 1), device="cpu")
            dz = torch_rand_float(com_range["z"][0], com_range["z"][1], (n_envs, 1), device="cpu")
            self._dr_livox_avia_com_offsets = torch.cat([dx, dy, dz], dim=-1)
            self.dr_livox_avia_com_offsets = self._dr_livox_avia_com_offsets.to(self.device)
        else:
            self._dr_livox_avia_com_offsets = None
            self.dr_livox_avia_com_offsets = torch.zeros(n_envs, 3, dtype=torch.float, device=self.device)

        if getattr(self, "randomize_livox_avia_inertia", False):
            inertia_scale_range = self.cfg.domain_rand.livox_avia_inertia_scale_range
            self._dr_livox_avia_inertia_scales = torch_rand_float(
                inertia_scale_range[0], inertia_scale_range[1], (n_envs, 3), device="cpu"
            )
            self.dr_livox_avia_inertia_scales = self._dr_livox_avia_inertia_scales.to(self.device)
        else:
            self._dr_livox_avia_inertia_scales = None
            self.dr_livox_avia_inertia_scales = torch.ones(n_envs, 3, dtype=torch.float, device=self.device)

        if getattr(self, "randomize_livox_mount_bracket_com", False):
            com_range = self.cfg.domain_rand.livox_mount_bracket_com_range
            dx = torch_rand_float(com_range["x"][0], com_range["x"][1], (n_envs, 1), device="cpu")
            dy = torch_rand_float(com_range["y"][0], com_range["y"][1], (n_envs, 1), device="cpu")
            dz = torch_rand_float(com_range["z"][0], com_range["z"][1], (n_envs, 1), device="cpu")
            self._dr_livox_mount_bracket_com_offsets = torch.cat([dx, dy, dz], dim=-1)
            self.dr_livox_mount_bracket_com_offsets = self._dr_livox_mount_bracket_com_offsets.to(self.device)
        else:
            self._dr_livox_mount_bracket_com_offsets = None
            self.dr_livox_mount_bracket_com_offsets = torch.zeros(n_envs, 3, dtype=torch.float, device=self.device)

        if getattr(self, "randomize_livox_mount_bracket_inertia", False):
            inertia_scale_range = self.cfg.domain_rand.livox_mount_bracket_inertia_scale_range
            self._dr_livox_mount_bracket_inertia_scales = torch_rand_float(
                inertia_scale_range[0], inertia_scale_range[1], (n_envs, 3), device="cpu"
            )
            self.dr_livox_mount_bracket_inertia_scales = self._dr_livox_mount_bracket_inertia_scales.to(self.device)
        else:
            self._dr_livox_mount_bracket_inertia_scales = None
            self.dr_livox_mount_bracket_inertia_scales = torch.ones(n_envs, 3, dtype=torch.float, device=self.device)

        self._dr_tables_ready = True

    def _apply_mass_randomization(self, props, env_id):
        """Only randomize mass."""
        livox_body_idx = getattr(self, "livox_avia_body_index", None)
        bracket_body_idx = getattr(self, "livox_mount_bracket_body_index", None)
        if self.cfg.domain_rand.randomize_base_mass:
            rng = self.cfg.domain_rand.added_mass_range
            delta = float(np.random.uniform(rng[0], rng[1]))
            props[0].mass += delta
            if hasattr(self, 'dr_added_mass'):
                self.dr_added_mass[env_id, 0] = delta
        if getattr(self.cfg.domain_rand, 'randomize_link_mass', False):
            rng = self.cfg.domain_rand.link_mass_range
            for i in range(1, len(props)):
                if livox_body_idx == i or bracket_body_idx == i:
                    continue
                scale = float(np.random.uniform(rng[0], rng[1]))
                props[i].mass *= scale
                if hasattr(self, 'dr_link_mass_scale') and i - 1 < self.dr_link_mass_scale.shape[1]:
                    self.dr_link_mass_scale[env_id, i - 1] = scale
        if getattr(self, 'randomize_livox_avia_mass', False):
            if livox_body_idx is not None and livox_body_idx < len(props):
                rng = self.cfg.domain_rand.livox_avia_added_mass_range
                delta = float(np.random.uniform(rng[0], rng[1]))
                min_mass = float(getattr(self.cfg.domain_rand, 'min_livox_avia_mass', 0.01))
                old_mass = props[livox_body_idx].mass
                props[livox_body_idx].mass = max(old_mass + delta, min_mass)
                if hasattr(self, 'dr_livox_avia_added_mass'):
                    self.dr_livox_avia_added_mass[env_id, 0] = props[livox_body_idx].mass - old_mass
        if getattr(self, 'randomize_livox_mount_bracket_mass', False):
            if bracket_body_idx is not None and bracket_body_idx < len(props):
                rng = self.cfg.domain_rand.livox_mount_bracket_added_mass_range
                delta = float(np.random.uniform(rng[0], rng[1]))
                min_mass = float(getattr(self.cfg.domain_rand, 'min_livox_mount_bracket_mass', 0.002))
                old_mass = props[bracket_body_idx].mass
                props[bracket_body_idx].mass = max(old_mass + delta, min_mass)
                if hasattr(self, 'dr_livox_mount_bracket_added_mass'):
                    self.dr_livox_mount_bracket_added_mass[env_id, 0] = props[bracket_body_idx].mass - old_mass
        return props

    def _apply_com_inertia_randomization(self, props, env_id):
        """Apply COM offsets and inertia scaling without touching mass."""
        self._dr_prepare_tables_once()
        livox_body_idx = getattr(self, "livox_avia_body_index", None)
        bracket_body_idx = getattr(self, "livox_mount_bracket_body_index", None)

        if getattr(self, "_dr_com_offsets", None) is not None:
            offsets = self._dr_com_offsets[env_id]
            for body_idx in range(len(props)):
                if (
                    livox_body_idx == body_idx
                    and body_idx != 0
                    and getattr(self, "randomize_livox_avia_com", False)
                ):
                    continue
                if (
                    bracket_body_idx == body_idx
                    and body_idx != 0
                    and getattr(self, "randomize_livox_mount_bracket_com", False)
                ):
                    continue
                props[body_idx].com.x += float(offsets[body_idx, 0])
                props[body_idx].com.y += float(offsets[body_idx, 1])
                props[body_idx].com.z += float(offsets[body_idx, 2])

        if (
            getattr(self, "_dr_livox_avia_com_offsets", None) is not None
            and livox_body_idx is not None
            and livox_body_idx < len(props)
        ):
            offset = self._dr_livox_avia_com_offsets[env_id]
            props[livox_body_idx].com.x += float(offset[0])
            props[livox_body_idx].com.y += float(offset[1])
            props[livox_body_idx].com.z += float(offset[2])

        if (
            getattr(self, "_dr_livox_mount_bracket_com_offsets", None) is not None
            and bracket_body_idx is not None
            and bracket_body_idx < len(props)
        ):
            offset = self._dr_livox_mount_bracket_com_offsets[env_id]
            props[bracket_body_idx].com.x += float(offset[0])
            props[bracket_body_idx].com.y += float(offset[1])
            props[bracket_body_idx].com.z += float(offset[2])

        if getattr(self, "_dr_inertia_scales", None) is not None:
            scales = self._dr_inertia_scales[env_id]
            for body_idx in range(len(props)):
                if (
                    livox_body_idx == body_idx
                    and body_idx != 0
                    and getattr(self, "randomize_livox_avia_inertia", False)
                ):
                    continue
                if (
                    bracket_body_idx == body_idx
                    and body_idx != 0
                    and getattr(self, "randomize_livox_mount_bracket_inertia", False)
                ):
                    continue
                props[body_idx].inertia.x *= float(scales[body_idx, 0])
                props[body_idx].inertia.y *= float(scales[body_idx, 1])
                props[body_idx].inertia.z *= float(scales[body_idx, 2])

        if (
            getattr(self, "_dr_livox_avia_inertia_scales", None) is not None
            and livox_body_idx is not None
            and livox_body_idx < len(props)
        ):
            scale = self._dr_livox_avia_inertia_scales[env_id]
            props[livox_body_idx].inertia.x *= float(scale[0])
            props[livox_body_idx].inertia.y *= float(scale[1])
            props[livox_body_idx].inertia.z *= float(scale[2])

        if (
            getattr(self, "_dr_livox_mount_bracket_inertia_scales", None) is not None
            and bracket_body_idx is not None
            and bracket_body_idx < len(props)
        ):
            scale = self._dr_livox_mount_bracket_inertia_scales[env_id]
            props[bracket_body_idx].inertia.x *= float(scale[0])
            props[bracket_body_idx].inertia.y *= float(scale[1])
            props[bracket_body_idx].inertia.z *= float(scale[2])

        return props

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        self.command_resample_steps_remaining -= 1
        self.stair_restart_steps_remaining.clamp_(min=0)
        self.stair_restart_steps_remaining -= (
            self.stair_restart_steps_remaining > 0
        ).long()

        # The v2 ascent curriculum chooses a physical tread rather than a
        # guessed travel time.  Trigger the zero-command segment when the base
        # reaches that tread; the regular timer remains a safe fallback.
        tread_trigger = (
            (self.stair_pause_phase == 1)
            & torch.isfinite(self.stair_pause_trigger_x)
            & (self.root_states[:, 0] >= self.stair_pause_trigger_x)
        )
        self.command_resample_steps_remaining[tread_trigger] = 0
        env_ids = (self.command_resample_steps_remaining <= 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        if getattr(self.cfg.commands, "command_ramp_enabled", False):
            self._update_command_ramp()
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)
        elif getattr(self.cfg.commands, "translation_heading_hold", False):
            self._apply_translation_heading_hold()

        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()

    def _resample_commands(self, env_ids):
        """Randomly select commands for the requested environments.

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        if len(env_ids) == 0:
            return

        previous_commands = self.commands[env_ids].clone()

        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        if getattr(self.cfg.commands, "structured_sampling", False):
            mode = torch.rand(len(env_ids), device=self.device)
            stand_end = float(self.cfg.commands.stand_probability)
            forward_end = stand_end + float(self.cfg.commands.forward_probability)
            lateral_end = forward_end + float(self.cfg.commands.lateral_probability)
            yaw_end = lateral_end + float(self.cfg.commands.yaw_probability)
            if yaw_end > 1.0 + 1e-6:
                raise ValueError("Structured command probabilities must sum to at most 1.0")

            stand_mask = mode < stand_end
            forward_mask = (mode >= stand_end) & (mode < forward_end)
            lateral_mask = (mode >= forward_end) & (mode < lateral_end)
            yaw_mask = (mode >= lateral_end) & (mode < yaw_end)
            mixed_mask = mode >= yaw_end

            if getattr(self.cfg.commands, "terrain_aware_sampling", False):
                stair_mask = self._is_stair_terrain(env_ids)
                stair_stand_end = float(self.cfg.commands.stair_stand_probability)
                stair_forward_end = (
                    stair_stand_end + float(self.cfg.commands.stair_forward_probability)
                )
                if stair_forward_end > 1.0 + 1e-6:
                    raise ValueError("Stair command probabilities must sum to at most 1.0")
                stand_mask[stair_mask] = mode[stair_mask] < stair_stand_end
                forward_mask[stair_mask] = (
                    (mode[stair_mask] >= stair_stand_end)
                    & (mode[stair_mask] < stair_forward_end)
                )
                lateral_mask[stair_mask] = False
                yaw_mask[stair_mask] = False
                mixed_mask[stair_mask] = mode[stair_mask] >= stair_forward_end

            stand_ids = env_ids[stand_mask]
            forward_ids = env_ids[forward_mask]
            lateral_ids = env_ids[lateral_mask]
            yaw_ids = env_ids[yaw_mask]
            mixed_ids = env_ids[mixed_mask]

            self.commands[stand_ids] = 0.0
            self.commands[forward_ids, 1:3] = 0.0
            self.commands[lateral_ids, 0] = 0.0
            self.commands[lateral_ids, 2] = 0.0
            self.commands[yaw_ids, :2] = 0.0

            low_speed_probability = float(
                getattr(self.cfg.commands, "low_speed_probability", 0.0)
            )
            if not 0.0 <= low_speed_probability <= 1.0:
                raise ValueError("low_speed_probability must be in [0, 1]")
            if low_speed_probability > 0.0:
                forward_groups = [
                    (
                        forward_ids,
                        float(getattr(self.cfg.commands, "backward_fraction", 0.5)),
                    )
                ]
                stair_backward_fraction = getattr(
                    self.cfg.commands, "stair_backward_fraction", None
                )
                if (
                    getattr(self.cfg.commands, "terrain_aware_sampling", False)
                    and stair_backward_fraction is not None
                ):
                    stair_forward_mask = self._is_stair_terrain(forward_ids)
                    forward_groups = [
                        (
                            forward_ids[~stair_forward_mask],
                            float(getattr(self.cfg.commands, "backward_fraction", 0.5)),
                        ),
                        (
                            forward_ids[stair_forward_mask],
                            float(stair_backward_fraction),
                        ),
                    ]

                for forward_group_ids, negative_fraction in forward_groups:
                    self._sample_structured_command_axis(
                        forward_group_ids,
                        command_index=0,
                        command_range_name="lin_vel_x",
                        low_speed_range=self.cfg.commands.low_speed_x_range,
                        negative_fraction=negative_fraction,
                        low_speed_probability=low_speed_probability,
                    )
                self._sample_structured_command_axis(
                    lateral_ids,
                    command_index=1,
                    command_range_name="lin_vel_y",
                    low_speed_range=self.cfg.commands.low_speed_y_range,
                    negative_fraction=0.5,
                    low_speed_probability=low_speed_probability,
                )
                self._sample_structured_command_axis(
                    yaw_ids,
                    command_index=2,
                    command_range_name="ang_vel_yaw",
                    low_speed_range=self.cfg.commands.low_speed_yaw_range,
                    negative_fraction=0.5,
                    low_speed_probability=low_speed_probability,
                )

            if getattr(self.cfg.commands, "terrain_aware_sampling", False):
                stair_mixed_ids = mixed_ids[self._is_stair_terrain(mixed_ids)]
                self.commands[stair_mixed_ids, 1] *= float(
                    self.cfg.commands.stair_mixed_lateral_scale
                )
                self.commands[stair_mixed_ids, 2] *= float(
                    self.cfg.commands.stair_mixed_yaw_scale
                )

                stair_forward_ids = forward_ids[
                    self._is_stair_terrain(forward_ids)
                ]
                self._sample_stair_forward_speeds(stair_forward_ids)
                if getattr(
                    self.cfg.commands,
                    "stair_ascent_force_positive_forward",
                    False,
                ) and len(stair_forward_ids) > 0:
                    ascent, _ = self._stair_ascent_descent_masks(
                        stair_forward_ids
                    )
                    ascent_ids = stair_forward_ids[ascent]
                    self.commands[ascent_ids, 0] = torch.abs(
                        self.commands[ascent_ids, 0]
                    )
                    self.commands[ascent_ids, 1:3] = 0.0

            forward_speed_choices = getattr(
                self.cfg.commands, "forward_speed_choices", None
            )
            if forward_speed_choices is not None and len(forward_ids) > 0:
                if not forward_speed_choices or any(
                    float(value) <= 0.0 for value in forward_speed_choices
                ):
                    raise ValueError(
                        "commands.forward_speed_choices must contain positive values"
                    )
                speed_indices = torch.randint(
                    0,
                    len(forward_speed_choices),
                    (len(forward_ids),),
                    device=self.device,
                )
                speed_table = torch.tensor(
                    forward_speed_choices,
                    dtype=self.commands.dtype,
                    device=self.device,
                )
                sampled_speeds = speed_table[speed_indices]
                if getattr(
                    self.cfg.commands, "forward_speed_force_positive", False
                ):
                    signs = torch.ones_like(sampled_speeds)
                else:
                    negative_probability = float(
                        getattr(self.cfg.commands, "backward_fraction", 0.5)
                    )
                    signs = torch.where(
                        torch.rand(len(forward_ids), device=self.device)
                        < negative_probability,
                        -torch.ones_like(sampled_speeds),
                        torch.ones_like(sampled_speeds),
                    )
                self.commands[forward_ids, 0] = signs * sampled_speeds
                self.commands[forward_ids, 1:3] = 0.0

            if getattr(self.cfg.commands, "limit_mixed_commands", False):
                self._limit_mixed_commands(mixed_ids)
        else:
            # Preserve the original sampler for tasks that do not opt in.
            all_zero_mask = torch.rand(len(env_ids), device=self.device) < 0.05
            self.commands[env_ids[all_zero_mask]] = 0.0
            xy_zero_mask = torch.rand(len(env_ids), device=self.device) < 0.05
            self.commands[env_ids[xy_zero_mask], :2] = 0.0

        command_deadzone = float(getattr(self.cfg.commands, "command_deadzone", 0.1))
        moving_xy = torch.norm(self.commands[env_ids, :2], dim=1) > command_deadzone
        self.commands[env_ids, :2] *= moving_xy.unsqueeze(1)
        if getattr(self.cfg.commands, "apply_yaw_deadzone", False):
            moving_yaw = torch.abs(self.commands[env_ids, 2]) > command_deadzone
            self.commands[env_ids, 2] *= moving_yaw

        duration_overrides = self._apply_stair_pause_resume_sequence(env_ids)
        sampled_commands = self.commands[env_ids].clone()
        self._set_command_segment_reference(env_ids)
        self._set_command_resample_steps(
            env_ids,
            selected_commands=sampled_commands,
            duration_overrides=duration_overrides,
        )
        if getattr(self.cfg.commands, "command_ramp_enabled", False):
            self.command_targets[env_ids] = sampled_commands
            self.commands[env_ids] = previous_commands
        self.raw_commands[env_ids] = self.commands[env_ids]

    def _update_command_ramp(self):
        """Move policy commands toward sampled targets at deployable rates."""
        rates = getattr(self.cfg.commands, "command_ramp_rate", (1.0, 0.5, 0.5))
        if len(rates) != 3 or any(float(value) <= 0.0 for value in rates):
            raise ValueError("commands.command_ramp_rate must contain 3 positive values")
        max_delta = torch.tensor(
            rates,
            dtype=self.commands.dtype,
            device=self.device,
        ) * self.dt
        delta = self.command_targets[:, :3] - self.commands[:, :3]
        self.commands[:, :3] += torch.clamp(
            delta, min=-max_delta, max=max_delta
        )
        if self.commands.shape[1] > 3:
            self.commands[:, 3:] = self.command_targets[:, 3:]
        self.raw_commands[:] = self.commands

    def _nominal_commands(self):
        """Return commands before the optional outer-loop heading correction."""
        if getattr(self.cfg.commands, "translation_heading_hold", False):
            return self.raw_commands
        return self.commands

    def _apply_translation_heading_hold(self):
        """Convert translation heading error into a bounded yaw-rate command."""
        self.commands[:, :3] = self.raw_commands[:, :3]

        forward = quat_apply(self.base_quat, self.forward_vec)
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        linear_threshold = float(self.cfg.commands.heading_hold_linear_threshold)
        yaw_threshold = float(self.cfg.commands.heading_hold_yaw_threshold)
        active = (
            (torch.norm(self.raw_commands[:, :2], dim=1) > linear_threshold)
            & (torch.abs(self.raw_commands[:, 2]) <= yaw_threshold)
        )

        heading_error = wrap_to_pi(self.command_start_heading - heading)
        deadband = float(self.cfg.commands.heading_hold_deadband)
        heading_error = torch.sign(heading_error) * torch.clamp(
            torch.abs(heading_error) - deadband, min=0.0
        )
        correction = torch.clamp(
            float(self.cfg.commands.heading_hold_kp) * heading_error,
            min=-float(self.cfg.commands.heading_hold_max_yaw_rate),
            max=float(self.cfg.commands.heading_hold_max_yaw_rate),
        )
        self.commands[active, 2] = correction[active]

    def _set_command_segment_reference(self, env_ids):
        """Store the pose from which the new command should be evaluated."""
        self.command_start_pos[env_ids] = self.root_states[env_ids, :2]
        base_quat = self.root_states[env_ids, 3:7]
        forward = quat_apply(base_quat, self.forward_vec[env_ids])
        self.command_start_heading[env_ids] = torch.atan2(forward[:, 1], forward[:, 0])

    def _is_stair_terrain(self, env_ids):
        """Return a local mask for the two stair terrain bands."""
        if len(env_ids) == 0 or not getattr(self, "custom_origins", False):
            return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        # Procedural metadata is authoritative for randomized terrain as well
        # as curriculum terrain.  The old column-band inference is retained as
        # a compatibility fallback for terrain objects created without it.
        if hasattr(self, "terrain_stair_mask"):
            return self.terrain_stair_mask[
                self.terrain_levels[env_ids], self.terrain_types[env_ids]
            ]
        proportions = self.cfg.terrain.terrain_proportions
        if len(proportions) < 4:
            return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        stair_start = float(np.sum(proportions[:2]))
        stair_end = float(np.sum(proportions[:4]))
        terrain_choice = (
            self.terrain_types[env_ids].float() / float(self.cfg.terrain.num_cols) + 0.001
        )
        return (terrain_choice >= stair_start) & (terrain_choice < stair_end)

    def _stair_ascent_descent_masks(self, env_ids):
        """Return local masks for the configured stairs-up/down terrain bands."""
        empty = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        if len(env_ids) == 0 or not getattr(self, "custom_origins", False):
            return empty, empty
        if hasattr(self, "terrain_stair_mask"):
            levels = self.terrain_levels[env_ids]
            types = self.terrain_types[env_ids]
            stair = self.terrain_stair_mask[levels, types]
            step_height = self.terrain_stair_step_height[levels, types]
            # Isaac Gym's pyramid stairs rise away from the central platform
            # when step_height is negative, and descend when it is positive.
            return stair & (step_height < 0.0), stair & (step_height > 0.0)
        proportions = self.cfg.terrain.terrain_proportions
        if len(proportions) < 4:
            return empty, empty

        stair_start = float(np.sum(proportions[:2]))
        ascent_end = float(np.sum(proportions[:3]))
        descent_end = float(np.sum(proportions[:4]))
        terrain_choice = (
            self.terrain_types[env_ids].float()
            / float(self.cfg.terrain.num_cols)
            + 0.001
        )
        ascent = (
            (terrain_choice >= stair_start)
            & (terrain_choice < ascent_end)
        )
        descent = (
            (terrain_choice >= ascent_end)
            & (terrain_choice < descent_end)
        )
        return ascent, descent

    def _limit_mixed_commands(self, env_ids):
        """Project mixed commands into the configured normalized command ball."""
        if len(env_ids) == 0:
            return
        final_ranges = class_to_dict(self.cfg.commands.final_ranges)
        axis_limits = torch.tensor(
            [
                max(abs(final_ranges["lin_vel_x"][0]), final_ranges["lin_vel_x"][1]),
                max(abs(final_ranges["lin_vel_y"][0]), final_ranges["lin_vel_y"][1]),
                max(abs(final_ranges["ang_vel_yaw"][0]), final_ranges["ang_vel_yaw"][1]),
            ],
            dtype=self.commands.dtype,
            device=self.device,
        ).clamp(min=1e-6)
        normalized_norm = torch.norm(self.commands[env_ids, :3] / axis_limits, dim=1)
        limit = float(self.cfg.commands.mixed_command_normalized_limit)
        scale = torch.clamp(limit / normalized_norm.clamp(min=1e-6), max=1.0)
        self.commands[env_ids, :3] *= scale.unsqueeze(1)

    def _set_command_resample_steps(
        self,
        env_ids,
        selected_commands=None,
        duration_overrides=None,
    ):
        """Set per-environment command hold times after sampling."""
        if len(env_ids) == 0:
            return
        if selected_commands is None:
            selected_commands = self.commands[env_ids]
        durations = torch.full(
            (len(env_ids),),
            float(self.cfg.commands.resampling_time),
            dtype=self.commands.dtype,
            device=self.device,
        )
        if getattr(self.cfg.commands, "adaptive_stair_resampling", False):
            deadzone = float(getattr(self.cfg.commands, "command_deadzone", 0.1))
            stair_mask = self._is_stair_terrain(env_ids)
            pure_x_mask = (
                stair_mask
                & (torch.abs(selected_commands[:, 0]) > deadzone)
                & (torch.abs(selected_commands[:, 1]) <= deadzone)
                & (torch.abs(selected_commands[:, 2]) <= deadzone)
            )
            target_distance = float(self.cfg.commands.stair_target_command_distance)
            stair_durations = target_distance / torch.abs(
                selected_commands[:, 0]
            ).clamp(min=deadzone)
            stair_durations = torch.clamp(
                stair_durations,
                min=float(self.cfg.commands.stair_resampling_time_min),
                max=float(self.cfg.commands.stair_resampling_time_max),
            )
            durations = torch.where(pure_x_mask, stair_durations, durations)
        if duration_overrides is not None:
            override_mask = torch.isfinite(duration_overrides)
            durations = torch.where(
                override_mask, duration_overrides, durations
            )
        self.command_resample_steps_remaining[env_ids] = torch.ceil(
            durations / self.dt
        ).long().clamp(min=1)

    def _sample_stair_forward_speeds(self, env_ids):
        """Sample opt-in stair magnitudes independently of global curriculum."""
        speed_ranges = getattr(self.cfg.commands, "stair_speed_ranges", None)
        probabilities = getattr(
            self.cfg.commands, "stair_speed_probabilities", None
        )
        if len(env_ids) == 0 or speed_ranges is None:
            return
        if probabilities is None or len(probabilities) != len(speed_ranges):
            raise ValueError(
                "stair_speed_probabilities must match stair_speed_ranges"
            )
        if any(
            len(speed_range) != 2
            or float(speed_range[0]) <= 0.0
            or float(speed_range[1]) < float(speed_range[0])
            for speed_range in speed_ranges
        ):
            raise ValueError("stair_speed_ranges must contain positive [min, max] pairs")
        probabilities_tensor = torch.tensor(
            probabilities, dtype=torch.float, device=self.device
        )
        if torch.any(probabilities_tensor < 0.0) or not torch.isclose(
            probabilities_tensor.sum(),
            torch.tensor(1.0, device=self.device),
            atol=1e-6,
        ):
            raise ValueError("stair_speed_probabilities must be nonnegative and sum to one")
        unlock_steps = getattr(
            self.cfg.commands, "stair_speed_bin_unlock_steps", None
        )
        if unlock_steps is not None:
            if len(unlock_steps) != len(speed_ranges):
                raise ValueError(
                    "stair_speed_bin_unlock_steps must match stair_speed_ranges"
                )
            unlocked = torch.tensor(
                [
                    self.common_step_counter >= int(unlock_step)
                    for unlock_step in unlock_steps
                ],
                dtype=torch.float,
                device=self.device,
            )
            probabilities_tensor = probabilities_tensor * unlocked
            probability_sum = probabilities_tensor.sum()
            if probability_sum <= 0.0:
                raise ValueError(
                    "at least one stair speed bin must be unlocked at step zero"
                )
            probabilities_tensor = probabilities_tensor / probability_sum
        bins = torch.multinomial(
            probabilities_tensor, len(env_ids), replacement=True
        )
        lows = torch.tensor(
            [float(value[0]) for value in speed_ranges],
            dtype=self.commands.dtype,
            device=self.device,
        ).index_select(0, bins)
        highs = torch.tensor(
            [float(value[1]) for value in speed_ranges],
            dtype=self.commands.dtype,
            device=self.device,
        ).index_select(0, bins)
        magnitudes = lows + torch.rand(len(env_ids), device=self.device) * (
            highs - lows
        )
        backward_fraction = float(
            getattr(self.cfg.commands, "stair_backward_fraction", 0.0)
        )
        signs = torch.where(
            torch.rand(len(env_ids), device=self.device) < backward_fraction,
            -torch.ones(len(env_ids), device=self.device),
            torch.ones(len(env_ids), device=self.device),
        )
        self.commands[env_ids, 0] = magnitudes * signs
        self.commands[env_ids, 1:3] = 0.0

    def _apply_stair_pause_resume_sequence(self, env_ids):
        """Turn selected positive stair traversals into move-pause-resume trials.

        Phase 0 is ordinary sampling, phase 1 emits a zero command, and phase
        2 restores the saved positive command.  The optional command ramp then
        exposes the policy to the same stop/start transient used on hardware.
        """
        overrides = torch.full(
            (len(env_ids),),
            float("nan"),
            dtype=self.commands.dtype,
            device=self.device,
        )
        probability = float(
            getattr(self.cfg.commands, "stair_pause_resume_probability", 0.0)
        )
        probability_start = float(
            getattr(
                self.cfg.commands,
                "stair_pause_resume_probability_start",
                probability,
            )
        )
        probability_final = float(
            getattr(
                self.cfg.commands,
                "stair_pause_resume_probability_final",
                probability,
            )
        )
        curriculum_start = max(
            int(
                getattr(
                    self.cfg.commands,
                    "stair_pause_resume_curriculum_start_steps",
                    0,
                )
            ),
            0,
        )
        curriculum_steps = max(
            int(
                getattr(
                    self.cfg.commands,
                    "stair_pause_resume_curriculum_steps",
                    0,
                )
            ),
            0,
        )
        if curriculum_steps > 0:
            progress = np.clip(
                (self.common_step_counter - curriculum_start)
                / float(curriculum_steps),
                0.0,
                1.0,
            )
            probability = probability_start + float(progress) * (
                probability_final - probability_start
            )
        if not (
            0.0 <= probability_start <= 1.0
            and 0.0 <= probability_final <= 1.0
            and 0.0 <= probability <= 1.0
        ):
            raise ValueError(
                "stair pause/resume probabilities must be in [0, 1]"
            )
        if len(env_ids) == 0 or probability <= 0.0:
            return overrides

        phase = self.stair_pause_phase[env_ids]
        emit_pause = phase == 1
        emit_resume = phase == 2

        if emit_pause.any():
            pause_ids = env_ids[emit_pause]
            self.commands[pause_ids] = 0.0
            self.stair_pause_trigger_x[pause_ids] = float("nan")
            pause_range = getattr(
                self.cfg.commands, "stair_pause_duration_range_s", (0.5, 2.0)
            )
            if len(pause_range) != 2 or not (
                0.0 < float(pause_range[0]) <= float(pause_range[1])
            ):
                raise ValueError(
                    "stair_pause_duration_range_s must be a positive [min, max]"
                )
            pause_durations = torch_rand_float(
                float(pause_range[0]),
                float(pause_range[1]),
                (len(pause_ids), 1),
                device=self.device,
            ).squeeze(1)
            overrides[emit_pause] = pause_durations
            self.stair_pause_phase[pause_ids] = 2

        if emit_resume.any():
            resume_ids = env_ids[emit_resume]
            self.commands[resume_ids] = 0.0
            self.commands[resume_ids, 0] = self.stair_resume_command_x[
                resume_ids
            ]
            self.stair_pause_phase[resume_ids] = 0
            restart_duration = float(
                getattr(
                    self.cfg.commands,
                    "stair_restart_context_duration_s",
                    1.0,
                )
            )
            self.stair_restart_steps_remaining[resume_ids] = int(
                max(1, round(restart_duration / self.dt))
            )

        normal = ~(emit_pause | emit_resume)
        normal_ids = env_ids[normal]
        if len(normal_ids) == 0:
            return overrides
        deadzone = float(getattr(self.cfg.commands, "command_deadzone", 0.05))
        stair = self._is_stair_terrain(normal_ids)
        if getattr(self.cfg.commands, "stair_pause_ascent_only", False):
            ascent, _ = self._stair_ascent_descent_masks(normal_ids)
            stair &= ascent
        command = self.commands[normal_ids]
        eligible = (
            stair
            & (command[:, 0] > deadzone)
            & (torch.abs(command[:, 1]) <= deadzone)
            & (torch.abs(command[:, 2]) <= deadzone)
        )
        selected = eligible & (
            torch.rand(len(normal_ids), device=self.device) < probability
        )
        if selected.any():
            selected_ids = normal_ids[selected]
            self.stair_resume_command_x[selected_ids] = self.commands[
                selected_ids, 0
            ]
            self.stair_pause_phase[selected_ids] = 1
            use_tread_trigger = bool(
                getattr(
                    self.cfg.commands,
                    "stair_pause_by_tread_index",
                    False,
                )
            )
            distance_range = getattr(
                self.cfg.commands,
                "stair_pre_pause_distance_range_m",
                (0.8, 1.8),
            )
            if len(distance_range) != 2 or not (
                0.0 < float(distance_range[0]) <= float(distance_range[1])
            ):
                raise ValueError(
                    "stair_pre_pause_distance_range_m must be a positive [min, max]"
                )
            distances = torch_rand_float(
                float(distance_range[0]),
                float(distance_range[1]),
                (len(selected_ids), 1),
                device=self.device,
            ).squeeze(1)
            durations = distances / torch.abs(
                self.commands[selected_ids, 0]
            ).clamp(min=deadzone)
            if use_tread_trigger:
                levels = self.terrain_levels[selected_ids]
                types = self.terrain_types[selected_ids]
                step_width = self.terrain_stair_step_width[levels, types]
                platform_half = self.terrain_stair_platform_half_extent[
                    levels, types
                ]
                num_steps = self.terrain_stair_num_steps[levels, types]
                region_ranges = getattr(
                    self.cfg.commands,
                    "stair_pause_tread_fraction_ranges",
                    ((0.15, 0.35), (0.40, 0.65), (0.70, 0.90)),
                )
                region_probabilities = getattr(
                    self.cfg.commands,
                    "stair_pause_tread_region_probabilities",
                    (0.25, 0.50, 0.25),
                )
                if (
                    len(region_ranges) != len(region_probabilities)
                    or any(len(value) != 2 for value in region_ranges)
                ):
                    raise ValueError(
                        "stair pause tread regions/probabilities do not match"
                    )
                region_weights = torch.tensor(
                    region_probabilities,
                    dtype=self.commands.dtype,
                    device=self.device,
                )
                if torch.any(region_weights < 0.0) or not torch.isclose(
                    region_weights.sum(),
                    torch.tensor(1.0, device=self.device),
                    atol=1e-6,
                ):
                    raise ValueError(
                        "stair pause tread region probabilities must sum to one"
                    )
                region_ids = torch.multinomial(
                    region_weights, len(selected_ids), replacement=True
                )
                fraction_lows = torch.tensor(
                    [float(value[0]) for value in region_ranges],
                    dtype=self.commands.dtype,
                    device=self.device,
                ).index_select(0, region_ids)
                fraction_highs = torch.tensor(
                    [float(value[1]) for value in region_ranges],
                    dtype=self.commands.dtype,
                    device=self.device,
                ).index_select(0, region_ids)
                fractions = fraction_lows + torch.rand(
                    len(selected_ids), device=self.device
                ) * (fraction_highs - fraction_lows)
                target_index = torch.floor(
                    fractions * num_steps.float().clamp(min=1.0)
                ).long()
                current_local_x = (
                    self.root_states[selected_ids, 0]
                    - self.env_origins[selected_ids, 0]
                )
                current_index = torch.floor(
                    (current_local_x - platform_half)
                    / step_width.clamp(min=1e-6)
                ).long()
                target_index = torch.maximum(target_index, current_index + 1)
                target_index = torch.minimum(
                    target_index,
                    torch.clamp(num_steps - 1, min=0),
                )
                target_local_x = platform_half + (
                    target_index.float() + 0.5
                ) * step_width
                self.stair_pause_trigger_x[selected_ids] = (
                    self.env_origins[selected_ids, 0] + target_local_x
                )
                # Keep a generous timeout in case progress stalls before the
                # selected tread.  Contact/progress rewards still decide the
                # resulting episode quality.
                distances = torch.clamp(
                    target_local_x - current_local_x,
                    min=float(distance_range[0]),
                )
                durations = 1.75 * distances / torch.abs(
                    self.commands[selected_ids, 0]
                ).clamp(min=deadzone)
            normal_indices = normal.nonzero(as_tuple=False).flatten()[selected]
            overrides[normal_indices] = durations
        return overrides

    def _sample_structured_command_axis(
        self,
        env_ids,
        command_index,
        command_range_name,
        low_speed_range,
        negative_fraction,
        low_speed_probability,
    ):
        """Sample balanced signed magnitudes with an explicit low-speed quota."""
        if len(env_ids) == 0:
            return
        if not 0.0 <= negative_fraction <= 1.0:
            raise ValueError("negative_fraction must be in [0, 1]")

        command_range = self.command_ranges[command_range_name]
        if command_range[0] >= 0.0 or command_range[1] <= 0.0:
            raise ValueError(
                f"{command_range_name} must span zero for signed structured sampling"
            )

        max_magnitude = min(abs(command_range[0]), command_range[1])
        low_min = min(max(float(low_speed_range[0]), 0.0), max_magnitude)
        low_max = min(max(float(low_speed_range[1]), low_min), max_magnitude)

        sample_count = len(env_ids)
        low_speed_mask = (
            torch.rand(sample_count, device=self.device) < low_speed_probability
        )
        low_magnitudes = torch_rand_float(
            low_min, low_max, (sample_count, 1), device=self.device
        ).squeeze(1)
        high_magnitudes = torch_rand_float(
            low_max, max_magnitude, (sample_count, 1), device=self.device
        ).squeeze(1)
        magnitudes = torch.where(
            low_speed_mask, low_magnitudes, high_magnitudes
        )

        signs = torch.where(
            torch.rand(sample_count, device=self.device) < negative_fraction,
            -torch.ones(sample_count, device=self.device),
            torch.ones(sample_count, device=self.device),
        )
        self.commands[env_ids, command_index] = magnitudes * signs

    def _resample_pd_gains(self, env_ids):
        """Resample per-env PD gain factors for the given env ids."""
        if len(env_ids) == 0:
            return
        if getattr(self.cfg.domain_rand, 'randomize_Kp_factor', False):
            kp_range = self.cfg.domain_rand.Kp_factor_range
            factors = torch_rand_float(kp_range[0], kp_range[1], (len(env_ids), self.num_actions), device=self.device)
            self.p_gains[env_ids] = self.p_gains_nominal.unsqueeze(0) * factors
            if hasattr(self, 'dr_kp_factor'):
                self.dr_kp_factor[env_ids] = factors
        else:
            self.p_gains[env_ids] = self.p_gains_nominal.unsqueeze(0)
            if hasattr(self, 'dr_kp_factor'):
                self.dr_kp_factor[env_ids] = 1.0

        if getattr(self.cfg.domain_rand, 'randomize_Kd_factor', False):
            kd_range = self.cfg.domain_rand.Kd_factor_range
            factors = torch_rand_float(kd_range[0], kd_range[1], (len(env_ids), self.num_actions), device=self.device)
            self.d_gains[env_ids] = self.d_gains_nominal.unsqueeze(0) * factors
            if hasattr(self, 'dr_kd_factor'):
                self.dr_kd_factor[env_ids] = factors
        else:
            self.d_gains[env_ids] = self.d_gains_nominal.unsqueeze(0)
            if hasattr(self, 'dr_kd_factor'):
                self.dr_kd_factor[env_ids] = 1.0

        if getattr(self.cfg.domain_rand, 'randomize_motor_strength', False):
            ms_range = self.cfg.domain_rand.motor_strength_range
            factors = torch_rand_float(ms_range[0], ms_range[1], (len(env_ids), self.num_actions), device=self.device)
            self.motor_strength[env_ids] = factors
            self.dr_motor_strength[env_ids] = factors
        else:
            self.motor_strength[env_ids] = 1.0
            self.dr_motor_strength[env_ids] = 1.0

        if getattr(self.cfg.domain_rand, 'randomize_motor_zero_offset', False):
            zo_range = self.cfg.domain_rand.motor_zero_offset_range
            self.motor_zero_offsets[env_ids] = torch_rand_float(
                zo_range[0], zo_range[1], (len(env_ids), self.num_actions), device=self.device)
        else:
            self.motor_zero_offsets[env_ids] = 0.0

    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        #pd controller
        actions_scaled = actions * self.action_scales
        control_type = self.cfg.control.control_type
        if control_type=="P":
            torques = self.p_gains*(actions_scaled + self.default_dof_pos + self.motor_zero_offsets - self.dof_pos) - self.d_gains*self.dof_vel
        elif control_type=="V":
            torques = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")

        torques = torques * self.motor_strength
        torques = torch.clip(torques, -self.torque_limits, self.torque_limits)
        return torques

    def _prepare_stair_reset_context(self, env_ids):
        """Choose opt-in, collision-free intermediate-tread reset contexts."""
        self.mid_stair_spawn_mask[env_ids] = False
        self.stair_pause_phase[env_ids] = 0
        self.stair_resume_command_x[env_ids] = 0.0
        self.stair_pause_trigger_x[env_ids] = float("nan")
        self.stair_restart_steps_remaining[env_ids] = 0
        if not getattr(self.cfg.terrain, "mid_stair_spawn_enabled", False):
            return
        if not getattr(self, "custom_origins", False):
            return
        start_probability = float(
            getattr(self.cfg.terrain, "mid_stair_spawn_probability_start", 0.0)
        )
        final_probability = float(
            getattr(
                self.cfg.terrain,
                "mid_stair_spawn_probability_final",
                start_probability,
            )
        )
        curriculum_steps = int(
            getattr(self.cfg.terrain, "mid_stair_spawn_curriculum_steps", 0)
        )
        curriculum_start = int(
            getattr(
                self.cfg.terrain,
                "mid_stair_spawn_curriculum_start_steps",
                0,
            )
        )
        if not (
            0.0 <= start_probability <= 1.0
            and 0.0 <= final_probability <= 1.0
            and curriculum_steps >= 0
            and curriculum_start >= 0
        ):
            raise ValueError("invalid mid-stair spawn probability curriculum")
        progress = (
            1.0
            if curriculum_steps == 0
            else float(
                np.clip(
                    (self.common_step_counter - curriculum_start)
                    / float(curriculum_steps),
                    0.0,
                    1.0,
                )
            )
        )
        probability = start_probability + progress * (
            final_probability - start_probability
        )
        stair = self._is_stair_terrain(env_ids)
        selected = stair & (
            torch.rand(len(env_ids), device=self.device) < probability
        )
        selected_ids = env_ids[selected]
        self.mid_stair_spawn_mask[selected_ids] = True
        if len(selected_ids) == 0:
            return

        # A mid-stair reset first emits a zero command, then restores a
        # positive command sampled from the same 0.3--0.8 m/s stair bins.
        self.stair_pause_phase[selected_ids] = 1
        self.stair_resume_command_x[selected_ids] = self._sample_stair_speed_values(
            len(selected_ids)
        )

    def _sample_stair_speed_values(self, count):
        """Return positive values from the configured stratified stair bins."""
        if count == 0:
            return torch.empty(0, device=self.device)
        speed_ranges = getattr(
            self.cfg.commands, "stair_speed_ranges", ((0.3, 0.8),)
        )
        probabilities = getattr(
            self.cfg.commands,
            "stair_speed_probabilities",
            (1.0,),
        )
        if len(speed_ranges) != len(probabilities):
            raise ValueError(
                "stair_speed_probabilities must match stair_speed_ranges"
            )
        weights = torch.tensor(
            probabilities, dtype=torch.float, device=self.device
        )
        if torch.any(weights < 0.0) or not torch.isclose(
            weights.sum(), torch.tensor(1.0, device=self.device), atol=1e-6
        ):
            raise ValueError("stair speed probabilities must sum to one")
        bins = torch.multinomial(weights, count, replacement=True)
        lows = torch.tensor(
            [float(value[0]) for value in speed_ranges],
            dtype=torch.float,
            device=self.device,
        ).index_select(0, bins)
        highs = torch.tensor(
            [float(value[1]) for value in speed_ranges],
            dtype=torch.float,
            device=self.device,
        ).index_select(0, bins)
        return lows + torch.rand(count, device=self.device) * (highs - lows)

    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.

        mid_ids = env_ids[self.mid_stair_spawn_mask[env_ids]]
        if len(mid_ids) > 0:
            dof_scale_range = getattr(
                self.cfg.terrain,
                "mid_stair_spawn_dof_scale_range",
                (0.90, 1.10),
            )
            if len(dof_scale_range) != 2 or not (
                0.0 < float(dof_scale_range[0]) <= float(dof_scale_range[1])
            ):
                raise ValueError(
                    "mid_stair_spawn_dof_scale_range must be positive [min, max]"
                )
            self.dof_pos[mid_ids] = self.default_dof_pos * torch_rand_float(
                float(dof_scale_range[0]),
                float(dof_scale_range[1]),
                (len(mid_ids), self.num_dof),
                device=self.device,
            )

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            spawn_xy_range = getattr(self.cfg.terrain, "spawn_xy_range_m", 1.0)
            if isinstance(spawn_xy_range, (int, float)):
                spawn_xy_range = [float(spawn_xy_range), float(spawn_xy_range)]
            if len(spawn_xy_range) != 2 or any(
                float(value) < 0.0 for value in spawn_xy_range
            ):
                raise ValueError(
                    "terrain.spawn_xy_range_m must be nonnegative scalar or [x, y]"
                )
            xy_scale = torch.tensor(
                spawn_xy_range,
                dtype=self.root_states.dtype,
                device=self.device,
            )
            self.root_states[env_ids, :2] += torch_rand_float(
                -1.0, 1.0, (len(env_ids), 2), device=self.device
            ) * xy_scale
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        if getattr(self.cfg.domain_rand, "randomize_base_yaw", False):
            yaw_range = getattr(
                self.cfg.domain_rand, "base_yaw_range", [-0.0, 0.0]
            )
            yaw = torch_rand_float(
                float(yaw_range[0]),
                float(yaw_range[1]),
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
            zeros = torch.zeros_like(yaw)
            yaw_quaternion = quat_from_euler_xyz(zeros, zeros, yaw)
            self.root_states[env_ids, 3:7] = quat_mul(
                yaw_quaternion, self.root_states[env_ids, 3:7]
            )
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel

        mid_ids = env_ids[self.mid_stair_spawn_mask[env_ids]]
        if len(mid_ids) > 0:
            levels = self.terrain_levels[mid_ids]
            types = self.terrain_types[mid_ids]
            step_width = self.terrain_stair_step_width[levels, types]
            platform_half = self.terrain_stair_platform_half_extent[
                levels, types
            ]
            num_steps = self.terrain_stair_num_steps[levels, types]
            exclusion = int(
                getattr(self.cfg.terrain, "mid_stair_spawn_end_exclusion", 1)
            )
            minimum_index = torch.full_like(num_steps, exclusion)
            maximum_index = torch.clamp(
                num_steps - exclusion - 1, min=exclusion
            )
            random_fraction = torch.rand(len(mid_ids), device=self.device)
            tread_index = minimum_index + torch.floor(
                random_fraction
                * (maximum_index - minimum_index + 1).float()
            ).long()
            local_x = platform_half + (
                tread_index.float() + 0.5
            ) * step_width
            lateral_range = float(
                getattr(self.cfg.terrain, "mid_stair_spawn_lateral_range", 0.20)
            )
            local_y = torch_rand_float(
                -lateral_range,
                lateral_range,
                (len(mid_ids), 1),
                device=self.device,
            ).squeeze(1)
            self.root_states[mid_ids, 0] = self.env_origins[mid_ids, 0] + local_x
            self.root_states[mid_ids, 1] = self.env_origins[mid_ids, 1] + local_y
            sample_points = self.root_states[mid_ids, :3].unsqueeze(1)
            terrain_z = self._get_heights_at_world_points(sample_points).squeeze(1)
            self.root_states[mid_ids, 2] = (
                terrain_z + float(self.cfg.init_state.pos[2])
            )
            velocity_range = float(
                getattr(self.cfg.terrain, "mid_stair_spawn_velocity_range", 0.05)
            )
            self.root_states[mid_ids, 7:13] = torch_rand_float(
                -velocity_range,
                velocity_range,
                (len(mid_ids), 6),
                device=self.device,
            )
        self._prepare_root_state_reset(env_ids)
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _prepare_root_state_reset(self, env_ids):
        """Optional task hook. Mutate root states before the single GPU commit."""
        pass

    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity.
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device) # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _accumulate_curriculum_metrics(self):
        """Accumulate command-aligned progress and pure-axis tracking scores."""
        if (
            self.cfg.terrain.curriculum
            and getattr(self.cfg.terrain, "command_aligned_curriculum", False)
        ):
            command_xy = self._nominal_commands()[:, :2]
            command_speed = torch.norm(command_xy, dim=1)
            active = command_speed > float(
                getattr(self.cfg.commands, "command_deadzone", 0.1)
            )
            command_direction = command_xy / command_speed.clamp(min=1e-6).unsqueeze(1)
            aligned_speed = torch.sum(self.base_lin_vel[:, :2] * command_direction, dim=1)
            self.terrain_expected_distance += command_speed * active.float() * self.dt
            self.terrain_directed_distance += (
                torch.clamp(aligned_speed, min=0.0) * active.float() * self.dt
            )

        if not (
            self.cfg.commands.curriculum
            and getattr(self.cfg.commands, "axis_specific_curriculum", False)
        ):
            return

        deadzone = float(getattr(self.cfg.commands, "command_deadzone", 0.1))
        nominal_commands = self._nominal_commands()
        abs_commands = torch.abs(nominal_commands[:, :3])
        pure_x = (
            (abs_commands[:, 0] > deadzone)
            & (abs_commands[:, 1] <= deadzone)
            & (abs_commands[:, 2] <= deadzone)
        )
        pure_y = (
            (abs_commands[:, 1] > deadzone)
            & (abs_commands[:, 0] <= deadzone)
            & (abs_commands[:, 2] <= deadzone)
        )
        pure_yaw = (
            (abs_commands[:, 2] > deadzone)
            & (abs_commands[:, 0] <= deadzone)
            & (abs_commands[:, 1] <= deadzone)
        )
        sigma = float(self.cfg.rewards.tracking_sigma)
        axis_scores = torch.stack(
            (
                torch.exp(-torch.square(nominal_commands[:, 0] - self.base_lin_vel[:, 0]) / sigma),
                torch.exp(-torch.square(nominal_commands[:, 1] - self.base_lin_vel[:, 1]) / sigma),
                torch.exp(-torch.square(nominal_commands[:, 2] - self.base_ang_vel[:, 2]) / sigma),
            ),
            dim=1,
        )
        pure_axis_masks = torch.stack((pure_x, pure_y, pure_yaw), dim=1).float()
        self.command_axis_score_sums += axis_scores * pure_axis_masks
        self.command_axis_score_counts += pure_axis_masks

    def _update_axis_command_curriculum(self, env_ids):
        """Aggregate completed pure-axis samples and expand axes independently."""
        self._command_curriculum_axis_score_sums += torch.sum(
            self.command_axis_score_sums[env_ids], dim=0
        )
        self._command_curriculum_axis_score_counts += torch.sum(
            self.command_axis_score_counts[env_ids], dim=0
        )
        curriculum_due = (
            self.common_step_counter - self._last_command_curriculum_step
            >= self.max_episode_length
        )
        min_samples = float(
            getattr(self.cfg.commands, "curriculum_min_axis_samples", 1)
        )
        enough_samples = torch.all(
            self._command_curriculum_axis_score_counts >= min_samples
        )
        if not curriculum_due or not bool(enough_samples):
            return

        axis_scores = (
            self._command_curriculum_axis_score_sums
            / self._command_curriculum_axis_score_counts.clamp(min=1.0)
        )
        self._last_command_curriculum_scores.copy_(axis_scores)
        self.update_command_curriculum(env_ids, axis_scores=axis_scores)
        self._command_curriculum_axis_score_sums.zero_()
        self._command_curriculum_axis_score_counts.zero_()
        self._last_command_curriculum_step = self.common_step_counter

    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        if not getattr(self.cfg.terrain, "command_aligned_curriculum", False):
            distance = torch.norm(
                self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1
            )
            move_up = distance > self.terrain.env_length / 2
            move_down = (
                distance
                < torch.norm(self.commands[env_ids, :2], dim=1)
                * self.max_episode_length_s
                * 0.5
            ) & ~move_up
            self.terrain_levels[env_ids] += move_up.long() - move_down.long()
            self.terrain_levels[env_ids] = self._wrap_solved_terrain_levels(
                env_ids
            )
            self._apply_stair_level_replay(env_ids)
            self.env_origins[env_ids] = self.terrain_origins[
                self.terrain_levels[env_ids], self.terrain_types[env_ids]
            ]
            return
        expected_distance = self.terrain_expected_distance[env_ids]
        progress_ratio = (
            self.terrain_directed_distance[env_ids]
            / expected_distance.clamp(min=1e-6)
        )
        min_expected_distance = float(
            getattr(self.cfg.terrain, "curriculum_min_expected_distance", 2.0)
        )
        move_up_ratio = float(
            getattr(self.cfg.terrain, "curriculum_move_up_progress", 0.75)
        )
        move_down_ratio = float(
            getattr(self.cfg.terrain, "curriculum_move_down_progress", 0.50)
        )
        # Stair traversal is substantially harder than command following on
        # slopes.  An opt-in threshold lets a fresh blind stair policy keep
        # making curriculum progress without weakening every terrain type.
        stair_mask = self._is_stair_terrain(env_ids)
        stair_move_up_ratio = float(
            getattr(
                self.cfg.terrain,
                "stair_curriculum_move_up_progress",
                move_up_ratio,
            )
        )
        stair_move_down_ratio = float(
            getattr(
                self.cfg.terrain,
                "stair_curriculum_move_down_progress",
                move_down_ratio,
            )
        )
        move_up_threshold = torch.where(
            stair_mask,
            torch.full_like(progress_ratio, stair_move_up_ratio),
            torch.full_like(progress_ratio, move_up_ratio),
        )
        move_down_threshold = torch.where(
            stair_mask,
            torch.full_like(progress_ratio, stair_move_down_ratio),
            torch.full_like(progress_ratio, move_down_ratio),
        )
        eligible = expected_distance >= min_expected_distance
        physical_failure = (
            self.reset_buf[env_ids]
            & ~self.time_out_buf[env_ids]
            & (self.episode_length_buf[env_ids] > 0)
        )
        move_up = (
            eligible
            & (progress_ratio >= move_up_threshold)
            & ~physical_failure
        )
        # V4: finishing a flight is the task itself, so it promotes directly
        # rather than having to also satisfy the command-distance ratio, which
        # a short completed episode often cannot.
        if getattr(
            self.cfg.terrain, "stair_course_completion_promotes", False
        ):
            move_up |= (
                self.stair_course_complete_buf[env_ids] & ~physical_failure
            )
        move_down = (
            physical_failure
            | (eligible & (progress_ratio < move_down_threshold))
        ) & ~move_up
        if getattr(
            self.cfg.terrain, "stair_curriculum_completion_gated", False
        ):
            # V7: on stair tiles the flight itself is the task.  Promote only
            # when it was finished, and never demote for anything that
            # happened afterwards (walking into the neighbouring pyramid).
            # Body-frame directed distance alone can be earned by circling.
            latched = self.stair_course_latched[env_ids]
            move_up = torch.where(stair_mask, latched, move_up)
            move_down = torch.where(
                stair_mask,
                ~latched & (
                    physical_failure
                    | (eligible & (progress_ratio < move_down_threshold))
                ),
                move_down,
            )
        self.terrain_levels[env_ids] += move_up.long() - move_down.long()
        self.terrain_levels[env_ids] = self._wrap_solved_terrain_levels(env_ids)
        self._apply_stair_level_replay(env_ids)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]

    def _wrap_solved_terrain_levels(self, env_ids):
        """Wrap solved top rows while optionally retaining hard stair rows."""
        levels = self.terrain_levels[env_ids]
        overflow = levels >= self.max_terrain_level
        random_levels = torch.randint(
            0,
            self.max_terrain_level,
            (len(env_ids),),
            device=self.device,
            dtype=levels.dtype,
        )
        stair_min_level = int(
            getattr(self.cfg.terrain, "stair_solved_max_level_min", 0)
        )
        if not 0 <= stair_min_level < self.max_terrain_level:
            raise ValueError(
                "terrain.stair_solved_max_level_min must be in "
                "[0, num_rows)"
            )
        if stair_min_level > 0 and hasattr(self, "terrain_stair_mask"):
            # Terrain type is column-fixed, so row zero safely identifies a
            # stair column even when the just-incremented level equals
            # max_terrain_level and cannot index the metadata tensor.
            stair_type = self.terrain_stair_mask[
                0, self.terrain_types[env_ids]
            ]
            hard_stair_levels = torch.randint(
                stair_min_level,
                self.max_terrain_level,
                (len(env_ids),),
                device=self.device,
                dtype=levels.dtype,
            )
            random_levels = torch.where(
                stair_type, hard_stair_levels, random_levels
            )
        return torch.where(
            overflow,
            random_levels,
            torch.clamp(levels, min=0, max=self.max_terrain_level - 1),
        )

    def _apply_stair_level_replay(self, env_ids):
        """Replay randomized stair difficulties alongside the main curriculum.

        This opt-in V4 mechanism changes only the training tile selected at an
        episode reset.  It neither enters actor observations nor changes the
        procedural mesh.  Most resets retain the ordinary game-inspired
        curriculum; a configurable fraction revisits a sampled terrain row.
        Fresh tasks may gradually expand both replay probability and the
        highest replayed row so 25 cm steps are introduced deliberately.
        """
        probability = float(
            getattr(self.cfg.terrain, "stair_level_replay_probability", 0.0)
        )
        probability_start = float(
            getattr(
                self.cfg.terrain,
                "stair_level_replay_probability_start",
                probability,
            )
        )
        probability_final = float(
            getattr(
                self.cfg.terrain,
                "stair_level_replay_probability_final",
                probability,
            )
        )
        probability_steps = max(
            int(
                getattr(
                    self.cfg.terrain,
                    "stair_level_replay_probability_curriculum_steps",
                    0,
                )
            ),
            0,
        )
        if probability_steps > 0:
            probability_start_step = max(
                int(
                    getattr(
                        self.cfg.terrain,
                        "stair_level_replay_probability_start_step",
                        0,
                    )
                ),
                0,
            )
            probability_progress = np.clip(
                (self.common_step_counter - probability_start_step)
                / float(probability_steps),
                0.0,
                1.0,
            )
            probability = probability_start + float(probability_progress) * (
                probability_final - probability_start
            )
        else:
            probability = probability_final
        if probability <= 0.0 or len(env_ids) == 0:
            return
        if probability > 1.0:
            raise ValueError(
                "terrain.stair_level_replay_probability must be in [0, 1]"
            )
        if not hasattr(self, "terrain_stair_mask"):
            return

        levels = self.terrain_levels[env_ids]
        types = self.terrain_types[env_ids]
        eligible = self.terrain_stair_mask[levels, types]
        if getattr(self.cfg.terrain, "stair_level_replay_ascent_only", True):
            eligible &= self.terrain_stair_step_height[levels, types] < 0.0
        replay = eligible & (
            torch.rand(len(env_ids), device=self.device) < probability
        )
        if torch.any(replay):
            replay_max_start = int(
                getattr(
                    self.cfg.terrain,
                    "stair_level_replay_max_level_start",
                    self.max_terrain_level - 1,
                )
            )
            replay_max_final = int(
                getattr(
                    self.cfg.terrain,
                    "stair_level_replay_max_level_final",
                    self.max_terrain_level - 1,
                )
            )
            replay_level_steps = max(
                int(
                    getattr(
                        self.cfg.terrain,
                        "stair_level_replay_max_level_curriculum_steps",
                        0,
                    )
                ),
                0,
            )
            if replay_level_steps > 0:
                replay_level_start_step = max(
                    int(
                        getattr(
                            self.cfg.terrain,
                            "stair_level_replay_max_level_start_step",
                            0,
                        )
                    ),
                    0,
                )
                replay_level_progress = np.clip(
                    (self.common_step_counter - replay_level_start_step)
                    / float(replay_level_steps),
                    0.0,
                    1.0,
                )
                replay_max_level = int(
                    math.floor(
                        replay_max_start
                        + float(replay_level_progress)
                        * (replay_max_final - replay_max_start)
                    )
                )
            else:
                replay_max_level = replay_max_final
            replay_max_level = int(
                np.clip(replay_max_level, 0, self.max_terrain_level - 1)
            )
            # V3 can progressively bias replay toward the upper stair rows.
            # Without a lower bound, even a high replay probability still
            # spends most resets revisiting easy/intermediate stairs.
            replay_min_start = int(
                getattr(
                    self.cfg.terrain,
                    "stair_level_replay_min_level_start",
                    getattr(
                        self.cfg.terrain,
                        "stair_level_replay_min_level",
                        0,
                    ),
                )
            )
            replay_min_final = int(
                getattr(
                    self.cfg.terrain,
                    "stair_level_replay_min_level_final",
                    replay_min_start,
                )
            )
            replay_min_steps = max(
                int(
                    getattr(
                        self.cfg.terrain,
                        "stair_level_replay_min_level_curriculum_steps",
                        0,
                    )
                ),
                0,
            )
            if replay_min_steps > 0:
                replay_min_start_step = max(
                    int(
                        getattr(
                            self.cfg.terrain,
                            "stair_level_replay_min_level_start_step",
                            0,
                        )
                    ),
                    0,
                )
                replay_min_progress = np.clip(
                    (self.common_step_counter - replay_min_start_step)
                    / float(replay_min_steps),
                    0.0,
                    1.0,
                )
                replay_min_level = int(
                    math.floor(
                        replay_min_start
                        + float(replay_min_progress)
                        * (replay_min_final - replay_min_start)
                    )
                )
            else:
                replay_min_level = replay_min_final
            replay_min_level = int(
                np.clip(replay_min_level, 0, replay_max_level)
            )
            random_levels = torch.randint(
                replay_min_level,
                replay_max_level + 1,
                (len(env_ids),),
                device=self.device,
                dtype=self.terrain_levels.dtype,
            )
            self.terrain_levels[env_ids] = torch.where(
                replay, random_levels, self.terrain_levels[env_ids]
            )

    def update_command_curriculum(
        self, env_ids, lin_score=None, ang_score=None, axis_scores=None
    ):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        if (
            getattr(self.cfg.commands, "omnidirectional_curriculum", False)
            and getattr(self.cfg.commands, "axis_specific_curriculum", False)
            and axis_scores is not None
        ):
            final_ranges = class_to_dict(self.cfg.commands.final_ranges)
            steps = self.cfg.commands.curriculum_steps
            thresholds = getattr(
                self.cfg.commands,
                "curriculum_thresholds",
                {
                    key: float(self.cfg.commands.curriculum_threshold)
                    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
                },
            )
            required_windows = int(
                getattr(self.cfg.commands, "curriculum_success_windows", 1)
            )
            expanded = False
            for axis_index, key in enumerate(
                ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
            ):
                if float(axis_scores[axis_index]) > float(thresholds[key]):
                    self._command_curriculum_success_windows[axis_index] += 1
                else:
                    self._command_curriculum_success_windows[axis_index] = 0
                if self._command_curriculum_success_windows[axis_index] < required_windows:
                    continue
                step = float(steps[key])
                old_range = tuple(self.command_ranges[key])
                self.command_ranges[key][0] = max(
                    self.command_ranges[key][0] - step,
                    final_ranges[key][0],
                )
                self.command_ranges[key][1] = min(
                    self.command_ranges[key][1] + step,
                    final_ranges[key][1],
                )
                expanded |= tuple(self.command_ranges[key]) != old_range
                self._command_curriculum_success_windows[axis_index] = 0
            return expanded

        if lin_score is None:
            lin_score = (
                torch.mean(self.episode_sums["tracking_lin_vel"][env_ids])
                / self.max_episode_length
                / self.reward_scales["tracking_lin_vel"]
            )

        if getattr(self.cfg.commands, "omnidirectional_curriculum", False):
            threshold = float(self.cfg.commands.curriculum_threshold)
            final_ranges = class_to_dict(self.cfg.commands.final_ranges)
            steps = self.cfg.commands.curriculum_steps
            expanded = False

            if lin_score > threshold:
                for key in ("lin_vel_x", "lin_vel_y"):
                    step = float(steps[key])
                    old_range = tuple(self.command_ranges[key])
                    self.command_ranges[key][0] = max(
                        self.command_ranges[key][0] - step,
                        final_ranges[key][0],
                    )
                    self.command_ranges[key][1] = min(
                        self.command_ranges[key][1] + step,
                        final_ranges[key][1],
                    )
                    expanded |= tuple(self.command_ranges[key]) != old_range

            if ang_score is None:
                ang_score = (
                    torch.mean(self.episode_sums["tracking_ang_vel"][env_ids])
                    / self.max_episode_length
                    / self.reward_scales["tracking_ang_vel"]
                )
            if ang_score > threshold:
                key = "ang_vel_yaw"
                step = float(steps[key])
                old_range = tuple(self.command_ranges[key])
                self.command_ranges[key][0] = max(
                    self.command_ranges[key][0] - step,
                    final_ranges[key][0],
                )
                self.command_ranges[key][1] = min(
                    self.command_ranges[key][1] + step,
                    final_ranges[key][1],
                )
                expanded |= tuple(self.command_ranges[key]) != old_range
            return expanded

        # Original x-only curriculum for existing tasks.
        if lin_score > 0.8:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.5, 0., self.cfg.commands.max_curriculum)
        return False


    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """

        # IMPORTANT: noise vector must match SINGLE-FRAME actor obs dim (not stacked dim)
        default_num_single_obs = 3 + 3 + 3 + self.num_dof + self.num_dof + self.num_actions
        num_single_obs = int(getattr(self.cfg.env, "num_single_obs", default_num_single_obs))
        noise_vec = torch.zeros(num_single_obs, device=self.device)




        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level

        i = 0
        # ang vel (3)
        noise_vec[i:i+3] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        i += 3

        # projected gravity (3)
        noise_vec[i:i+3] = noise_scales.gravity * noise_level
        i += 3

        # commands (3) - no noise
        noise_vec[i:i+3] = 0.0
        i += 3

        # dof pos (num_dof)
        noise_vec[i:i+self.num_dof] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        i += self.num_dof

        # dof vel (num_dof)
        noise_vec[i:i+self.num_dof] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        i += self.num_dof

        # previous actions (num_actions) - no noise
        noise_vec[i:i+self.num_actions] = 0.0

        return noise_vec



    #----------------------------------------
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis
        self.rigid_state = gymtorch.wrap_tensor(rigid_body_state).view(self.num_envs, self.num_bodies, 13)

        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains_nominal = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains_nominal = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        dr_cfg = self.cfg.domain_rand
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.raw_actions = torch.zeros_like(self.actions)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_actions = torch.zeros_like(self.last_actions)
        self.low_base_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.stair_reverse_time = torch.zeros(
            self.num_envs,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.stair_stall_time = torch.zeros_like(self.stair_reverse_time)
        # V4: set on the step an opt-in stair course is traversed end to end.
        self.stair_course_complete_buf = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device,
            requires_grad=False,
        )
        # V7: stays True from the step a flight is finished until reset.
        self.stair_course_latched = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device,
            requires_grad=False,
        )
        self.stand_command_time = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self.raw_commands = torch.zeros_like(self.commands)
        self.command_targets = torch.zeros_like(self.commands)
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,) # TODO change this
        self.command_start_pos = torch.zeros(
            self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.command_start_heading = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.command_resample_steps_remaining = torch.ones(
            self.num_envs, dtype=torch.long, device=self.device, requires_grad=False
        )
        self.stair_pause_phase = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device, requires_grad=False
        )
        self.stair_resume_command_x = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.stair_pause_trigger_x = torch.full(
            (self.num_envs,),
            float("nan"),
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.stair_restart_steps_remaining = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
            requires_grad=False,
        )
        self.mid_stair_spawn_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device, requires_grad=False
        )
        self.last_feet_world_pos = self.rigid_state[
            :, self.feet_indices, :3
        ].clone()
        self.last_feet_position_valid = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device, requires_grad=False
        )
        # Previous-step velocity is training-only and lets V4 penalize the
        # velocity immediately before a PhysX contact impulse.  Using the
        # post-solver velocity makes the first-impact term nearly vanish.
        self.last_feet_world_velocity = self.rigid_state[
            :, self.feet_indices, 7:10
        ].clone()
        self.last_feet_velocity_valid = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
            requires_grad=False,
        )
        self.hard_stair_riser_contact_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device, requires_grad=False
        )
        num_feet = int(self.feet_indices.shape[0])
        self.stair_riser_contact_mask = torch.zeros(
            self.num_envs,
            num_feet,
            dtype=torch.bool,
            device=self.device,
            requires_grad=False,
        )
        self.stair_riser_new_contact_mask = torch.zeros_like(
            self.stair_riser_contact_mask
        )
        self.last_stair_tread_contacts = torch.zeros_like(
            self.stair_riser_contact_mask
        )
        # V6 distinguishes a brief impact from a foot that remains loaded
        # against the riser.  This training-only counter never enters the
        # actor observation or exported deployment model.
        self.stair_riser_contact_consecutive_steps = torch.zeros(
            self.num_envs,
            num_feet,
            dtype=torch.long,
            device=self.device,
            requires_grad=False,
        )
        # V7 one-step reward pulse for promptly unloading and lifting a foot
        # away from a riser.  Like force/contact rewards, this is training-only
        # state and is never appended to the deployable actor observation.
        self.stair_riser_contact_release_score = torch.zeros(
            self.num_envs,
            num_feet,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.stair_recovery_steps_remaining = torch.zeros(
            self.num_envs,
            num_feet,
            dtype=torch.long,
            device=self.device,
            requires_grad=False,
        )
        self.stair_surface_clearance_gain = torch.zeros(
            self.num_envs,
            num_feet,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.last_stair_surface_clearance = torch.zeros_like(
            self.stair_surface_clearance_gain
        )
        self.last_stair_surface_clearance_valid = torch.zeros_like(
            self.stair_riser_contact_mask
        )
        self.terrain_expected_distance = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.terrain_directed_distance = torch.zeros_like(self.terrain_expected_distance)
        self.command_axis_score_sums = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.command_axis_score_counts = torch.zeros_like(self.command_axis_score_sums)
        self._command_curriculum_axis_score_sums = torch.zeros(
            3, dtype=torch.float, device=self.device, requires_grad=False
        )
        self._command_curriculum_axis_score_counts = torch.zeros_like(
            self._command_curriculum_axis_score_sums
        )
        self._command_curriculum_success_windows = torch.zeros(
            3, dtype=torch.long, device=self.device, requires_grad=False
        )
        self._last_command_curriculum_scores = torch.full(
            (3,), float("nan"), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.measured_heights = 0

        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.stand_pose_joint_weights = torch.ones(
            self.num_dof, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.action_scales = torch.full(
            (self.num_actions,),
            self.cfg.control.action_scale,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        hip_action_scale = getattr(self.cfg.control, "hip_action_scale", None)
        stand_pose_hip_weight = float(
            getattr(self.cfg.rewards, "stand_pose_hip_weight", 1.0)
        )
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            if hip_action_scale is not None and "hip" in name:
                self.action_scales[i] = hip_action_scale
            if "hip" in name:
                self.stand_pose_joint_weights[i] = stand_pose_hip_weight
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains_nominal[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains_nominal[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains_nominal[i] = 0.
                self.d_gains_nominal[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
        self.action_scales = self.action_scales.unsqueeze(0)
        self.stand_pose_joint_weights = self.stand_pose_joint_weights.unsqueeze(0)

        # ---------------- domain-rand parameter storage (for privileged obs) ----------------
        # All DR tensors are initialised to 0 (= normalised centre when DR is disabled).
        # They are filled during _create_envs / _resample_pd_gains and exposed to the Critic.
        # Must be initialised BEFORE _resample_pd_gains is called below.
        if not hasattr(self, 'dr_ground_friction'):
            self.dr_ground_friction = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_joint_friction'):
            self.dr_joint_friction = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_added_mass'):
            self.dr_added_mass = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_livox_avia_added_mass'):
            self.dr_livox_avia_added_mass = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_livox_mount_bracket_added_mass'):
            self.dr_livox_mount_bracket_added_mass = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_link_mass_scale'):
            self.dr_link_mass_scale = torch.ones(
                self.num_envs, max(self.num_bodies - 1, 0), dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_com_offsets'):
            self.dr_com_offsets = torch.zeros(
                self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_inertia_scales'):
            self.dr_inertia_scales = torch.ones(
                self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_livox_avia_com_offsets'):
            self.dr_livox_avia_com_offsets = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_livox_avia_inertia_scales'):
            self.dr_livox_avia_inertia_scales = torch.ones(self.num_envs, 3, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_livox_mount_bracket_com_offsets'):
            self.dr_livox_mount_bracket_com_offsets = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        if not hasattr(self, 'dr_livox_mount_bracket_inertia_scales'):
            self.dr_livox_mount_bracket_inertia_scales = torch.ones(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.dr_kp_factor         = torch.ones (self.num_envs, self.num_dof, dtype=torch.float, device=self.device)
        self.dr_kd_factor         = torch.ones (self.num_envs, self.num_dof, dtype=torch.float, device=self.device)
        self.motor_zero_offsets   = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device)
        self.motor_strength       = torch.ones (self.num_envs, self.num_dof, dtype=torch.float, device=self.device)
        self.dr_motor_strength    = torch.ones (self.num_envs, self.num_dof, dtype=torch.float, device=self.device)

        # initialise per-env gains (randomized or nominal)
        self._resample_pd_gains(torch.arange(self.num_envs, device=self.device))

        # ---------------- history stacking (actor + privileged) ----------------
        # Preferred cfg fields:
        # cfg.env.frame_stack, cfg.env.c_frame_stack, cfg.env.num_single_obs, cfg.env.single_num_privileged_obs
        # Fallbacks keep older configs runnable.
        default_num_single_obs = 3 + 3 + 3 + self.num_dof + self.num_dof + self.num_actions
        default_single_num_privileged_obs = 3 + default_num_single_obs + (
            self.num_height_points if self.cfg.terrain.measure_heights else 0
        )
        self.frame_stack = max(1, int(getattr(self.cfg.env, "frame_stack", 1)))
        self.c_frame_stack = max(1, int(getattr(self.cfg.env, "c_frame_stack", 1)))
        self.num_single_obs = int(getattr(self.cfg.env, "num_single_obs", default_num_single_obs))
        self.single_num_privileged_obs = int(
            getattr(self.cfg.env, "single_num_privileged_obs", default_single_num_privileged_obs)
        )

        self.obs_history = deque(maxlen=self.frame_stack)
        self.critic_history = deque(maxlen=self.c_frame_stack)

        for _ in range(self.frame_stack):
            self.obs_history.append(
                torch.zeros(self.num_envs, self.num_single_obs, dtype=torch.float, device=self.device)
            )

        for _ in range(self.c_frame_stack):
            self.critic_history.append(
                torch.zeros(
                    self.num_envs, self.single_num_privileged_obs, dtype=torch.float, device=self.device
                )
            )

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.terrain.cfg.horizontal_scale
        hf_params.row_scale = self.terrain.cfg.horizontal_scale
        hf_params.vertical_scale = self.terrain.cfg.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows
        hf_params.transform.p.x = -self.terrain.cfg.border_size
        hf_params.transform.p.y = -self.terrain.cfg.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        # """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment,
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.body_names = body_names
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        print("Isaac dof order:", self.dof_names)

        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        self.dr_ground_friction = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        self.dr_joint_friction = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device)
        self.dr_added_mass = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        self.dr_livox_avia_added_mass = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        self.dr_livox_mount_bracket_added_mass = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device)
        self.dr_link_mass_scale = torch.ones(
            self.num_envs, max(self.num_bodies - 1, 0), dtype=torch.float, device=self.device)
        self.dr_com_offsets = torch.zeros(self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device)
        self.dr_inertia_scales = torch.ones(self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device)
        self.dr_livox_avia_com_offsets = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.dr_livox_avia_inertia_scales = torch.ones(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.dr_livox_mount_bracket_com_offsets = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.dr_livox_mount_bracket_inertia_scales = torch.ones(self.num_envs, 3, dtype=torch.float, device=self.device)

        self.livox_avia_body_index = None
        self.randomize_livox_avia_mass = False
        self.randomize_livox_avia_com = False
        self.randomize_livox_avia_inertia = False
        randomize_livox_avia = (
            getattr(self.cfg.domain_rand, 'randomize_livox_avia_mass', False)
            or getattr(self.cfg.domain_rand, 'randomize_livox_avia_com', False)
            or getattr(self.cfg.domain_rand, 'randomize_livox_avia_inertia', False)
        )
        if randomize_livox_avia:
            livox_name = getattr(self.cfg.domain_rand, 'livox_avia_link_name', 'livox_avia_link')
            fallback_name = getattr(self.cfg.domain_rand, 'livox_avia_fallback_body_name', 'trunk')
            use_fallback = getattr(self.cfg.domain_rand, 'livox_avia_use_fallback_when_collapsed', True)
            livox_link_declared = False
            try:
                with open(asset_path, "r", encoding="utf-8") as asset_file_obj:
                    livox_link_declared = livox_name in asset_file_obj.read()
            except (OSError, UnicodeDecodeError):
                livox_link_declared = False
            if livox_name in body_names:
                self.livox_avia_body_index = body_names.index(livox_name)
            elif use_fallback and livox_link_declared and fallback_name in body_names:
                self.livox_avia_body_index = body_names.index(fallback_name)
                print(
                    f"{livox_name} is not an Isaac rigid body; "
                    f"applying Livox domain randomization to {fallback_name}."
                )
            elif livox_link_declared:
                print(f"Livox domain randomization skipped: neither {livox_name} nor {fallback_name} found.")
            if self.livox_avia_body_index is not None:
                self.randomize_livox_avia_mass = getattr(self.cfg.domain_rand, 'randomize_livox_avia_mass', False)
                self.randomize_livox_avia_com = getattr(self.cfg.domain_rand, 'randomize_livox_avia_com', False)
                self.randomize_livox_avia_inertia = getattr(self.cfg.domain_rand, 'randomize_livox_avia_inertia', False)
        self.livox_mount_bracket_body_index = None
        self.randomize_livox_mount_bracket_mass = False
        self.randomize_livox_mount_bracket_com = False
        self.randomize_livox_mount_bracket_inertia = False
        randomize_livox_mount_bracket = (
            getattr(self.cfg.domain_rand, 'randomize_livox_mount_bracket_mass', False)
            or getattr(self.cfg.domain_rand, 'randomize_livox_mount_bracket_com', False)
            or getattr(self.cfg.domain_rand, 'randomize_livox_mount_bracket_inertia', False)
        )
        if randomize_livox_mount_bracket:
            bracket_name = getattr(self.cfg.domain_rand, 'livox_mount_bracket_link_name', 'livox_mount_bracket_link')
            fallback_name = getattr(self.cfg.domain_rand, 'livox_mount_bracket_fallback_body_name', 'trunk')
            use_fallback = getattr(self.cfg.domain_rand, 'livox_mount_bracket_use_fallback_when_collapsed', True)
            bracket_link_declared = False
            try:
                with open(asset_path, "r", encoding="utf-8") as asset_file_obj:
                    bracket_link_declared = bracket_name in asset_file_obj.read()
            except (OSError, UnicodeDecodeError):
                bracket_link_declared = False
            if bracket_name in body_names:
                self.livox_mount_bracket_body_index = body_names.index(bracket_name)
            elif use_fallback and bracket_link_declared and fallback_name in body_names:
                self.livox_mount_bracket_body_index = body_names.index(fallback_name)
                print(
                    f"{bracket_name} is not an Isaac rigid body; "
                    f"applying Livox mount bracket domain randomization to {fallback_name}."
                )
            elif bracket_link_declared:
                print(f"Livox mount bracket domain randomization skipped: neither {bracket_name} nor {fallback_name} found.")
            if self.livox_mount_bracket_body_index is not None:
                self.randomize_livox_mount_bracket_mass = getattr(self.cfg.domain_rand, 'randomize_livox_mount_bracket_mass', False)
                self.randomize_livox_mount_bracket_com = getattr(self.cfg.domain_rand, 'randomize_livox_mount_bracket_com', False)
                self.randomize_livox_mount_bracket_inertia = getattr(self.cfg.domain_rand, 'randomize_livox_mount_bracket_inertia', False)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            did_set = False

            if (
                self.cfg.domain_rand.randomize_base_mass
                or getattr(self.cfg.domain_rand, 'randomize_link_mass', False)
                or getattr(self, 'randomize_livox_avia_mass', False)
                or getattr(self, 'randomize_livox_mount_bracket_mass', False)
            ):
                body_props = self._apply_mass_randomization(body_props, i)
                self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
                did_set = True
                body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)

            if (
                getattr(self.cfg.domain_rand, "randomize_com", False)
                or getattr(self.cfg.domain_rand, "randomize_inertia", False)
                or getattr(self, "randomize_livox_avia_com", False)
                or getattr(self, "randomize_livox_avia_inertia", False)
                or getattr(self, "randomize_livox_mount_bracket_com", False)
                or getattr(self, "randomize_livox_mount_bracket_inertia", False)
            ):
                body_props = self._apply_com_inertia_randomization(body_props, i)
                self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=False)
                did_set = True

            if not did_set:
                body_props = self._process_rigid_body_props(body_props, i)
                self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])
        print(f"[INFO] feet_names : {feet_names}")
        print(f"[INFO] feet_indices: {self.feet_indices.tolist()}")
        foot_local_ids = {}
        foot_prefixes = {
            "front_left": ("fl", "lf"),
            "front_right": ("fr", "rf"),
            "rear_left": ("rl", "lh"),
            "rear_right": ("rr", "rh"),
        }
        for local_id, name in enumerate(feet_names):
            lower_name = name.lower()
            for label, prefixes in foot_prefixes.items():
                if any(lower_name.startswith(prefix + "_") or lower_name.startswith(prefix + "-") for prefix in prefixes):
                    foot_local_ids[label] = local_id
        front_foot_ids = [
            foot_local_ids[label]
            for label in ("front_left", "front_right")
            if label in foot_local_ids
        ]
        front_only_stair_rewards = bool(
            getattr(
                self.cfg.rewards,
                "stair_up_preclearance_front_only",
                False,
            )
            or getattr(
                self.cfg.rewards,
                "stair_up_predicted_impact_front_only",
                False,
            )
        )
        if front_only_stair_rewards and len(front_foot_ids) != 2:
            raise ValueError(
                "Front-only stair rewards require identifiable FL and FR "
                f"feet; detected feet are {feet_names}"
            )
        self.front_foot_reward_mask = torch.zeros(
            1,
            len(feet_names),
            dtype=torch.bool,
            device=self.device,
            requires_grad=False,
        )
        if front_foot_ids:
            self.front_foot_reward_mask[:, front_foot_ids] = True
        self.feet_lateral_pair_ids = []
        if "front_left" in foot_local_ids and "front_right" in foot_local_ids:
            self.feet_lateral_pair_ids.append((foot_local_ids["front_left"], foot_local_ids["front_right"]))
        if "rear_left" in foot_local_ids and "rear_right" in foot_local_ids:
            self.feet_lateral_pair_ids.append((foot_local_ids["rear_left"], foot_local_ids["rear_right"]))

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), (self.num_envs/self.cfg.terrain.num_cols), rounding_mode='floor').to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.terrain_stair_mask = torch.from_numpy(
                self.terrain.stair_mask
            ).to(device=self.device, dtype=torch.bool)
            self.terrain_stair_step_width = torch.from_numpy(
                self.terrain.stair_step_width
            ).to(device=self.device, dtype=torch.float)
            self.terrain_stair_step_height = torch.from_numpy(
                self.terrain.stair_step_height
            ).to(device=self.device, dtype=torch.float)
            self.terrain_stair_platform_half_extent = torch.from_numpy(
                self.terrain.stair_platform_half_extent
            ).to(device=self.device, dtype=torch.float)
            self.terrain_stair_num_steps = torch.from_numpy(
                self.terrain.stair_num_steps
            ).to(device=self.device, dtype=torch.long)
            self.terrain_category = torch.from_numpy(
                self.terrain.terrain_category
            ).to(device=self.device, dtype=torch.long)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if (
            self.cfg.commands.heading_command
            and getattr(self.cfg.commands, "translation_heading_hold", False)
        ):
            raise ValueError(
                "heading_command and translation_heading_hold cannot both be enabled"
            )
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        self._last_command_curriculum_step = 0

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)

    def _init_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    def _get_heights_at_world_points(self, world_points):
        """Sample terrain height below world-frame points shaped (N, P, 3)."""
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(
                world_points.shape[:2],
                device=self.device,
                dtype=world_points.dtype,
                requires_grad=False,
            )
        if self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        points_xy = world_points[:, :, :2].clone()
        points_xy += self.terrain.cfg.border_size
        points_xy = (points_xy / self.terrain.cfg.horizontal_scale).long()
        px = torch.clip(points_xy[:, :, 0].reshape(-1), 0, self.height_samples.shape[0] - 2)
        py = torch.clip(points_xy[:, :, 1].reshape(-1), 0, self.height_samples.shape[1] - 2)

        heights = torch.minimum(self.height_samples[px, py], self.height_samples[px + 1, py])
        heights = torch.minimum(heights, self.height_samples[px, py + 1])
        return heights.view(world_points.shape[:2]) * self.terrain.cfg.vertical_scale

    #------------ reward functions----------------
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_terrain_normal_orientation(self):
        """Penalize trunk tilt relative to the local ground, not world level."""
        distance = float(
            getattr(self.cfg.rewards, "terrain_normal_sample_distance", 0.25)
        )
        if distance <= 0.0:
            raise ValueError(
                "rewards.terrain_normal_sample_distance must be positive"
            )
        points = self.root_states[:, None, :3].repeat(1, 4, 1)
        points[:, 0, 0] += distance
        points[:, 1, 0] -= distance
        points[:, 2, 1] += distance
        points[:, 3, 1] -= distance
        heights = self._get_heights_at_world_points(points)
        dz_dx = (heights[:, 0] - heights[:, 1]) / (2.0 * distance)
        dz_dy = (heights[:, 2] - heights[:, 3]) / (2.0 * distance)
        normal = torch.stack(
            (-dz_dx, -dz_dy, torch.ones_like(dz_dx)), dim=1
        )
        normal = torch.nn.functional.normalize(normal, dim=1)
        body_up = quat_apply(self.base_quat, -self.gravity_vec)
        alignment = torch.sum(body_up * normal, dim=1).clamp(-1.0, 1.0)
        return 1.0 - alignment

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
        return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_action_saturation(self):
        # Bounded penalty for policies that rely on deployment-time action clipping.
        threshold = float(self.cfg.rewards.action_saturation_threshold)
        actions = (
            self.raw_actions
            if getattr(
                self.cfg.rewards,
                "action_penalty_uses_raw_actions",
                False,
            )
            else self.actions
        )
        return torch.mean((torch.abs(actions) > threshold).float(), dim=1)

    def _reward_action_soft_limit(self):
        """Smoothly penalize policy outputs before the hard action clip."""
        actions = (
            self.raw_actions
            if getattr(
                self.cfg.rewards,
                "action_penalty_uses_raw_actions",
                False,
            )
            else self.actions
        )
        threshold = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "action_soft_limit_threshold",
                    0.75 * float(self.cfg.normalization.clip_actions),
                )
            ),
            0.0,
        )
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "action_soft_limit_normalizer",
                    max(float(self.cfg.normalization.clip_actions) - threshold, 1.0),
                )
            ),
            1.0e-6,
        )
        maximum = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "action_soft_limit_max",
                    4.0,
                )
            ),
            0.0,
        )
        excess = torch.clamp(
            (torch.abs(actions) - threshold) / normalizer,
            min=0.0,
        )
        return torch.mean(torch.clamp(torch.square(excess), max=maximum), dim=1)

    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)

    def _reward_is_alive(self):
        # Reward surviving until the current step.
        return torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

    def _reward_is_terminated(self):
        # Penalize early termination, but not time-out termination.
        return self.reset_buf * ~self.time_out_buf

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        reward = torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
        if getattr(
            self.cfg.rewards,
            "tracking_lin_vel_remove_stationary_baseline",
            False,
        ):
            # With the ordinary exponential, standing still at a 0.3 m/s
            # command earns exp(-0.3^2 / 0.18) ~= 0.61.  Normalize away that
            # stationary baseline for moving commands so zero progress cannot
            # become a high-reward local optimum.
            stationary_error = torch.sum(
                torch.square(self.commands[:, :2]), dim=1
            )
            stationary_reward = torch.exp(
                -stationary_error / self.cfg.rewards.tracking_sigma
            )
            normalized_reward = (
                (reward - stationary_reward)
                / (1.0 - stationary_reward).clamp(min=1.0e-6)
            ).clamp(min=0.0, max=1.0)
            moving = torch.norm(self.commands[:, :2], dim=1) > float(
                getattr(self.cfg.commands, "command_deadzone", 0.1)
            )
            reward = torch.where(moving, normalized_reward, reward)
        stair_multiplier = getattr(
            self.cfg.rewards,
            "stair_tracking_reward_multiplier",
            None,
        )
        if stair_multiplier is not None:
            ascent, descent = self._sensor_stair_reward_masks()
            on_moving_stairs = ascent | descent
            reward = torch.where(
                on_moving_stairs,
                reward * float(stair_multiplier),
                reward,
            )
        # During the brief V3 riser-contact recovery window, do not make the
        # actor trade a lower horizontal impact for an immediate velocity-
        # tracking loss.  The command itself is unchanged and full tracking is
        # restored automatically when the window expires.
        recovery_multiplier = getattr(
            self.cfg.rewards,
            "stair_contact_tracking_multiplier",
            None,
        )
        if recovery_multiplier is not None:
            recovery = torch.any(
                self.stair_recovery_steps_remaining > 0,
                dim=1,
            )
            multiplier = torch.where(
                recovery,
                torch.full_like(reward, float(recovery_multiplier)),
                torch.ones_like(reward),
            )
            reward = reward * multiplier
        return reward

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        reward = torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)
        if getattr(
            self.cfg.rewards,
            "tracking_ang_vel_remove_stationary_baseline",
            False,
        ):
            stationary_reward = torch.exp(
                -torch.square(self.commands[:, 2])
                / self.cfg.rewards.tracking_sigma
            )
            normalized_reward = (
                (reward - stationary_reward)
                / (1.0 - stationary_reward).clamp(min=1.0e-6)
            ).clamp(min=0.0, max=1.0)
            moving = torch.abs(self.commands[:, 2]) > float(
                getattr(self.cfg.commands, "command_deadzone", 0.1)
            )
            reward = torch.where(moving, normalized_reward, reward)
        return reward

    def _reward_low_speed_progress(self):
        # Bounded directional progress prevents standing from being a good local
        # optimum for small planar commands without rewarding excessive speed.
        command = self.commands[:, :2]
        command_speed = torch.norm(command, dim=1)
        aligned_speed = torch.sum(self.base_lin_vel[:, :2] * command, dim=1) / command_speed.clamp(min=1e-6)
        progress = (aligned_speed / command_speed.clamp(min=1e-6)).clamp(min=0.0, max=1.0)
        min_command_speed = float(
            getattr(self.cfg.rewards, "progress_min_command_speed", 0.15)
        )
        max_command_speed = float(
            getattr(self.cfg.rewards, "progress_max_command_speed", 0.50)
        )
        active = (command_speed >= min_command_speed) & (command_speed <= max_command_speed)
        return progress * active.float()

    def _reward_low_yaw_progress(self):
        command = self._nominal_commands()[:, 2]
        command_speed = torch.abs(command)
        aligned_speed = self.base_ang_vel[:, 2] * torch.sign(command)
        progress = (aligned_speed / command_speed.clamp(min=1e-6)).clamp(min=0.0, max=1.0)
        active = (command_speed >= 0.15) & (command_speed <= 0.50)
        return progress * active.float()

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime

    def _reward_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)

    def _sensor_stair_reward_masks(self):
        """Return forward-command ascent/descent masks for sensor rewards."""
        env_ids = torch.arange(
            self.num_envs, dtype=torch.long, device=self.device
        )
        ascent, descent = self._stair_ascent_descent_masks(env_ids)
        command_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_forward_command_threshold",
                0.15,
            )
        )
        forward = self._nominal_commands()[:, 0] > command_threshold
        return ascent & forward, descent & forward

    def _reward_stair_reverse_motion(self):
        """Penalize whole-body backward motion under a forward stair command."""
        ascent, descent = self._sensor_stair_reward_masks()
        deadband = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_reverse_motion_deadband_mps",
                    0.05,
                )
            ),
            0.0,
        )
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_reverse_motion_normalizer_mps",
                    0.20,
                )
            ),
            1.0e-6,
        )
        reverse_speed = torch.clamp(
            -self.base_lin_vel[:, 0] - deadband,
            min=0.0,
        )
        score = torch.square(
            torch.clamp(reverse_speed / normalizer, max=2.0)
        )
        return score * (ascent | descent).float()

    def _reward_stair_forward_overspeed(self):
        """Penalize charging faster than the commanded stair speed."""
        ascent, descent = self._sensor_stair_reward_masks()
        tolerance = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_forward_overspeed_tolerance_mps",
                    0.05,
                )
            ),
            0.0,
        )
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_forward_overspeed_normalizer_mps",
                    0.20,
                )
            ),
            1.0e-6,
        )
        command_x = self._nominal_commands()[:, 0]
        excess = torch.clamp(
            self.base_lin_vel[:, 0] - command_x - tolerance,
            min=0.0,
        )
        score = torch.square(torch.clamp(excess / normalizer, max=2.0))
        return score * (ascent | descent).float()

    def _reward_stair_forward_progress(self):
        """Dense, bounded stair progress without rewarding overspeed."""
        ascent, descent = self._sensor_stair_reward_masks()
        command_x = self._nominal_commands()[:, 0].clamp(min=1.0e-6)
        progress = torch.clamp(
            self.base_lin_vel[:, 0] / command_x,
            min=0.0,
            max=1.0,
        )
        return progress * (ascent | descent).float()

    def _reward_stair_vertical_progress(self):
        """Reward actual height change while moving outward on stairs.

        Horizontal tracking alone can be collected on the central platform or
        while repeatedly hitting the first face.  This bounded term becomes
        positive only when the base moves in the correct vertical direction:
        upward for ascent tiles and downward for descent tiles.
        """
        ascent, descent = self._sensor_stair_reward_masks()
        active = ascent | descent
        step_width, step_height, _, _ = self._stair_tile_metadata()
        command_x = self._nominal_commands()[:, 0].clamp(min=1.0e-6)
        expected_vertical_speed = (
            command_x * torch.abs(step_height) / step_width.clamp(min=1.0e-6)
        ).clamp(min=0.05)
        direction = torch.where(
            ascent,
            torch.ones_like(command_x),
            -torch.ones_like(command_x),
        )
        signed_vertical_speed = self.root_states[:, 9] * direction
        vertical_progress = torch.clamp(
            signed_vertical_speed / expected_vertical_speed,
            min=0.0,
            max=1.0,
        )
        forward_progress = torch.clamp(
            self.base_lin_vel[:, 0] / command_x,
            min=0.0,
            max=1.0,
        )
        return vertical_progress * forward_progress * active.float()

    def _reward_stair_up_swing_clearance(self):
        """Dense positive shaping for lifting a swing foot over the next face.

        The existing pre-clearance penalty says what not to do, but stopping or
        backing away also avoids that penalty.  V3 rewards the constructive
        alternative: a forward-moving swing foot gaining the height required
        by the active procedural riser.  Geometry remains training-only and is
        never appended to actor observations.
        """
        feet = self.rigid_state[:, self.feet_indices, :3]
        step_width, step_height, platform_half, num_steps = (
            self._stair_tile_metadata()
        )
        safe_width = step_width.clamp(min=1.0e-6).unsqueeze(1)
        center = platform_half.unsqueeze(1)
        local_x = feet[:, :, 0] - self.env_origins[:, None, 0]
        progress = (local_x - center) / safe_width
        boundary_index = torch.floor(progress).long() + 1
        boundary_x = center + boundary_index.float() * safe_width
        distance = boundary_x - local_x

        valid = (
            (boundary_index >= 0)
            & (boundary_index < num_steps.unsqueeze(1))
            & (step_height.unsqueeze(1) < 0.0)
            & (step_width.unsqueeze(1) > 0.0)
        )
        lookahead = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_swing_clearance_lookahead_m",
                    0.20,
                )
            ),
            1.0e-6,
        )
        approaching = (
            (distance >= -self._stair_foot_radius())
            & (distance <= lookahead)
        )
        contact_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_up_preclearance_swing_force_threshold",
                3.0,
            )
        )
        swing = (
            self.contact_forces[:, self.feet_indices, 2]
            < contact_threshold
        )

        inner_height = -boundary_index.float() * step_height.unsqueeze(1)
        outer_height = -(
            boundary_index.float() + 1.0
        ) * step_height.unsqueeze(1)
        lower_tread_z = self.env_origins[:, None, 2] + torch.minimum(
            inner_height,
            outer_height,
        )
        higher_tread_z = self.env_origins[:, None, 2] + torch.maximum(
            inner_height,
            outer_height,
        )
        foot_radius = self._stair_foot_radius()
        required_center_z = higher_tread_z + self._stair_clearance_margin()
        if getattr(
            self.cfg.rewards,
            "stair_clearance_uses_foot_surface",
            False,
        ):
            required_center_z += foot_radius
        start_center_z = lower_tread_z + foot_radius
        height_progress = torch.clamp(
            (feet[:, :, 2] - start_center_z)
            / (required_center_z - start_center_z).clamp(min=1.0e-4),
            min=0.0,
            max=1.0,
        )
        proximity = 0.25 + 0.75 * torch.clamp(
            1.0 - torch.clamp(distance, min=0.0) / lookahead,
            min=0.0,
            max=1.0,
        )
        forward_velocity_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_swing_forward_velocity_normalizer_mps",
                    0.30,
                )
            ),
            1.0e-6,
        )
        forward_motion = torch.clamp(
            self.rigid_state[:, self.feet_indices, 7]
            / forward_velocity_normalizer,
            min=0.0,
            max=1.0,
        )
        lateral_margin = float(
            getattr(self.cfg.rewards, "stair_riser_lateral_margin", 0.10)
        )
        local_y = feet[:, :, 1] - self.env_origins[:, None, 1]
        inside_stair = torch.abs(local_y) <= torch.clamp(
            boundary_x - lateral_margin,
            min=0.0,
        )
        ascent, _ = self._sensor_stair_reward_masks()
        active = (
            valid
            & approaching
            & swing
            & inside_stair
            & ascent.unsqueeze(1)
        )
        return torch.sum(
            height_progress
            * proximity
            * forward_motion
            * active.float(),
            dim=1,
        )

    def _reward_stair_tread_centering(self):
        """Reward loaded feet on the interior of a tread while progressing."""
        feet = self.rigid_state[:, self.feet_indices, :3]
        step_width, _, platform_half, num_steps = self._stair_tile_metadata()
        safe_width = step_width.clamp(min=1.0e-6).unsqueeze(1)
        local_x = feet[:, :, 0] - self.env_origins[:, None, 0]
        progress = (
            local_x - platform_half.unsqueeze(1)
        ) / safe_width
        fractional = progress - torch.floor(progress)
        edge_distance = torch.minimum(
            fractional,
            1.0 - fractional,
        ) * safe_width
        on_stair = (
            (progress >= 0.0)
            & (progress < num_steps.unsqueeze(1).float())
            & (step_width.unsqueeze(1) > 0.0)
        )
        loaded = self.contact_forces[:, self.feet_indices, 2] > float(
            getattr(
                self.cfg.rewards,
                "stair_tread_contact_force_threshold",
                3.0,
            )
        )
        margin = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_tread_center_margin_m",
                    getattr(
                        self.cfg.rewards,
                        "stair_tread_edge_margin",
                        0.05,
                    ),
                )
            ),
            1.0e-6,
        )
        center_quality = torch.clamp(
            edge_distance / margin,
            min=0.0,
            max=1.0,
        )
        ascent, descent = self._sensor_stair_reward_masks()
        command_x = self._nominal_commands()[:, 0].clamp(min=1.0e-6)
        forward_progress = torch.clamp(
            self.base_lin_vel[:, 0] / command_x,
            min=0.0,
            max=1.0,
        )
        score = torch.mean(
            center_quality * on_stair.float() * loaded.float(),
            dim=1,
        )
        return score * forward_progress * (ascent | descent).float()

    def _feet_in_stair_zone(self):
        """Identify feet outside the central platform of a stair terrain."""
        feet_xy = self.rigid_state[:, self.feet_indices, :2]
        relative_xy = feet_xy - self.env_origins[:, None, :2]
        if (
            getattr(
                self.cfg.rewards,
                "use_procedural_stair_geometry",
                False,
            )
            and hasattr(self, "terrain_stair_platform_half_extent")
        ):
            _, _, half_extent, _ = self._stair_tile_metadata()
            half_extent = half_extent.unsqueeze(1)
        else:
            half_extent = float(
                getattr(
                    self.cfg.rewards,
                    "stair_platform_half_extent",
                    1.35,
                )
            )
        return torch.amax(torch.abs(relative_xy), dim=2) >= half_extent

    def _stair_riser_collision_score(
        self,
        minimum_force=None,
        vertical_ratio=None,
        direction=1.0,
    ):
        """Bound foot impacts whose contact normal opposes the travel direction.

        ``direction`` is +1 for ordinary forward traversal and -1 for the
        opt-in reversed descent.  The default keeps every existing caller
        numerically identical.
        """
        feet_forces = self.contact_forces[:, self.feet_indices, :]
        forward_world = quat_apply(self.base_quat, self.forward_vec)[:, :2]
        forward_world = forward_world / torch.norm(
            forward_world, dim=1, keepdim=True
        ).clamp(min=1e-6)
        forward_world = forward_world * float(direction)
        opposing_force = torch.clamp(
            -torch.sum(
                feet_forces[:, :, :2] * forward_world[:, None, :],
                dim=2,
            ),
            min=0.0,
        )
        vertical_force = torch.abs(feet_forces[:, :, 2])
        vertical_ratio = float(
            getattr(
                self.cfg.rewards,
                "stair_riser_vertical_force_ratio",
                2.0,
            )
            if vertical_ratio is None
            else vertical_ratio
        )
        minimum_force = float(
            getattr(
                self.cfg.rewards,
                "stair_riser_min_opposing_force",
                8.0,
            )
            if minimum_force is None
            else minimum_force
        )
        force_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_force_normalizer",
                    40.0,
                )
            ),
            1e-6,
        )
        excess = torch.clamp(
            opposing_force
            - vertical_ratio * vertical_force
            - minimum_force,
            min=0.0,
        )
        per_foot = torch.square(
            torch.clamp(excess / force_normalizer, max=1.0)
        )
        per_foot *= self._feet_in_stair_zone().float()
        return torch.sum(per_foot, dim=1)

    def _stair_up_riser_collision_score(self):
        """More sensitive contact score used only by opt-in ascent tasks."""
        return self._stair_riser_collision_score(
            minimum_force=float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_riser_min_opposing_force",
                    getattr(
                        self.cfg.rewards,
                        "stair_riser_min_opposing_force",
                        8.0,
                    ),
                )
            ),
            vertical_ratio=float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_riser_vertical_force_ratio",
                    getattr(
                        self.cfg.rewards,
                        "stair_riser_vertical_force_ratio",
                        2.0,
                    ),
                )
            ),
        )

    def _reward_stair_up_riser_collision(self):
        ascent, _ = self._sensor_stair_reward_masks()
        return self._stair_up_riser_collision_score() * ascent.float()

    def _reward_stair_down_riser_collision(self):
        _, descent = self._sensor_stair_reward_masks()
        return self._stair_riser_collision_score() * descent.float()

    def _stair_completion_stats(self, env_ids):
        """Fraction of finishing stair episodes that completed their flight.

        Only meaningful in latch mode, where the latch survives until reset.
        Split by direction because ascent and descent are tuned separately.
        """
        if getattr(
            self.cfg.terrain, "stair_course_completion_mode", "reset"
        ) != "latch" or not hasattr(self, "terrain_stair_mask"):
            return {}
        # rsl_rl's logger takes the key set from the first episode-info dict
        # of an iteration and indexes every later one with it, so each key
        # must be present on every reset.  A batch without stair envs repeats
        # the previous value instead of dropping the key.
        if not hasattr(self, "_stair_completion_last"):
            self._stair_completion_last = {
                key: torch.zeros((), device=self.device)
                for key in ("stair_course_complete_rate",
                            "stair_up_complete_rate",
                            "stair_down_complete_rate")
            }
        types = self.terrain_types[env_ids]
        stair = self.terrain_stair_mask[0, types]
        up = stair & (self.terrain_stair_step_height[0, types] < 0.0)
        down = stair & (self.terrain_stair_step_height[0, types] > 0.0)
        latched = self.stair_course_latched[env_ids].float()
        for key, mask in (
            ("stair_course_complete_rate", stair),
            ("stair_up_complete_rate", up),
            ("stair_down_complete_rate", down),
        ):
            if torch.any(mask):
                self._stair_completion_last[key] = torch.mean(latched[mask])
        return dict(self._stair_completion_last)

    def _stair_course_complete(self):
        """Opt-in: has this robot traversed a full flight of stairs?

        Completion needs both the vertical travel of the whole flight in the
        tile's own direction (up for an ascent pyramid, down for a descent
        one) and enough outward distance to be past the last riser.  The
        outward test uses |local_x| so a reversed descent counts as well.
        Returns an all-false mask unless a task opts in, which leaves every
        existing task unchanged.
        """
        empty = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        if not getattr(
            self.cfg.terrain, "stair_course_completion_enabled", False
        ):
            return empty
        if not getattr(self, "custom_origins", False):
            return empty
        env_ids = torch.arange(
            self.num_envs, dtype=torch.long, device=self.device
        )
        ascent, descent = self._stair_ascent_descent_masks(env_ids)
        step_width, step_height, platform_half, num_steps = (
            self._stair_tile_metadata()
        )
        flight = (num_steps.float() * torch.abs(step_height)).clamp(min=1e-6)
        fraction = float(
            getattr(self.cfg.terrain, "stair_course_completion_fraction", 0.9)
        )
        margin = float(
            getattr(self.cfg.terrain, "stair_course_completion_margin_m", 0.10)
        )
        travelled = (
            self.root_states[:, 2]
            - self.env_origins[:, 2]
            - float(self.cfg.init_state.pos[2])
        )
        climbed = travelled >= fraction * flight
        dropped = -travelled >= fraction * flight
        outward = torch.abs(
            self.root_states[:, 0] - self.env_origins[:, 0]
        ) >= (
            platform_half + num_steps.float() * step_width - margin
        )
        return outward & ((ascent & climbed) | (descent & dropped))

    def _reward_stair_course_complete(self):
        """One-shot bonus for finishing a whole flight of stairs."""
        return self.stair_course_complete_buf.float()

    def _stair_backward_descent_mask(self):
        """Opt-in mask for descending a staircase under a backward command.

        Every other stair term gates on a strictly positive forward command,
        so a reversed descent would otherwise receive no stair shaping at
        all.  The mask stays empty unless a task opts in, which leaves every
        existing task byte-identical.
        """
        empty = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        if not getattr(
            self.cfg.rewards,
            "stair_backward_descent_rewards_enabled",
            False,
        ):
            return empty
        env_ids = torch.arange(
            self.num_envs, dtype=torch.long, device=self.device
        )
        _, descent = self._stair_ascent_descent_masks(env_ids)
        threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_backward_command_threshold",
                0.15,
            )
        )
        return descent & (self._nominal_commands()[:, 0] < -threshold)

    def _reward_stair_backward_riser_collision(self):
        """Face strikes while backing down stairs, scored along -body-forward."""
        return self._stair_riser_collision_score(
            direction=-1.0
        ) * self._stair_backward_descent_mask().float()

    def _reward_stair_backward_landing_impact(self):
        """Hard vertical foot loading while backing down stairs."""
        return (
            self._stair_landing_impact_score()
            * self._stair_backward_descent_mask().float()
        )

    def _stair_tile_metadata(self):
        """Return per-environment procedural geometry for the active tile."""
        if not getattr(self, "custom_origins", False):
            zeros = torch.zeros(
                self.num_envs, dtype=torch.float, device=self.device
            )
            return zeros, zeros, zeros, zeros.long()
        levels = self.terrain_levels
        types = self.terrain_types
        return (
            self.terrain_stair_step_width[levels, types],
            self.terrain_stair_step_height[levels, types],
            self.terrain_stair_platform_half_extent[levels, types],
            self.terrain_stair_num_steps[levels, types],
        )

    def _stair_foot_radius(self):
        """Collision-sphere radius used by opt-in V3 stair rewards."""
        return max(
            float(getattr(self.cfg.rewards, "stair_foot_radius_m", 0.0)),
            0.0,
        )

    def _stair_up_nearest_face_geometry(self):
        """Return analytic geometry around each foot's nearest ascent riser.

        The procedural staircase is aligned with world +x.  This helper is
        training-only: it is used to classify tread versus vertical-face
        contact without adding a privileged signal to the deployed actor.
        """
        feet = self.rigid_state[:, self.feet_indices, :3]
        step_width, step_height, platform_half, num_steps = (
            self._stair_tile_metadata()
        )
        safe_width = step_width.clamp(min=1e-6).unsqueeze(1)
        center = platform_half.unsqueeze(1)
        local_x = feet[:, :, 0] - self.env_origins[:, None, 0]
        local_y = feet[:, :, 1] - self.env_origins[:, None, 1]
        progress = (local_x - center) / safe_width
        boundary_index = torch.round(progress).long()
        boundary_x = center + boundary_index.float() * safe_width

        valid = (
            (boundary_index >= 0)
            & (boundary_index < num_steps.unsqueeze(1))
            & (step_height.unsqueeze(1) < 0.0)
            & (step_width.unsqueeze(1) > 0.0)
        )
        inner_height = -boundary_index.float() * step_height.unsqueeze(1)
        outer_height = -(
            boundary_index.float() + 1.0
        ) * step_height.unsqueeze(1)
        lower_tread_z = self.env_origins[:, None, 2] + torch.minimum(
            inner_height, outer_height
        )
        higher_tread_z = self.env_origins[:, None, 2] + torch.maximum(
            inner_height, outer_height
        )

        foot_radius = self._stair_foot_radius()
        face_tolerance = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_face_contact_tolerance_m",
                    0.02,
                )
            ),
            0.0,
        )
        vertical_tolerance = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_face_vertical_tolerance_m",
                    0.003,
                )
            ),
            0.0,
        )
        near_face_x = torch.abs(local_x - boundary_x) <= (
            foot_radius + face_tolerance
        )
        foot_bottom = feet[:, :, 2] - foot_radius
        foot_top = feet[:, :, 2] + foot_radius
        overlaps_face_z = (
            (foot_top > lower_tread_z + vertical_tolerance)
            & (foot_bottom < higher_tread_z - vertical_tolerance)
        )
        lateral_margin = float(
            getattr(self.cfg.rewards, "stair_riser_lateral_margin", 0.10)
        )
        inside_face_width = torch.abs(local_y) <= torch.clamp(
            boundary_x - lateral_margin,
            min=0.0,
        )
        face_mask = valid & near_face_x & overlaps_face_z & inside_face_width
        surface_clearance = foot_bottom - higher_tread_z
        return face_mask, valid, surface_clearance

    def _stair_up_contact_terms(self):
        """Return per-foot V3 face contact, force and velocity components."""
        feet_forces = self.contact_forces[:, self.feet_indices, :]
        forward_world = quat_apply(self.base_quat, self.forward_vec)[:, :2]
        forward_world = forward_world / torch.norm(
            forward_world, dim=1, keepdim=True
        ).clamp(min=1e-6)
        opposing_force = torch.clamp(
            -torch.sum(
                feet_forces[:, :, :2] * forward_world[:, None, :],
                dim=2,
            ),
            min=0.0,
        )
        feet_velocity_xy = self.rigid_state[:, self.feet_indices, 7:9]
        forward_velocity = torch.sum(
            feet_velocity_xy * forward_world[:, None, :],
            dim=2,
        )
        face_mask, _, surface_clearance = (
            self._stair_up_nearest_face_geometry()
        )
        minimum_force = float(
            getattr(
                self.cfg.rewards,
                "stair_up_riser_min_opposing_force",
                2.5,
            )
        )
        ascent, _ = self._sensor_stair_reward_masks()
        contact = (
            face_mask
            & (opposing_force >= minimum_force)
            & ascent.unsqueeze(1)
        )
        return contact, opposing_force, forward_velocity, surface_clearance

    @staticmethod
    def _bounded_huber_score(value, maximum=6.0):
        """Huber score that distinguishes hard impacts without unbounded PPO loss."""
        positive = torch.clamp(value, min=0.0)
        score = torch.where(
            positive < 1.0,
            0.5 * torch.square(positive),
            positive - 0.5,
        )
        return torch.clamp(score, max=float(maximum))

    def _update_stair_contact_recovery(self):
        """Update per-foot contact, release, and post-contact recovery state."""
        if not getattr(
            self.cfg.rewards,
            "stair_contact_recovery_enabled",
            False,
        ):
            return

        contact, _, _, surface_clearance = self._stair_up_contact_terms()
        previous_contact = self.stair_riser_contact_mask
        previous_steps = self.stair_riser_contact_consecutive_steps

        _, valid_face, _ = self._stair_up_nearest_face_geometry()
        valid_delta = valid_face & self.last_stair_surface_clearance_valid
        self.stair_surface_clearance_gain[:] = torch.where(
            valid_delta,
            surface_clearance - self.last_stair_surface_clearance,
            torch.zeros_like(surface_clearance),
        )

        # V7 rewards a short, constructive contact response: unload the face,
        # move the foot upward, and increase geometric clearance.  Long-lived
        # contacts receive no release bonus, so this cannot be exploited by
        # first pressing into a riser and releasing much later.
        released = previous_contact & ~contact
        release_deadline_steps = max(
            int(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_release_deadline_steps",
                    8,
                )
            ),
            1,
        )
        release_min_contact_steps = max(
            int(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_release_min_contact_steps",
                    2,
                )
            ),
            1,
        )
        lift_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_release_lift_normalizer_mps",
                    0.25,
                )
            ),
            1e-6,
        )
        clearance_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_contact_clearance_gain_normalizer_m",
                    0.02,
                )
            ),
            1e-6,
        )
        eligible_release = (
            released
            & (previous_steps >= release_min_contact_steps)
            & (previous_steps <= release_deadline_steps)
        )
        timeliness = torch.clamp(
            (
                float(release_deadline_steps + 1)
                - previous_steps.float()
            )
            / float(release_deadline_steps),
            min=0.0,
            max=1.0,
        )
        lift_quality = torch.clamp(
            self.rigid_state[:, self.feet_indices, 9] / lift_normalizer,
            min=0.0,
            max=1.0,
        )
        clearance_quality = torch.clamp(
            self.stair_surface_clearance_gain / clearance_normalizer,
            min=0.0,
            max=1.0,
        )
        self.stair_riser_contact_release_score[:] = (
            eligible_release.float()
            * timeliness
            * (0.50 + 0.25 * lift_quality + 0.25 * clearance_quality)
        )

        self.stair_riser_new_contact_mask[:] = contact & ~previous_contact
        self.stair_riser_contact_mask[:] = contact
        self.stair_riser_contact_consecutive_steps[:] = torch.where(
            contact,
            previous_steps + 1,
            torch.zeros_like(previous_steps),
        )
        duration = max(
            int(
                getattr(
                    self.cfg.rewards,
                    "stair_contact_recovery_steps",
                    10,
                )
            ),
            1,
        )
        decayed = torch.clamp(
            self.stair_recovery_steps_remaining - 1,
            min=0,
        )
        self.stair_recovery_steps_remaining[:] = torch.where(
            contact,
            torch.full_like(decayed, duration),
            decayed,
        )

        self.last_stair_surface_clearance[:] = surface_clearance
        self.last_stair_surface_clearance_valid[:] = valid_face

    def _reward_stair_up_riser_force(self):
        """Non-saturating horizontal face-force penalty for V3 ascent."""
        contact, opposing_force, _, _ = self._stair_up_contact_terms()
        minimum_force = float(
            getattr(self.cfg.rewards, "stair_up_riser_min_opposing_force", 2.5)
        )
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_riser_force_huber_normalizer",
                    20.0,
                )
            ),
            1e-6,
        )
        maximum = float(
            getattr(self.cfg.rewards, "stair_up_riser_huber_max", 6.0)
        )
        normalized = torch.clamp(
            opposing_force - minimum_force,
            min=0.0,
        ) / normalizer
        per_foot = self._bounded_huber_score(normalized, maximum)
        return torch.sum(per_foot * contact.float(), dim=1)

    def _reward_stair_up_riser_contact_event(self):
        """Count each new ascent face contact once, independent of duration."""
        ascent, _ = self._sensor_stair_reward_masks()
        return (
            torch.sum(self.stair_riser_new_contact_mask.float(), dim=1)
            * ascent.float()
        )

    def _reward_stair_up_riser_impact_power(self):
        """Penalize a foot arriving at a face with positive forward speed.

        V4 optionally uses the previous-step velocity on the first contact
        frame.  That is the closest available pre-solver velocity and avoids
        rewarding the already-decelerated post-impact state.  Both the cached
        velocity and the new-contact mask are training-only.
        """
        contact, opposing_force, forward_velocity, _ = (
            self._stair_up_contact_terms()
        )
        if getattr(
            self.cfg.rewards,
            "stair_impact_uses_precontact_velocity",
            False,
        ):
            forward_world = quat_apply(
                self.base_quat, self.forward_vec
            )[:, :2]
            forward_world = forward_world / torch.norm(
                forward_world, dim=1, keepdim=True
            ).clamp(min=1e-6)
            precontact_velocity = torch.sum(
                self.last_feet_world_velocity[:, :, :2]
                * forward_world[:, None, :],
                dim=2,
            )
            velocity_valid = self.last_feet_velocity_valid.unsqueeze(1)
            forward_velocity = torch.where(
                velocity_valid, precontact_velocity, forward_velocity
            )
        if getattr(
            self.cfg.rewards,
            "stair_impact_new_contacts_only",
            False,
        ):
            contact = contact & self.stair_riser_new_contact_mask
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_riser_impact_power_normalizer",
                    10.0,
                )
            ),
            1e-6,
        )
        normalized_power = (
            opposing_force * torch.clamp(forward_velocity, min=0.0)
        ) / normalizer
        maximum = float(
            getattr(self.cfg.rewards, "stair_up_riser_huber_max", 6.0)
        )
        per_foot = self._bounded_huber_score(normalized_power, maximum)
        return torch.sum(per_foot * contact.float(), dim=1)

    def _reward_stair_up_predicted_impact(self):
        """Penalize a fast swing foot predicted to arrive below a riser top.

        Every term is computed from the active tile's randomized procedural
        geometry.  The signal does not assume any fixed MuJoCo staircase and
        never enters the deployable observation.
        """
        feet = self.rigid_state[:, self.feet_indices, :3]
        foot_vel_x = self.rigid_state[:, self.feet_indices, 7]
        foot_vel_z = self.rigid_state[:, self.feet_indices, 9]
        step_width, step_height, platform_half, num_steps = (
            self._stair_tile_metadata()
        )
        safe_width = step_width.clamp(min=1e-6).unsqueeze(1)
        center = platform_half.unsqueeze(1)
        local_x = feet[:, :, 0] - self.env_origins[:, None, 0]
        progress = (local_x - center) / safe_width
        boundary_index = torch.floor(progress).long() + 1
        boundary_x = center + boundary_index.float() * safe_width
        distance = boundary_x - local_x

        valid_boundary = (
            (boundary_index >= 0)
            & (boundary_index < num_steps.unsqueeze(1))
            & (step_height.unsqueeze(1) < 0.0)
        )
        prediction_steps = max(
            int(
                getattr(
                    self.cfg.rewards,
                    "stair_up_predicted_impact_steps",
                    4,
                )
            ),
            1,
        )
        horizon = max(float(prediction_steps) * self.dt, self.dt)
        positive_velocity = torch.clamp(foot_vel_x, min=0.0)
        projected_distance = distance - positive_velocity * horizon
        time_to_face = torch.clamp(
            distance / positive_velocity.clamp(min=1e-4),
            min=0.0,
            max=horizon,
        )
        predicted_z = feet[:, :, 2] + foot_vel_z * time_to_face
        lookahead = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_preclearance_lookahead_m",
                    0.14,
                )
            ),
            1e-6,
        )
        approaching = (
            (distance >= -self._stair_foot_radius())
            & (projected_distance <= lookahead)
            & (positive_velocity > 0.0)
        )
        proximity_distance = torch.clamp(projected_distance, min=0.0)

        swing_force_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_up_preclearance_swing_force_threshold",
                3.0,
            )
        )
        swing = (
            self.contact_forces[:, self.feet_indices, 2]
            < swing_force_threshold
        )
        outer_height = -(
            boundary_index.float() + 1.0
        ) * step_height.unsqueeze(1)
        required_z = (
            self.env_origins[:, None, 2]
            + outer_height
            + self._stair_clearance_margin()
        )
        if getattr(
            self.cfg.rewards,
            "stair_clearance_uses_foot_surface",
            False,
        ):
            required_z += self._stair_foot_radius()

        height_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_preclearance_normalizer",
                    0.08,
                )
            ),
            1e-6,
        )
        velocity_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_predicted_impact_velocity_normalizer_mps",
                    0.50,
                )
            ),
            1e-6,
        )
        shortfall = torch.clamp(required_z - predicted_z, min=0.0)
        deficit = torch.clamp(
            shortfall / height_normalizer, min=0.0, max=2.0
        )
        speed = torch.square(
            torch.clamp(
                positive_velocity / velocity_normalizer,
                min=0.0,
                max=2.0,
            )
        )
        proximity = torch.square(
            torch.clamp(
                1.0 - proximity_distance / lookahead,
                min=0.0,
                max=1.0,
            )
        )
        ascent, _ = self._sensor_stair_reward_masks()
        active = (
            valid_boundary
            & approaching
            & swing
            & ascent.unsqueeze(1)
        )
        if getattr(
            self.cfg.rewards,
            "stair_up_predicted_impact_front_only",
            False,
        ):
            active = active & self.front_foot_reward_mask
        score = deficit * speed * proximity
        maximum = float(
            getattr(self.cfg.rewards, "stair_up_riser_huber_max", 6.0)
        )
        return torch.sum(torch.clamp(score, max=maximum) * active.float(), dim=1)

    def _reward_stair_up_riser_continued_push(self):
        """Penalize continued forward foot motion while the face is loaded."""
        contact, _, forward_velocity, _ = self._stair_up_contact_terms()
        deadband = float(
            getattr(
                self.cfg.rewards,
                "stair_contact_forward_velocity_deadband_mps",
                0.02,
            )
        )
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_contact_forward_velocity_normalizer_mps",
                    0.30,
                )
            ),
            1e-6,
        )
        score = torch.square(
            torch.clamp(
                (forward_velocity - deadband) / normalizer,
                min=0.0,
                max=2.0,
            )
        )
        return torch.sum(score * contact.float(), dim=1)

    def _reward_stair_up_riser_contact_persistence(self):
        """Penalize sustained riser loading after a short impact grace window.

        Continued-push velocity can be close to zero while a foot remains
        statically pressed into a riser.  The V6 score therefore uses only the
        consecutive contact duration and stays bounded.  Contact force and
        this counter are training-only reward signals, never actor inputs.
        """
        grace_steps = max(
            int(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_persistence_grace_steps",
                    2,
                )
            ),
            0,
        )
        ramp_steps = max(
            int(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_persistence_ramp_steps",
                    8,
                )
            ),
            1,
        )
        duration = torch.clamp(
            (
                self.stair_riser_contact_consecutive_steps.float()
                - float(grace_steps)
            )
            / float(ramp_steps),
            min=0.0,
            max=1.0,
        )
        ascent, _ = self._sensor_stair_reward_masks()
        return torch.sum(torch.square(duration), dim=1) * ascent.float()

    def _reward_stair_up_riser_contact_release(self):
        """Reward prompt unloading/lifting after a brief ascent riser contact."""
        ascent, _ = self._sensor_stair_reward_masks()
        return torch.sum(
            self.stair_riser_contact_release_score,
            dim=1,
        ) * ascent.float()

    def _reward_stair_up_restart_low_base(self):
        """Bounded low-body penalty during the post-pause ascent transient."""
        terrain_height = self._get_heights_at_world_points(
            self.root_states[:, :3].unsqueeze(1)
        ).squeeze(1)
        base_clearance = self.root_states[:, 2] - terrain_height
        target = float(
            getattr(
                self.cfg.rewards,
                "stair_restart_base_clearance_target_m",
                0.22,
            )
        )
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_restart_base_clearance_normalizer_m",
                    0.06,
                )
            ),
            1.0e-6,
        )
        deficit = torch.clamp(
            (target - base_clearance) / normalizer,
            min=0.0,
            max=1.0,
        )
        ascent, _ = self._sensor_stair_reward_masks()
        command_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_forward_command_threshold",
                0.02,
            )
        )
        restarting = (
            (self.stair_restart_steps_remaining > 0)
            & (self._nominal_commands()[:, 0] > command_threshold)
        )
        return torch.square(deficit) * ascent.float() * restarting.float()

    def _reward_stair_up_contact_clearance_recovery(self):
        """Reward bounded upward surface-clearance gain after a light touch."""
        active = self.stair_recovery_steps_remaining > 0
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_contact_clearance_gain_normalizer_m",
                    0.02,
                )
            ),
            1e-6,
        )
        gain = torch.clamp(
            self.stair_surface_clearance_gain / normalizer,
            min=0.0,
            max=1.0,
        )
        return torch.sum(gain * active.float(), dim=1)

    def _reward_stair_up_contact_lift_velocity(self):
        """Small bounded lift incentive during recovery; clearance remains primary."""
        active = self.stair_recovery_steps_remaining > 0
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_contact_lift_velocity_normalizer_mps",
                    0.30,
                )
            ),
            1e-6,
        )
        lift = torch.clamp(
            self.rigid_state[:, self.feet_indices, 9] / normalizer,
            min=0.0,
            max=1.0,
        )
        return torch.sum(lift * active.float(), dim=1)

    def _reward_stair_contact_action_smoothness(self):
        """Suppress target jumps and reversals during the recovery window."""
        active = torch.any(
            self.stair_recovery_steps_remaining > 0,
            dim=1,
        ).float()
        action_rate = torch.sum(
            torch.square(self.actions - self.last_actions),
            dim=1,
        )
        action_acceleration = torch.sum(
            torch.square(
                self.actions - 2.0 * self.last_actions + self.last_last_actions
            ),
            dim=1,
        )
        acceleration_weight = float(
            getattr(
                self.cfg.rewards,
                "stair_contact_action_acceleration_weight",
                0.5,
            )
        )
        return (
            action_rate + acceleration_weight * action_acceleration
        ) * active

    def _stair_clearance_margin(self):
        """Curriculum margin shared by dense and crossing-based ascent terms."""
        start = float(
            getattr(
                self.cfg.rewards,
                "stair_riser_clearance_margin_start",
                getattr(self.cfg.rewards, "stair_riser_clearance_margin", 0.04),
            )
        )
        final = float(
            getattr(
                self.cfg.rewards,
                "stair_riser_clearance_margin_final",
                getattr(self.cfg.rewards, "stair_riser_clearance_margin", start),
            )
        )
        steps = int(
            getattr(
                self.cfg.rewards,
                "stair_riser_clearance_curriculum_steps",
                0,
            )
        )
        progress = (
            1.0
            if steps <= 0
            else min(1.0, self.common_step_counter / float(steps))
        )
        return start + progress * (final - start)

    def _stair_up_preclearance_score(self):
        """Dense pre-contact penalty for a swing foot approaching a riser.

        The older sweep score becomes non-zero only after a foot segment has
        crossed the vertical face.  This score starts in front of that face so
        PPO can learn to lift before contact instead of only learning from a
        terminal failure.
        """
        feet = self.rigid_state[:, self.feet_indices, :3]
        foot_vel_x = self.rigid_state[:, self.feet_indices, 7]
        foot_vel_z = self.rigid_state[:, self.feet_indices, 9]
        step_width, step_height, platform_half, num_steps = (
            self._stair_tile_metadata()
        )
        safe_width = step_width.clamp(min=1e-6).unsqueeze(1)
        center = platform_half.unsqueeze(1)
        local_x = feet[:, :, 0] - self.env_origins[:, None, 0]
        progress = (local_x - center) / safe_width
        boundary_index = torch.floor(progress).long() + 1
        boundary_x = center + boundary_index.float() * safe_width
        distance = boundary_x - local_x

        valid_boundary = (
            (boundary_index >= 0)
            & (boundary_index < num_steps.unsqueeze(1))
            & (step_height.unsqueeze(1) < 0.0)
        )
        lookahead = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_preclearance_lookahead_m",
                    0.12,
                )
            ),
            1e-6,
        )
        prediction_steps = int(
            getattr(
                self.cfg.rewards,
                "stair_up_preclearance_prediction_steps",
                0,
            )
        )
        if prediction_steps > 0:
            horizon = max(float(prediction_steps) * self.dt, self.dt)
            positive_velocity = torch.clamp(foot_vel_x, min=0.0)
            projected_distance = distance - positive_velocity * horizon
            time_to_face = torch.clamp(
                distance / positive_velocity.clamp(min=1e-4),
                min=0.0,
                max=horizon,
            )
            predicted_z = feet[:, :, 2] + foot_vel_z * time_to_face
            approaching = (
                (distance >= -self._stair_foot_radius())
                & (projected_distance <= lookahead)
            )
            proximity_distance = torch.clamp(projected_distance, min=0.0)
        else:
            predicted_z = feet[:, :, 2]
            approaching = (
                (distance >= 0.0)
                & (distance <= lookahead)
                & (foot_vel_x > 0.0)
            )
            proximity_distance = distance
        swing_contact_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_up_preclearance_swing_force_threshold",
                3.0,
            )
        )
        swing = (
            self.contact_forces[:, self.feet_indices, 2]
            < swing_contact_threshold
        )

        outer_height = -(
            boundary_index.float() + 1.0
        ) * step_height.unsqueeze(1)
        required_z = (
            self.env_origins[:, None, 2]
            + outer_height
            + self._stair_clearance_margin()
        )
        if getattr(
            self.cfg.rewards,
            "stair_clearance_uses_foot_surface",
            False,
        ):
            required_z = required_z + self._stair_foot_radius()
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_preclearance_normalizer",
                    0.08,
                )
            ),
            1e-6,
        )
        shortfall = torch.clamp(required_z - predicted_z, min=0.0)
        # The term grows as the foot closes on the face and as its height
        # deficit increases.  It remains bounded so one foot cannot dominate
        # the complete reward vector.
        proximity = torch.square(
            torch.clamp(
                1.0 - proximity_distance / lookahead,
                min=0.0,
                max=1.0,
            )
        )
        deficit = torch.square(
            torch.clamp(shortfall / normalizer, min=0.0, max=1.0)
        )
        active = valid_boundary & approaching & swing
        if getattr(
            self.cfg.rewards,
            "stair_up_preclearance_front_only",
            False,
        ):
            active = active & self.front_foot_reward_mask
        return torch.sum(proximity * deficit * active.float(), dim=1)

    def _reward_stair_up_preclearance(self):
        ascent, _ = self._sensor_stair_reward_masks()
        return self._stair_up_preclearance_score() * ascent.float()

    def _reward_stair_up_lateral_alignment(self):
        ascent, _ = self._sensor_stair_reward_masks()
        lateral_scale = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_lateral_alignment_scale_m",
                    0.30,
                )
            ),
            1e-6,
        )
        local_y = self.root_states[:, 1] - self.env_origins[:, 1]
        if getattr(
            self.cfg.rewards,
            "stair_up_alignment_uses_bounded_huber",
            False,
        ):
            maximum = float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_alignment_huber_max",
                    4.0,
                )
            )
            lateral_position = self._bounded_huber_score(
                torch.abs(local_y) / lateral_scale, maximum
            )
            lateral_velocity = self._bounded_huber_score(
                torch.abs(self.base_lin_vel[:, 1]) / 0.50, maximum
            )
        else:
            lateral_position = torch.square(
                torch.clamp(torch.abs(local_y) / lateral_scale, max=1.0)
            )
            lateral_velocity = torch.square(
                torch.clamp(
                    torch.abs(self.base_lin_vel[:, 1]) / 0.50, max=1.0
                )
            )
        return (lateral_position + 0.5 * lateral_velocity) * ascent.float()

    def _reward_stair_up_yaw_alignment(self):
        ascent, _ = self._sensor_stair_reward_masks()
        forward = quat_apply(self.base_quat, self.forward_vec)
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        yaw_scale = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_yaw_alignment_scale_rad",
                    0.35,
                )
            ),
            1e-6,
        )
        normalized_yaw = torch.abs(wrap_to_pi(yaw)) / yaw_scale
        if getattr(
            self.cfg.rewards,
            "stair_up_alignment_uses_bounded_huber",
            False,
        ):
            score = self._bounded_huber_score(
                normalized_yaw,
                float(
                    getattr(
                        self.cfg.rewards,
                        "stair_up_alignment_huber_max",
                        4.0,
                    )
                ),
            )
        else:
            score = torch.square(torch.clamp(normalized_yaw, max=1.0))
        return score * ascent.float()

    def _reward_stair_up_corridor_violation(self):
        """Penalize large ascent-only lateral drift without actor navigation input."""
        ascent, _ = self._sensor_stair_reward_masks()
        local_y = torch.abs(
            self.root_states[:, 1] - self.env_origins[:, 1]
        )
        half_width = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_corridor_half_width_m",
                    0.40,
                )
            ),
            0.0,
        )
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_corridor_normalizer_m",
                    0.15,
                )
            ),
            1e-6,
        )
        excess = torch.clamp(local_y - half_width, min=0.0) / normalizer
        score = self._bounded_huber_score(
            excess,
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_alignment_huber_max",
                    4.0,
                )
            ),
        )
        return score * ascent.float()

    def _stair_riser_sweep_score(self):
        """Detect a foot segment crossing a forward-side procedural riser.

        Contact-force rewards miss light or one-frame glancing strikes.  The
        generated stair geometry is analytic, so interpolate every foot sweep
        at the crossed riser and require it to clear the higher adjacent tread.
        """
        current = self.rigid_state[:, self.feet_indices, :3]
        previous = self.last_feet_world_pos
        step_width, step_height, platform_half, num_steps = (
            self._stair_tile_metadata()
        )
        safe_width = step_width.clamp(min=1e-6).unsqueeze(1)
        center = platform_half.unsqueeze(1)
        previous_x = previous[:, :, 0] - self.env_origins[:, None, 0]
        current_x = current[:, :, 0] - self.env_origins[:, None, 0]
        previous_progress = (previous_x - center) / safe_width
        current_progress = (current_x - center) / safe_width
        delta_x = current_x - previous_x
        outward = delta_x > 1e-6
        inward = delta_x < -1e-6
        outward_boundary = torch.floor(previous_progress).long() + 1
        inward_boundary = torch.ceil(previous_progress).long() - 1
        boundary_index = torch.where(
            outward, outward_boundary, inward_boundary
        )
        crossed = (
            (outward & (current_progress >= boundary_index.float()))
            | (inward & (current_progress <= boundary_index.float()))
        )
        crossed &= boundary_index >= 0
        crossed &= boundary_index < num_steps.unsqueeze(1)
        crossed &= self.last_feet_position_valid.unsqueeze(1)
        crossed &= step_width.unsqueeze(1) > 0.0

        boundary_x = center + boundary_index.float() * safe_width
        safe_delta_x = torch.where(
            torch.abs(delta_x) > 1e-6,
            delta_x,
            torch.ones_like(delta_x),
        )
        interpolation = torch.clamp(
            (boundary_x - previous_x) / safe_delta_x,
            min=0.0,
            max=1.0,
        )
        # Avoid division by an exact zero on non-crossing feet before masking.
        interpolation = torch.where(
            torch.abs(delta_x) > 1e-6,
            interpolation,
            torch.zeros_like(interpolation),
        )
        crossing_z = previous[:, :, 2] + interpolation * (
            current[:, :, 2] - previous[:, :, 2]
        )
        crossing_y = (
            previous[:, :, 1]
            + interpolation * (current[:, :, 1] - previous[:, :, 1])
            - self.env_origins[:, None, 1]
        )
        lateral_margin = float(
            getattr(self.cfg.rewards, "stair_riser_lateral_margin", 0.10)
        )
        crossed &= torch.abs(crossing_y) <= torch.clamp(
            boundary_x - lateral_margin, min=0.0
        )

        inner_height = -boundary_index.float() * step_height.unsqueeze(1)
        outer_height = -(
            boundary_index.float() + 1.0
        ) * step_height.unsqueeze(1)
        higher_tread_z = self.env_origins[:, None, 2] + torch.maximum(
            inner_height, outer_height
        )
        clearance = self._stair_clearance_margin()
        if getattr(
            self.cfg.rewards,
            "stair_clearance_uses_foot_surface",
            False,
        ):
            clearance += self._stair_foot_radius()
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_riser_clearance_normalizer",
                    0.08,
                )
            ),
            1e-6,
        )
        shortfall = higher_tread_z + clearance - crossing_z
        risk = crossed & (shortfall > 0.0)
        severity = 1.0 + torch.square(
            torch.clamp(shortfall / normalizer, min=0.0, max=1.0)
        )
        return torch.sum(severity * risk.float(), dim=1)

    def _reward_stair_riser_sweep(self):
        ascent, descent = self._sensor_stair_reward_masks()
        return self._stair_riser_sweep_score() * (ascent | descent).float()

    def _reward_stair_up_riser_sweep(self):
        ascent, _ = self._sensor_stair_reward_masks()
        return self._stair_riser_sweep_score() * ascent.float()

    def _reward_stair_up_clean_crossing(self):
        """One-shot reward for an outward foot sweep that clears the full sphere."""
        current = self.rigid_state[:, self.feet_indices, :3]
        previous = self.last_feet_world_pos
        step_width, step_height, platform_half, num_steps = (
            self._stair_tile_metadata()
        )
        safe_width = step_width.clamp(min=1e-6).unsqueeze(1)
        center = platform_half.unsqueeze(1)
        previous_x = previous[:, :, 0] - self.env_origins[:, None, 0]
        current_x = current[:, :, 0] - self.env_origins[:, None, 0]
        previous_progress = (previous_x - center) / safe_width
        current_progress = (current_x - center) / safe_width
        delta_x = current_x - previous_x
        outward = delta_x > 1e-6
        boundary_index = torch.floor(previous_progress).long() + 1
        crossed = (
            outward
            & (current_progress >= boundary_index.float())
            & (boundary_index >= 0)
            & (boundary_index < num_steps.unsqueeze(1))
            & self.last_feet_position_valid.unsqueeze(1)
            & (step_height.unsqueeze(1) < 0.0)
            & (step_width.unsqueeze(1) > 0.0)
        )

        boundary_x = center + boundary_index.float() * safe_width
        interpolation = torch.clamp(
            (boundary_x - previous_x) / delta_x.clamp(min=1e-6),
            min=0.0,
            max=1.0,
        )
        crossing_z = previous[:, :, 2] + interpolation * (
            current[:, :, 2] - previous[:, :, 2]
        )
        crossing_y = (
            previous[:, :, 1]
            + interpolation * (current[:, :, 1] - previous[:, :, 1])
            - self.env_origins[:, None, 1]
        )
        lateral_margin = float(
            getattr(self.cfg.rewards, "stair_riser_lateral_margin", 0.10)
        )
        crossed &= torch.abs(crossing_y) <= torch.clamp(
            boundary_x - lateral_margin,
            min=0.0,
        )
        inner_height = -boundary_index.float() * step_height.unsqueeze(1)
        outer_height = -(
            boundary_index.float() + 1.0
        ) * step_height.unsqueeze(1)
        higher_tread_z = self.env_origins[:, None, 2] + torch.maximum(
            inner_height,
            outer_height,
        )
        required_center_z = higher_tread_z + self._stair_clearance_margin()
        if getattr(
            self.cfg.rewards,
            "stair_clearance_uses_foot_surface",
            False,
        ):
            required_center_z += self._stair_foot_radius()
        clean = crossed & (crossing_z >= required_center_z)
        ascent, _ = self._sensor_stair_reward_masks()
        return torch.sum(clean.float(), dim=1) * ascent.float()

    def _stair_tread_edge_score(self):
        """Penalize loaded feet landing too close to a tread edge."""
        feet = self.rigid_state[:, self.feet_indices, :3]
        step_width, _, platform_half, num_steps = self._stair_tile_metadata()
        safe_width = step_width.clamp(min=1e-6).unsqueeze(1)
        local_x = feet[:, :, 0] - self.env_origins[:, None, 0]
        progress = (local_x - platform_half.unsqueeze(1)) / safe_width
        fractional = progress - torch.floor(progress)
        edge_distance = torch.minimum(fractional, 1.0 - fractional) * safe_width
        on_stair = (
            (progress >= 0.0)
            & (progress < num_steps.unsqueeze(1).float())
            & (step_width.unsqueeze(1) > 0.0)
        )
        contact_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_tread_contact_force_threshold",
                3.0,
            )
        )
        loaded = self.contact_forces[:, self.feet_indices, 2] > contact_threshold
        margin = max(
            float(getattr(self.cfg.rewards, "stair_tread_edge_margin", 0.05)),
            1e-6,
        )
        risk = torch.square(
            torch.clamp((margin - edge_distance) / margin, min=0.0, max=1.0)
        )
        return torch.sum(risk * on_stair.float() * loaded.float(), dim=1)

    def _reward_stair_tread_edge_contact(self):
        ascent, descent = self._sensor_stair_reward_masks()
        return self._stair_tread_edge_score() * (ascent | descent).float()

    def _reward_stair_up_tread_edge_contact(self):
        ascent, _ = self._sensor_stair_reward_masks()
        return self._stair_tread_edge_score() * ascent.float()

    def _reward_stair_up_riser_impulse(self):
        """Policy-step horizontal impulse proxy for an ascent face strike."""
        contact, opposing_force, _, _ = self._stair_up_contact_terms()
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_riser_impulse_normalizer_ns",
                    0.40,
                )
            ),
            1.0e-6,
        )
        impulse = opposing_force * float(self.dt)
        maximum = float(
            getattr(self.cfg.rewards, "stair_up_riser_huber_max", 6.0)
        )
        score = self._bounded_huber_score(impulse / normalizer, maximum)
        return torch.sum(score * contact.float(), dim=1)

    def _reward_stair_up_landing_impact(self):
        """Penalize first-touch tread impulse and pre-touch downward speed."""
        ascent, _ = self._sensor_stair_reward_masks()
        step_width, _, platform_half, num_steps = self._stair_tile_metadata()
        safe_width = step_width.clamp(min=1.0e-6).unsqueeze(1)
        local_x = (
            self.rigid_state[:, self.feet_indices, 0]
            - self.env_origins[:, None, 0]
        )
        progress = (local_x - platform_half.unsqueeze(1)) / safe_width
        on_stair = (
            (progress >= 0.0)
            & (progress < num_steps.unsqueeze(1).float())
            & (step_width.unsqueeze(1) > 0.0)
        )
        force_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_tread_contact_force_threshold",
                3.0,
            )
        )
        vertical_force = torch.clamp(
            self.contact_forces[:, self.feet_indices, 2], min=0.0
        )
        loaded = vertical_force > force_threshold
        touchdown = loaded & ~self.last_stair_tread_contacts & on_stair
        self.last_stair_tread_contacts[:] = loaded

        impulse_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_landing_impulse_normalizer_ns",
                    1.50,
                )
            ),
            1.0e-6,
        )
        velocity_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_landing_velocity_normalizer_mps",
                    0.25,
                )
            ),
            1.0e-6,
        )
        impulse = vertical_force * float(self.dt) / impulse_normalizer
        downward_speed = torch.clamp(
            -self.last_feet_world_velocity[:, :, 2], min=0.0
        ) / velocity_normalizer
        downward_speed = torch.where(
            self.last_feet_velocity_valid.unsqueeze(1),
            downward_speed,
            torch.zeros_like(downward_speed),
        )
        score = self._bounded_huber_score(
            impulse + downward_speed,
            float(getattr(self.cfg.rewards, "stair_up_landing_huber_max", 6.0)),
        )
        return torch.sum(score * touchdown.float(), dim=1) * ascent.float()

    def _reward_stair_up_action_smoothness(self):
        """Penalize first- and second-order target changes throughout ascent."""
        ascent, _ = self._sensor_stair_reward_masks()
        rate = torch.sum(torch.square(self.actions - self.last_actions), dim=1)
        acceleration = torch.sum(
            torch.square(
                self.actions - 2.0 * self.last_actions + self.last_last_actions
            ),
            dim=1,
        )
        weight = float(
            getattr(
                self.cfg.rewards,
                "stair_up_action_acceleration_weight",
                0.50,
            )
        )
        return (rate + weight * acceleration) * ascent.float()

    def _reward_stair_up_base_vertical_acceleration(self):
        """Bound vertical body acceleration for gentle stair traversal."""
        ascent, _ = self._sensor_stair_reward_masks()
        normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_up_base_vertical_acc_normalizer_mps2",
                    15.0,
                )
            ),
            1.0e-6,
        )
        acceleration = torch.abs(
            (self.root_states[:, 9] - self.last_root_vel[:, 2])
            / float(self.dt)
        )
        return torch.square(
            torch.clamp(acceleration / normalizer, min=0.0, max=3.0)
        ) * ascent.float()

    def _stair_landing_impact_score(self):
        """Per-environment vertical-loading score for feet off the platform."""
        vertical_force = torch.clamp(
            self.contact_forces[:, self.feet_indices, 2],
            min=0.0,
        )
        force_threshold = float(
            getattr(
                self.cfg.rewards,
                "stair_down_landing_force_threshold",
                70.0,
            )
        )
        force_normalizer = max(
            float(
                getattr(
                    self.cfg.rewards,
                    "stair_down_landing_force_normalizer",
                    80.0,
                )
            ),
            1e-6,
        )
        per_foot = torch.square(
            torch.clamp(
                torch.clamp(
                    vertical_force - force_threshold,
                    min=0.0,
                )
                / force_normalizer,
                max=1.0,
            )
        )
        per_foot *= self._feet_in_stair_zone().float()
        return torch.sum(per_foot, dim=1)

    def _reward_stair_up_torque(self):
        """Ascent-only joint-effort penalty.

        ``torques`` and ``torque_limits`` are terrain-agnostic, so raising them
        to make ascent gentler also taxes descent, which legitimately needs the
        torque to absorb the drop.  V5 raised the global terms and forward
        descent collapsed from 99 % to 30 %.  These two ascent-masked terms let
        the two directions be tuned independently.
        """
        ascent, _ = self._sensor_stair_reward_masks()
        return torch.sum(torch.square(self.torques), dim=1) * ascent.float()

    def _reward_stair_up_torque_limits(self):
        """Ascent-only penalty for torque past the soft limit.

        Costs nothing during normal effort and only bites at saturation, which
        is where V4 and V5 both sat: joint torque P95 was exactly 24.00 N*m,
        the URDF thigh/calf ceiling, against 17.9 for the Aug19 baseline.
        """
        ascent, _ = self._sensor_stair_reward_masks()
        excess = (
            torch.abs(self.torques)
            - self.torque_limits * self.cfg.rewards.soft_torque_limit
        ).clip(min=0.0)
        return torch.sum(excess, dim=1) * ascent.float()

    def _reward_stair_down_landing_impact(self):
        """Penalize hard vertical foot loading during visible forward descent."""
        _, descent = self._sensor_stair_reward_masks()
        return self._stair_landing_impact_score() * descent.float()

    def _reward_stand_still(self):
        """Penalize joint-position error after a zero command has settled."""
        joint_error = self.dof_pos - self.default_dof_pos
        error_clip = float(getattr(self.cfg.rewards, "stand_pose_error_clip", 0.7))
        joint_error = torch.clamp(joint_error, -error_clip, error_clip)
        loss_type = getattr(self.cfg.rewards, "stand_pose_loss", None)
        if loss_type == "smooth_l1":
            delta = max(
                float(getattr(self.cfg.rewards, "stand_pose_huber_delta", 0.08)),
                1.0e-6,
            )
            abs_error = torch.abs(joint_error)
            per_joint_error = torch.where(
                abs_error < delta,
                0.5 * torch.square(joint_error) / delta,
                abs_error - 0.5 * delta,
            )
        elif loss_type == "l2" or getattr(self.cfg.rewards, "stand_pose_quadratic", False):
            per_joint_error = torch.square(joint_error)
        elif loss_type in (None, "l1"):
            per_joint_error = torch.abs(joint_error)
        else:
            raise ValueError(f"Unsupported stand_pose_loss: {loss_type}")
        pose_error = torch.sum(
            per_joint_error * self.stand_pose_joint_weights, dim=1
        )
        return pose_error * self._stand_reward_weight()

    def _standing_command_mask(self):
        if getattr(self.cfg.commands, "full_command_standing_check", False):
            command = self.commands[:, :3]
        else:
            command = self.commands[:, :2]
        threshold = float(getattr(self.cfg.commands, "standing_command_threshold", 0.1))
        return torch.norm(command, dim=1) < threshold

    def _update_stand_command_time(self):
        standing = self._standing_command_mask()
        self.stand_command_time = torch.where(
            standing,
            self.stand_command_time + self.dt,
            torch.zeros_like(self.stand_command_time),
        )

    def _stand_reward_weight(self):
        standing = self._standing_command_mask()
        delay = float(getattr(self.cfg.rewards, "stand_reward_delay_s", 0.0))
        ramp = float(getattr(self.cfg.rewards, "stand_reward_ramp_s", 0.0))
        if delay <= 0.0 and ramp <= 0.0:
            return standing.float()
        if ramp <= 0.0:
            return (standing & (self.stand_command_time >= delay)).float()
        weight = torch.clamp((self.stand_command_time - delay) / ramp, 0.0, 1.0)
        return weight * standing.float()

    def _reward_stand_foot_contact(self):
        """Penalize standing feet whose vertical contact force is too small."""
        min_force = float(getattr(self.cfg.rewards, "stand_min_foot_force", 5.0))
        if min_force <= 0.0:
            return torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        vertical_force = torch.clamp(
            self.contact_forces[:, self.feet_indices, 2], min=0.0
        )
        normalized_deficit = torch.clamp(
            (min_force - vertical_force) / min_force, min=0.0
        )
        contact_error = torch.sum(torch.square(normalized_deficit), dim=1)
        return contact_error * self._stand_reward_weight()

    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)

    def _reward_feet_force_symmetry(self):
        # Penalize uneven vertical contact force distribution across the four feet during standing.
        # Discourages the robot from offloading weight asymmetrically onto 3 legs.
        fz = self.contact_forces[:, self.feet_indices, 2].clip(min=0.)  # (N, 4)
        mean_fz = fz.mean(dim=1, keepdim=True)
        variance = torch.mean((fz - mean_fz) ** 2, dim=1)
        if getattr(self.cfg.commands, "full_command_standing_check", False):
            command = self.commands[:, :3]
        else:
            command = self.commands[:, :2]
        threshold = float(getattr(self.cfg.commands, "standing_command_threshold", 0.1))
        is_standing = (torch.norm(command, dim=1) < threshold)
        return variance * is_standing

    def _reward_feet_lateral_distance(self):
        # Penalize left-right foot spacing that is wider/narrower than target while moving.
        if len(getattr(self, "feet_lateral_pair_ids", [])) == 0:
            return torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

        num_feet = self.feet_indices.shape[0]
        feet_pos = self.rigid_state[:, self.feet_indices, :3]
        feet_pos_rel = feet_pos - self.root_states[:, :3].unsqueeze(1)
        feet_pos_base = quat_rotate_inverse(
            self.base_quat.unsqueeze(1).repeat(1, num_feet, 1).reshape(-1, 4),
            feet_pos_rel.reshape(-1, 3),
        ).view(self.num_envs, num_feet, 3)

        target_width = float(getattr(self.cfg.rewards, "target_feet_lateral_distance", 0.30))
        err = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        for left_id, right_id in self.feet_lateral_pair_ids:
            width = torch.abs(feet_pos_base[:, left_id, 1] - feet_pos_base[:, right_id, 1])
            err += torch.square(width - target_width)

        cmd_threshold = float(getattr(self.cfg.rewards, "feet_lateral_distance_cmd_threshold", 0.1))
        moving = (torch.norm(self.commands[:, :2], dim=1) > cmd_threshold).float()
        return err * moving

    def _get_command_segment_displacement(self):
        """Return displacement in the heading frame captured at command resampling."""
        delta = self.root_states[:, :2] - self.command_start_pos
        cos_heading = torch.cos(self.command_start_heading)
        sin_heading = torch.sin(self.command_start_heading)
        forward = cos_heading * delta[:, 0] + sin_heading * delta[:, 1]
        lateral = -sin_heading * delta[:, 0] + cos_heading * delta[:, 1]
        return forward, lateral

    def _reward_lateral_drift(self):
        # Pure x commands should not move sideways; pure y commands should not move forward.
        forward, lateral = self._get_command_segment_displacement()
        max_drift = float(getattr(self.cfg.rewards, "max_lateral_drift", 0.60))
        lateral_error = torch.clamp(lateral, min=-max_drift, max=max_drift)
        if not getattr(self.cfg.rewards, "command_gate_drift_rewards", False):
            return self._drift_loss(lateral_error, "lateral")

        threshold = float(self.cfg.rewards.drift_command_threshold)
        nominal_commands = self._nominal_commands()
        pure_x = (
            (torch.abs(nominal_commands[:, 0]) > threshold)
            & (torch.abs(nominal_commands[:, 1]) <= threshold)
            & (torch.abs(nominal_commands[:, 2]) <= threshold)
        )
        pure_y = (
            (torch.abs(nominal_commands[:, 1]) > threshold)
            & (torch.abs(nominal_commands[:, 0]) <= threshold)
            & (torch.abs(nominal_commands[:, 2]) <= threshold)
        )
        forward_error = torch.clamp(forward, min=-max_drift, max=max_drift)
        return self._drift_loss(lateral_error, "lateral") * pure_x.float() + self._drift_loss(forward_error, "lateral") * pure_y.float()

    def _drift_loss(self, error, drift_type):
        loss_type = getattr(self.cfg.rewards, f"{drift_type}_drift_loss", "l2")
        if loss_type == "l2":
            return torch.square(error)
        if loss_type == "l1":
            return torch.abs(error)
        if loss_type == "smooth_l1":
            delta = max(
                float(getattr(self.cfg.rewards, f"{drift_type}_drift_huber_delta")),
                1.0e-6,
            )
            abs_error = torch.abs(error)
            return torch.where(
                abs_error < delta,
                0.5 * torch.square(error) / delta,
                abs_error - 0.5 * delta,
            )
        raise ValueError(f"Unsupported {drift_type}_drift_loss: {loss_type}")

    def _reward_heading_drift(self):
        # Hold the heading at the start of each translation command segment.
        forward = quat_apply(self.base_quat, self.forward_vec)
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        heading_error = wrap_to_pi(heading - self.command_start_heading)
        max_drift = float(getattr(self.cfg.rewards, "max_heading_drift", 0.70))
        heading_error = torch.clamp(heading_error, min=-max_drift, max=max_drift)
        drift = self._drift_loss(heading_error, "heading")
        if getattr(self.cfg.rewards, "command_gate_drift_rewards", False):
            threshold = float(self.cfg.rewards.drift_command_threshold)
            nominal_commands = self._nominal_commands()
            hold_heading = (
                (torch.norm(nominal_commands[:, :2], dim=1) > threshold)
                & (torch.abs(nominal_commands[:, 2]) <= threshold)
            )
            drift *= hold_heading.float()
        return drift

    def _reward_stair_heading_hold(self):
        """Heading drift on stair tiles only, on top of the global term.

        A blind robot that turns on a staircase walks off its side; stair
        commands carry zero yaw rate, so the heading at the start of the
        command segment is the one to keep.
        """
        if not hasattr(self, "terrain_stair_mask"):
            return torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        on_stairs = self.terrain_stair_mask[self.terrain_levels, self.terrain_types]
        return self._reward_heading_drift() * on_stairs.float()

    def _reward_translation_yaw_rate(self):
        # Penalize residual yaw motion while the nominal command is pure translation.
        threshold = float(self.cfg.rewards.drift_command_threshold)
        nominal_commands = self._nominal_commands()
        hold_heading = (
            (torch.norm(nominal_commands[:, :2], dim=1) > threshold)
            & (torch.abs(nominal_commands[:, 2]) <= threshold)
        )
        return torch.square(self.base_ang_vel[:, 2]) * hold_heading.float()

    def _reward_turn_position_drift(self):
        # Pure yaw commands should rotate around the command-segment start position.
        threshold = float(self.cfg.rewards.drift_command_threshold)
        nominal_commands = self._nominal_commands()
        pure_turn = (
            (torch.norm(nominal_commands[:, :2], dim=1) <= threshold)
            & (torch.abs(nominal_commands[:, 2]) > threshold)
        )
        displacement = torch.norm(self.root_states[:, :2] - self.command_start_pos, dim=1)
        max_drift = float(getattr(self.cfg.rewards, "max_turn_position_drift", 0.50))
        displacement = torch.clamp(displacement, max=max_drift)
        return torch.square(displacement) * pure_turn.float()

    def _reward_turn_linear_velocity(self):
        # Pure yaw commands should not produce sustained planar translation.
        threshold = float(self.cfg.rewards.drift_command_threshold)
        nominal_commands = self._nominal_commands()
        pure_turn = (
            (torch.norm(nominal_commands[:, :2], dim=1) <= threshold)
            & (torch.abs(nominal_commands[:, 2]) > threshold)
        )
        linear_speed = torch.norm(self.base_lin_vel[:, :2], dim=1)
        max_speed = float(getattr(self.cfg.rewards, "turn_linear_velocity_max", 1.0))
        linear_speed = torch.clamp(linear_speed, max=max_speed)
        return torch.square(linear_speed) * pure_turn.float()

    def _reward_feet_slip(self):
        # Penalize horizontal foot velocity only while the foot carries contact force.
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        feet_speed = torch.norm(self.rigid_state[:, self.feet_indices, 7:9], dim=2)
        max_speed = float(getattr(self.cfg.rewards, "feet_slip_max_speed", 1.0))
        feet_speed = torch.clamp(feet_speed, max=max_speed)
        return torch.sum(torch.square(feet_speed) * contact.float(), dim=1)

    def _get_phase(self):
        cycle_time = self.cfg.rewards.cycle_time
        phase = (self.episode_length_buf * self.dt) % cycle_time / cycle_time
        return phase

    def _get_gait_phase(self):
        # returns float mask: 1 = stance, 0 = swing (diagonal trot: FL+RR vs FR+RL)
        phase = self._get_phase()
        stance_mask = torch.zeros((self.num_envs, 2), device=self.device)
        stance_mask[:, 0] = phase < 0.5   # FL+RR in stance
        stance_mask[:, 1] = phase >= 0.5  # FR+RL in stance
        return stance_mask

    def _reward_feet_clearance(self):
        # Encourage appropriate foot lift during swing phase (only when moving)
        # feet_indices order assumed: [FL, FR, RL, RR]
        feet_pos = self.rigid_state[:, self.feet_indices, :3]
        foot_height_offset = float(getattr(self.cfg.rewards, "foot_height_offset", 0.02))
        if getattr(self.cfg.rewards, "feet_clearance_local_terrain", False):
            terrain_z = self._get_heights_at_world_points(feet_pos)
            feet_z = feet_pos[:, :, 2] - terrain_z - foot_height_offset
        else:
            feet_z = feet_pos[:, :, 2] - foot_height_offset
        # feet order: [FL(0), FR(1), RL(2), RR(3)]
        # trot diagonal pairs: FL+RR (phase<0.5 stance), FR+RL (phase>=0.5 stance)
        left_feet_height  = feet_z[:, ::3]   # FL(0), RR(3) -> diagonal pair 1
        right_feet_height = feet_z[:, 1:3]   # FR(1), RL(2) -> diagonal pair 2

        swing_mask = 1 - self._get_gait_phase()   # (N, 2): 1 where swinging
        phase = self._get_phase()
        target_height = (torch.abs(torch.sin(2 * torch.pi * phase))
                         * self.cfg.rewards.target_foot_height).unsqueeze(1).repeat(1, 2)

        rew  = torch.exp(-torch.sum(torch.abs(left_feet_height  - target_height)
                                    * swing_mask[:, 0].unsqueeze(1).repeat(1, 2), dim=1) * 10)
        rew += torch.exp(-torch.sum(torch.abs(right_feet_height - target_height)
                                    * swing_mask[:, 1].unsqueeze(1).repeat(1, 2), dim=1) * 10)
        if getattr(self.cfg.rewards, "feet_clearance_symmetric_pairs", False):
            # The clock above fixes which diagonal swings first (FR+RL in the
            # first half cycle), a left-right asymmetric target a policy can
            # only meet by always leading with the same pair.  Scoring the
            # swapped assignment too and keeping the better one leaves the
            # period and lift profile unchanged and the reward mirror-invariant.
            swapped  = torch.exp(-torch.sum(torch.abs(left_feet_height  - target_height)
                                            * swing_mask[:, 1].unsqueeze(1).repeat(1, 2), dim=1) * 10)
            swapped += torch.exp(-torch.sum(torch.abs(right_feet_height - target_height)
                                            * swing_mask[:, 0].unsqueeze(1).repeat(1, 2), dim=1) * 10)
            rew = torch.maximum(rew, swapped)
        return rew * (torch.norm(self.commands[:, :3], dim=1) > 0.1)
