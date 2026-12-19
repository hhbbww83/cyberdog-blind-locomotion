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

from .base_config import BaseConfig

class LeggedRobotCfg(BaseConfig):
    class env:
        num_envs = 512

        # ---------------- history stacking ----------------
        frame_stack = 5          # actor history length (T)
        c_frame_stack = 5        # privileged/critic history length (T_critic)

        # ---------------- single-frame dimensions ----------------
        # actor obs in your legged_robot.py:
        #   ang_vel(3) + gravity(3) + commands(3) + dof_pos(12) + dof_vel(12) + actions(12) = 45
        num_single_obs = 45

        # privileged obs in your legged_robot.py:
        #   base_lin_vel(3) + actor_single(45) = 48
        #   + terrain heights if measure_heights=True: 17 * 11 = 187
        #   + active DR params for Cyberdog with 17 rigid bodies:
        #     ground_friction(1)+joint_friction(12)+added_mass(1)
        #     +link_mass(16)+body_com(51)+body_inertia(51)
        #     +livox_mass/com/inertia(7)+livox_bracket_mass/com/inertia(7)
        #     +kp_factor(12)+kd_factor(12)+motor_zero_offset(12) = 182
        num_height_points = 187
        single_num_privileged_obs = 48 + num_height_points + 182  # = 417 when measure_heights=True

        # ---------------- stacked dimensions (what networks see) ----------------
        num_observations = frame_stack * num_single_obs
        num_privileged_obs = c_frame_stack * single_num_privileged_obs

        num_actions = 12
        env_spacing = 3.  # not used with heightfields/trimeshes
        send_timeouts = True # send time out information to the algorithm
        episode_length_s = 20 # episode length in seconds
        # optional warmup steps before contact-based termination can trigger
        min_episode_length_steps = 0



    class terrain:
        mesh_type = 'trimesh' # "heightfield" # none, plane, heightfield or trimesh
        horizontal_scale = 0.1 # [m]
        vertical_scale = 0.005 # [m]
        border_size = 25 # [m]
        curriculum = True
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        # rough terrain only:
        measure_heights = True
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False # select a unique terrain type and pass all arguments
        terrain_kwargs = None # Dict of arguments for selected terrain
        max_init_terrain_level = 5 # starting curriculum state
        terrain_length = 8.
        terrain_width = 8.
        num_rows= 10 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.1, 0.1, 0.35, 0.25, 0.2]
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces

    class commands:
        curriculum = False
        max_curriculum = 1.
        num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10. # time before command are changed[s]
        heading_command = True # if true: compute ang vel command from heading error
        class ranges:
            lin_vel_x = [-1.0, 1.0] # min max [m/s]
            lin_vel_y = [-1.0, 1.0]   # min max [m/s]
            ang_vel_yaw = [-1, 1]    # min max [rad/s]
            heading = [-3.14, 3.14]

    class init_state:
        pos = [0.0, 0.0, 1.] # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = { # target angles when action = 0.0
            "joint_a": 0.,
            "joint_b": 0.}

    class control:
        control_type = 'P' # P: position, V: velocity, T: torques
        # PD Drive parameters:
        stiffness = {'joint_a': 10.0, 'joint_b': 15.}  # [N*m/rad]
        damping = {'joint_a': 1.0, 'joint_b': 1.5}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.5
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset:
        file = ""
        name = "legged_robot"  # actor name
        foot_name = "None" # name of the feet bodies, used to index body state and contact force tensors
        penalize_contacts_on = []
        terminate_after_contacts_on = []
        # contact-force threshold for terminate_after_contacts_on bodies
        termination_force_threshold = 1.0
        disable_gravity = False
        collapse_fixed_joints = True # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
        fix_base_link = False # fixe the base of the robot
        default_dof_drive_mode = 3 # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 effort)
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        replace_cylinder_with_capsule = True # replace collision cylinders with capsules, leads to faster/more stable simulation
        flip_visual_attachments = True # Some .obj meshes must be flipped from y-up to z-up

        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.0072115 # gear_ratio² × I_rotor_spin = 81 × 8.9031e-5
        thickness = 0.01

    class domain_rand:
        randomize_friction = True
        friction_range = [0.2, 1.2]
        randomize_base_mass = True
        added_mass_range = [-0.5, 1.0]
        randomize_livox_avia_mass = True
        livox_avia_link_name = "livox_avia_link"
        livox_avia_fallback_body_name = "trunk"  # used when fixed joints collapse the Livox link
        livox_avia_use_fallback_when_collapsed = True
        livox_avia_added_mass_range = [0.01, 0.3]
        min_livox_avia_mass = 0.01
        randomize_livox_avia_com = True
        livox_avia_com_range = {
            "x": [-0.02, 0.02],
            "y": [-0.02, 0.02],
            "z": [-0.02, 0.02],
        }
        randomize_livox_avia_inertia = True
        livox_avia_inertia_scale_range = [0.8, 1.2]
        randomize_livox_mount_bracket_mass = True
        livox_mount_bracket_link_name = "livox_mount_bracket_link"
        livox_mount_bracket_fallback_body_name = "trunk"  # used when fixed joints collapse the bracket link
        livox_mount_bracket_use_fallback_when_collapsed = True
        livox_mount_bracket_added_mass_range = [0.002, 0.06]
        min_livox_mount_bracket_mass = 0.002
        randomize_livox_mount_bracket_com = True
        livox_mount_bracket_com_range = {
            "x": [-0.02, 0.02],
            "y": [-0.02, 0.02],
            "z": [-0.02, 0.02],
        }
        randomize_livox_mount_bracket_inertia = True
        livox_mount_bracket_inertia_scale_range = [0.8, 1.2]
        randomize_link_mass = True
        link_mass_range = [0.9, 1.1]  # multiplicative scale per link (excl. trunk)
        push_robots = True
        push_interval_s = 10  #10
        max_push_vel_xy = 1.0

        randomize_com = True
        com_range = {
            "x": [-0.08, 0.08],
            "y": [-0.08, 0.08],
            "z": [-0.08, 0.08],
        }

        randomize_inertia = True
        inertia_scale_range = [0.8, 1.2]

        randomize_Kp_factor = True
        Kp_factor_range = [0.8, 1.2]

        randomize_Kd_factor = True
        Kd_factor_range = [0.8, 1.2]

        randomize_motor_strength = False
        motor_strength_range = [0.9, 1.0]

        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.035, 0.035]  # [rad], motor angle calibration offset

        randomize_joint_friction = True
        joint_friction_range = [0.01, 0.2]



    class rewards:
        class scales:
            # locomotion + stable standing
            termination = 0.0
            is_alive = 0.2
            is_terminated = -2.0
            tracking_lin_vel = 2.0
            tracking_ang_vel = 1.5
            lin_vel_z = -2.0
            ang_vel_xy = -0.1
            orientation = -1.0
            torques = -0.00001
            dof_vel = 0
            dof_acc = -1.0e-6
            base_height = -4.0
            #feet_air_time =  1.0
            collision = -1.5
            feet_stumble = -0.0
            action_rate = -0.05
            stand_still = -1.2
            feet_lateral_distance = -6.0

        only_positive_rewards = False # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.15 # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 0.9 # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.9
        base_height_target = 0.30
        max_contact_force = 100. # forces above this value are penalized
        cycle_time = 0.5          # [s] trot gait cycle period
        target_foot_height = 0.10 # [m] peak foot clearance during swing
        target_feet_lateral_distance = 0.3 # [m] target left-right stance width in base frame
        feet_lateral_distance_cmd_threshold = 0.1

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        clip_observations = 100.0
        clip_actions = 100.0

    class noise:
        add_noise = True
        noise_level = 1.0 # scales other values
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1

    # viewer camera:
    class viewer:
        ref_env = 0
        pos = [10, 0, 6]  # [m]
        lookat = [11., 5, 3.]  # [m]

    class sim:
        dt =  0.005
        substeps = 1
        gravity = [0., 0. ,-9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4
            num_velocity_iterations = 0
            contact_offset = 0.01  # [m]
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.5 #0.5 [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23 #2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = 2 # 0: never, 1: last sub-step, 2: all sub-steps (default=2)

class LeggedRobotCfgPPO(BaseConfig):
    seed = 1
    runner_class_name = 'OnPolicyRunner'
    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid

    class algorithm:
        # training params
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4 # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 1.e-3 #5.e-4
        schedule = 'adaptive' # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.

    class runner:
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24 # per iteration
        max_iterations = 1500 # number of policy updates

        # logging
        save_interval = 50 # check for potential saves every this many iterations
        experiment_name = 'test'
        run_name = ''
        # load and resume
        resume = False
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt
