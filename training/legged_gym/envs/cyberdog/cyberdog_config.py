import math

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class CyberdogRoughCfg( LeggedRobotCfg ):

    class env( LeggedRobotCfg.env ):
        num_envs = 4096
        # keep a short warmup window to avoid immediate reset spikes after respawn
        min_episode_length_steps = 25

        # history stacking
        frame_stack = 5
        c_frame_stack = 5

        # single-frame dims
        num_single_obs = 45
        # privileged single-frame breakdown:
        #   base_lin_vel(3) + actor_single(45) + heights(187)            = 235
        #   + DR params:
        #     ground_friction(1)+joint_friction(12)+added_mass(1)
        #     +link_mass(16)+body_com(51)+body_inertia(51)
        #     +livox_mass/com/inertia(7)+livox_bracket_mass/com/inertia(7)
        #     +kp_factor(12)+kd_factor(12)+motor_zero_offset(12)          = +182
        #   total                                                         = 417
        single_num_privileged_obs = 417

        # stacked dims
        num_observations = frame_stack * num_single_obs
        num_privileged_obs = c_frame_stack * single_num_privileged_obs  # 5*417=2085


    class terrain( LeggedRobotCfg.terrain ):
        mesh_type = 'trimesh'
        border_size = 15 # [m] 边界大小
        curriculum = True
        max_init_terrain_level = 3
        command_aligned_curriculum = True
        curriculum_min_expected_distance = 2.0
        curriculum_move_up_progress = 0.80
        curriculum_move_down_progress = 0.55
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete, stepping stones]
        terrain_proportions = [0.15, 0.15, 0.30, 0.30, 0.10, 0.0]
        # terrain_proportions = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0] # 上楼梯
        num_rows = 10 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        # measured_points_x = [-1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] # 测量点的x位置 1.4mx2.0m rectangle (without center line)
        # measured_points_y = [-0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] # 测量点的y位置

    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.38] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 1.0,   # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'RR_thigh_joint': 1.0,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

    class sim( LeggedRobotCfg.sim ):
        dt = 0.005  # 200 Hz physics, four steps per 50 Hz action

    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'hip': 30.0, 'thigh': 30.0, 'calf': 30.0}  # [N*m/rad]
        damping = {'hip': 2.5, 'thigh': 2.5, 'calf': 2.5}       # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        hip_action_scale = 0.125
        decimation = 4

    class domain_rand( LeggedRobotCfg.domain_rand ):
        friction_range = [0.3, 1.2]
        com_range = {
            "x": [-0.03, 0.03],
            "y": [-0.03, 0.03],
            "z": [-0.02, 0.02],
        }
        inertia_scale_range = [0.9, 1.1]
        Kp_factor_range = [0.9, 1.1]
        Kd_factor_range = [0.9, 1.1]
        joint_friction_range = [0.01, 0.2]
        push_robots = True
        push_interval_s = 12
        max_push_vel_xy = 0.8
        randomize_link_mass = True
        link_mass_range = [0.9, 1.1]  # multiplicative scale per leg link (excl. trunk)

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/../assets/urdf/cyberdog.urdf'
        name = "cyberdog"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["trunk"]
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        # trunk contact reset threshold (larger than default 1.0 to reduce false positives)
        termination_force_threshold = 3.0
        # flip_visual_attachments = False

    class commands( LeggedRobotCfg.commands ):
        # Expand each pure command axis independently. Mixed and standing
        # samples do not contribute to the curriculum score.
        curriculum = True
        omnidirectional_curriculum = True
        axis_specific_curriculum = True
        curriculum_threshold = 0.72
        curriculum_thresholds = {
            "lin_vel_x": 0.72,
            "lin_vel_y": 0.74,
            "ang_vel_yaw": 0.76,
        }
        curriculum_min_episodes = 64
        curriculum_min_axis_samples = 65536
        curriculum_success_windows = 5
        curriculum_steps = {
            "lin_vel_x": 0.10,
            "lin_vel_y": 0.10,
            "ang_vel_yaw": 0.10,
        }

        # Explicit modes cover the complete envelope without over-sampling
        # simultaneous high-speed x/y/yaw corners.
        structured_sampling = True
        stand_probability = 0.20
        forward_probability = 0.31
        lateral_probability = 0.22
        yaw_probability = 0.17
        # Remaining probability (0.10) uses bounded mixed commands.
        limit_mixed_commands = True
        mixed_command_normalized_limit = 1.0

        # Stratify pure-axis magnitudes and retain a small global backward bias.
        # Stair traversal is balanced separately because both ascent and descent
        # must be represented equally.
        low_speed_probability = 0.35
        low_speed_x_range = [0.25, 0.55]
        low_speed_y_range = [0.20, 0.50]
        low_speed_yaw_range = [0.20, 0.50]
        backward_fraction = 0.55
        stair_backward_fraction = 0.50

        # Stair cells predominantly receive sustained signed x commands. The
        # hold time is chosen from a target travel distance, so low-speed
        # commands reach the stairs without making high-speed holds excessive.
        terrain_aware_sampling = True
        stair_stand_probability = 0.15
        stair_forward_probability = 0.80
        stair_mixed_lateral_scale = 0.20
        stair_mixed_yaw_scale = 0.20
        adaptive_stair_resampling = True
        stair_target_command_distance = 5.0
        stair_resampling_time_min = 4.0
        stair_resampling_time_max = 10.0

        command_deadzone = 0.05
        apply_yaw_deadzone = True
        full_command_standing_check = True
        standing_command_threshold = 0.05

        # Do not use a world-frame heading navigator.  The policy receives the
        # sampled/direct yaw-rate command unchanged, matching deployment
        # without an external global-yaw correction loop.
        translation_heading_hold = False
        heading_hold_kp = 1.0
        heading_hold_max_yaw_rate = 0.4
        heading_hold_deadband = 0.01
        heading_hold_linear_threshold = 0.10
        heading_hold_yaw_threshold = 0.05

        max_curriculum = 1.5
        heading_command = False
        resampling_time = 8.0
        class ranges( LeggedRobotCfg.commands.ranges ):
            lin_vel_x = [-0.5, 0.5]       # initial range [m/s]
            lin_vel_y = [-0.3, 0.3]       # initial range [m/s]
            ang_vel_yaw = [-0.3, 0.3]     # initial range [rad/s]
            heading = [-3.14, 3.14]

        class final_ranges:
            lin_vel_x = [-1.5, 1.5]
            lin_vel_y = [-1.0, 1.0]
            ang_vel_yaw = [-1.0, 1.0]

    class normalization( LeggedRobotCfg.normalization ):
        # Diagnostics3 stays below this range while diagnostics2 produced
        # catastrophic unbounded actions. Deployment must use the same clip.
        clip_actions = 6.0

    class rewards(LeggedRobotCfg.rewards):
        tracking_sigma = 0.18
        base_height_target = 0.30
        cycle_time = 0.5
        target_foot_height = 0.20
        feet_clearance_local_terrain = True
        foot_height_offset = 0.02
        target_feet_lateral_distance = 0.3
        feet_lateral_distance_cmd_threshold = 0.1
        command_gate_drift_rewards = True
        drift_command_threshold = 0.05
        lateral_drift_loss = 'smooth_l1'
        lateral_drift_huber_delta = 0.10
        heading_drift_loss = 'smooth_l1'
        heading_drift_huber_delta = 0.05
        max_lateral_drift = 1.00
        max_heading_drift = 1.00
        max_turn_position_drift = 1.00
        turn_linear_velocity_max = 1.00
        feet_slip_max_speed = 1.0
        action_saturation_threshold = 5.0
        progress_min_command_speed = 0.15
        progress_max_command_speed = 1.50

        # At zero command, wait for the stopping transient and then guide all
        # joints back toward the configured pose while keeping all feet loaded.
        # Smooth L1 keeps useful gradients on the smaller rear-leg errors that
        # the previous pure L2 objective allowed to grow.
        stand_pose_loss = 'smooth_l1'
        stand_pose_huber_delta = 0.08
        stand_pose_hip_weight = 2.0
        stand_pose_error_clip = 0.7
        stand_reward_delay_s = 0.30
        stand_reward_ramp_s = 0.50
        stand_min_foot_force = 5.0

        terminate_on_low_base = False
        low_base_height = 0.18
        low_base_hold_s = 0.10

        class scales(LeggedRobotCfg.rewards.scales):
            is_alive = 0.2
            is_terminated = -2.0

            tracking_lin_vel = 2.6
            tracking_ang_vel = 1.8
            low_speed_progress = 0.25
            low_yaw_progress = 0.25

            lin_vel_z = -0.8
            ang_vel_xy = -0.08
            orientation = -0.4
            base_height = -0.5

            torques = -0.00010
            dof_acc = -7.0e-7
            action_rate = -0.035
            dof_pos_limits = -2.0
            torque_limits = -0.02

            collision = -1.6
            feet_contact_forces = -0.02
            stumble = -0.12

            feet_clearance = 0.7
            feet_lateral_distance = -0.3
            lateral_drift = -0.45
            heading_drift = -0.60
            translation_yaw_rate = -0.10
            turn_position_drift = -0.80
            turn_linear_velocity = -0.50
            feet_slip = -0.05
            action_saturation = -0.50

            stand_still = -5.0
            stand_foot_contact = -0.4
            feet_force_symmetry = 0.0

class CyberdogRoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.005
        learning_rate = 1.0e-3
        schedule = 'adaptive'
        desired_kl = 0.01

    class policy( LeggedRobotCfgPPO.policy ):
        # actor_hidden_dims = [128, 64, 32]
        # critic_hidden_dims = [128, 64, 32]
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        init_noise_std = 0.8
        min_action_std = 0.15
        max_action_std = 1.25

    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'rough_cyberdog'
        max_iterations = 15000

########################################平地########################################

class CyberdogFlatCfg( CyberdogRoughCfg ):
    class env( CyberdogRoughCfg.env ):
        num_envs = 4096
        # keep a short warmup window to avoid immediate reset spikes after respawn
        min_episode_length_steps = 25

        # history stacking
        frame_stack = 5
        c_frame_stack = 5

        # single-frame dims
        num_single_obs = 45
        # privileged single-frame breakdown:
        #   base_lin_vel(3) + actor_single(45)                           = 48  (no heights on plane)
        #   + DR params:
        #     ground_friction(1)+joint_friction(12)+added_mass(1)
        #     +link_mass(16)+body_com(51)+body_inertia(51)
        #     +livox_mass/com/inertia(7)+livox_bracket_mass/com/inertia(7)
        #     +kp_factor(12)+kd_factor(12)+motor_zero_offset(12)          = +182
        #   total                                                         = 230
        single_num_privileged_obs = 230

        # stacked dims
        num_observations = frame_stack * num_single_obs
        num_privileged_obs = c_frame_stack * single_num_privileged_obs  # 5*230=1150


    class terrain( CyberdogRoughCfg.terrain ):
        mesh_type = 'plane'
        measure_heights = False


    class asset( CyberdogRoughCfg.asset ):
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        # trunk contact reset threshold (larger than default 1.0 to reduce false positives)
        termination_force_threshold = 3.0

    class domain_rand( LeggedRobotCfg.domain_rand ):
        randomize_link_mass = True
        link_mass_range = [0.9, 1.1]

    class commands( CyberdogRoughCfg.commands ):
        curriculum = True
        omnidirectional_curriculum = False
        structured_sampling = False
        command_deadzone = 0.1
        full_command_standing_check = False
        standing_command_threshold = 0.1
        max_curriculum = 1.5
        heading_command = False
        resampling_time = 5.0

        class ranges( LeggedRobotCfg.commands.ranges ):
            lin_vel_x = [-1.5, 1.5] # min max [m/s]
            lin_vel_y = [-1.0, 1.0]   # min max [m/s]
            ang_vel_yaw = [-0.5, 0.5]    # min max [rad/s]
            heading = [-3.14, 3.14]

    class normalization( LeggedRobotCfg.normalization ):
        clip_actions = 100.0

    class rewards(LeggedRobotCfg.rewards):
        cycle_time = 0.5          # [s] trot gait cycle period
        target_foot_height = 0.10 # [m] peak foot clearance during swing

        class scales(LeggedRobotCfg.rewards.scales):
            feet_contact_forces  = -0.05
            torques              = -0.0002
            feet_clearance       = 0.1

            # 接触力对称性：惩罚站立时各脚竖向力分布不均
            feet_force_symmetry  = -0.00003


class CyberdogFlatCfgPPO( CyberdogRoughCfgPPO ):
    class algorithm( CyberdogRoughCfgPPO.algorithm ):
        entropy_coef = 0.01

    class policy( CyberdogRoughCfgPPO.policy ):
        init_noise_std = 1.0
        min_action_std = None
        max_action_std = None

    class runner( CyberdogRoughCfgPPO.runner ):
        run_name = 'flat'
        experiment_name = 'flat_cyberdog'
        max_iterations = 5000
