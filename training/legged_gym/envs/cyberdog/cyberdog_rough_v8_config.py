"""V8 of the blind rough-terrain Cyberdog task (``rough_cyberdog`` lineage).

Trained from random weights with LeggedRobot + SymmetricOnPolicyRunner +
ActorCritic + SymmetricPPO; no teacher, no distillation.  This file is
self-contained: it holds the full task definition (the former V7 layer on top
of the Aug19 ``CyberdogRoughCfg``) plus the V8 changes.

Design
------
* Everything that is not specific to stairs is the Aug19 baseline, unchanged
  (V3 drifted from it and lost straight-line walking in MuJoCo).
* Stairs: 17 cm rise and 20 cm tread, +/-3 cm on both (2 cm horizontal
  resolution -> treads 18/20/22 cm); forward ascent, forward descent and
  backward descent at 0.3/0.4/0.5/0.6 m/s; +/-10 deg initial yaw.
* Completion-latched stair curriculum (episodes stay 20 s), stair penalties in
  two staged groups: riser avoidance (iterations 6000-12000), then gentleness
  (12000-20000), with descent deliberately looser than ascent.

V8 changes (from the MuJoCo evaluation of the V7 layer)
-------------------------------------------------------
V7 turned right by itself on stairs (-0.14 rad/s on ascent) and walked off the
flight; a left-right mirrored copy of the network turned left by the same
amount, so the bias was in the policy.  V8 therefore adds:

1. SymmetricPPO (legged_gym/algorithms/symmetric_ppo.py): mirror data
   augmentation + mirror loss + symmetric action noise.
2. feet_clearance scored on both diagonal assignments (mirror-invariant).
3. stair_heading_hold: heading drift on stair tiles, on top of the global term.
4. SymmetricOnPolicyRunner: checkpoints carry the iteration, step counter,
   terrain levels and command ranges, so --resume continues every schedule and
   trains up to TOTAL_ITERS in total.
"""

import math

from .cyberdog_config import CyberdogRoughCfg, CyberdogRoughCfgPPO


# common_step_counter advances by num_steps_per_env (24) per iteration.
ITER = 24
TOTAL_ITERS = 30000


class CyberdogRoughV8Cfg(CyberdogRoughCfg):

    class env(CyberdogRoughCfg.env):
        num_envs = 4096
        episode_length_s = 20          # baseline; V4's 3 s episodes broke tracking

    class sim(CyberdogRoughCfg.sim):
        class physx(CyberdogRoughCfg.sim.physx):
            # The found/lost aggregate pair warning appears on every compact
            # map and is not reachable through this multiplier (measured at 8
            # and 24).  8 is what V4 trained with.
            default_buffer_size_multiplier = 8

    class terrain(CyberdogRoughCfg.terrain):
        mesh_type = 'trimesh'

        # ---- resolution and layout -----------------------------------------
        # 2 cm cells give treads 18/20/22 cm inside the +/-3 cm band; rise is
        # set by vertical_scale (5 mm) and covers 14-20 cm continuously.
        # (10*5 + 2) x (16*5 + 2) m -> 10.66M cells -> 21.3M triangles; 4096
        # envs on this exact layout measured 45k fps.
        horizontal_scale = 0.02
        vertical_scale = 0.005
        terrain_length = 5.0           # square tiles (SubTerrain uses width twice)
        terrain_width = 5.0
        num_rows = 10
        num_cols = 16
        border_size = 1.0

        # choice = j/16 + 0.001, cumulative [0.25, 0.375, 0.6875, 1.0]:
        #   col 0, 1          flat         (flat_end = 0.25 * 0.45 = 0.1125)
        #   col 2, 3          smooth slope course (one valley, one hill)
        #   col 4, 5          rough slope course  (one valley, one hill)
        #   col 6 ... 10      stairs up    (5 columns)
        #   col 11 ... 15     stairs down  (5 columns)
        # Non-stair share 37.5 %, close to the baseline's 40 %.
        terrain_proportions = [0.25, 0.125, 0.3125, 0.3125, 0.0, 0.0]
        flat_fraction_within_smooth = 0.45
        rough_slope_bidirectional = True

        # Longitudinal slope course: approach, 1.6 m up, plateau, 1.6 m down,
        # back to zero so rows join flush.  0.8 + 1.6 + 0.8 + 1.6 = 4.8 m.
        # The legacy pyramid slope hard-codes a 3 m platform and would leave a
        # 1 m ramp on a 5 m tile.  MuJoCo's slope lane is a 3 m ramp at 5-10 deg.
        longitudinal_slope_course_enabled = True
        longitudinal_slope_approach_m = 0.8
        longitudinal_slope_ramp_m = 1.6
        longitudinal_slope_plateau_m = 0.8
        longitudinal_slope_spawn_x_m = 0.4
        slope_curriculum_degrees = [2.0, 4.0, 6.0, 8.0, 10.0,
                                    12.0, 14.0, 16.0, 18.0, 20.0]

        # Stairs stay on the legacy pyramid: its rim is at height zero, so
        # rows tile seamlessly and a robot that finishes a flight simply walks
        # on into the next tile (the longitudinal stair course would leave a
        # ~1 m cliff at the row boundary).
        longitudinal_stair_course_enabled = False
        # Spawn height is the maximum over a window around the tile centre, so
        # the window must stay inside the smallest platform (half-extent
        # >= 0.64 m on every row here, checked by the self-test).
        stair_platform_size_m = 1.6
        origin_height_radius_m = 0.25
        spawn_xy_range_m = [0.15, 0.15]

        # ---- stair geometry curriculum, 10 stages ---------------------------
        # Row 0 is the baseline's easiest stair (5 cm rise, ~30 cm tread).
        # Rows 6-9 are the deployment band, 17 +/- 3 cm by 20 +/- 3 cm.  Rise and
        # tread are drawn independently, and the tread band alternates between
        # its deep and shallow halves so both are covered by construction.
        # With 5 ascent columns that is 20 distinct target-band ascent tiles,
        # and 20 descent tiles.
        stair_geometry_curriculum_stage_thresholds = [
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
        ]
        stair_step_height_curriculum_ranges = [
            [0.05, 0.08],
            [0.07, 0.10],
            [0.09, 0.12],
            [0.11, 0.14],
            [0.12, 0.16],
            [0.13, 0.18],
            [0.14, 0.20],   # target
            [0.14, 0.20],   # target
            [0.14, 0.20],   # target
            [0.14, 0.20],   # target
        ]
        stair_step_width_curriculum_ranges = [
            [0.28, 0.34],
            [0.26, 0.32],
            [0.24, 0.30],
            [0.22, 0.28],
            [0.20, 0.26],
            [0.18, 0.24],
            [0.20, 0.23],   # target, deep half   -> 20 / 22 cm
            [0.17, 0.20],   # target, shallow half -> 18 / 20 cm
            [0.20, 0.23],
            [0.17, 0.20],
        ]
        stair_round_step_height_to_grid = True
        stair_round_step_width_to_grid = True
        # Must stay zero: a hard bias would pull the band toward 20 cm risers
        # and move the centre away from 17 cm.
        stair_step_height_hard_bias_probability = 0.0
        stair_step_height_scale_range = [1.0, 1.0]
        stair_up_anchor_probability = 0.0
        stair_up_extreme_geometry_probability = 0.0
        mid_stair_spawn_enabled = False

        # ---- curriculum -----------------------------------------------------
        curriculum = True
        command_aligned_curriculum = True
        max_init_terrain_level = 2
        # Non-stair tiles: baseline thresholds.
        curriculum_min_expected_distance = 2.0
        curriculum_move_up_progress = 0.80
        curriculum_move_down_progress = 0.55
        # Stair tiles: promotion only by finishing the flight (latched), no
        # demotion for anything that happens afterwards.  Only a robot that
        # never finished and either fell or made < 25 % of its commanded
        # distance is demoted.
        stair_course_completion_enabled = True
        stair_course_completion_mode = "latch"
        stair_course_completion_fraction = 0.9
        stair_course_completion_margin_m = 0.10
        stair_curriculum_completion_gated = True
        stair_curriculum_move_up_progress = 0.55     # unused while gated
        stair_curriculum_move_down_progress = 0.25

        # A robot that solves the top row is recycled into the target band.
        stair_solved_max_level_min = 6
        stair_hard_level_log_threshold = 6
        # Replay across all rows as a retention supplement from iteration 8000.
        stair_level_replay_probability = 0.20
        stair_level_replay_probability_start = 0.05
        stair_level_replay_probability_final = 0.20
        stair_level_replay_probability_start_step = 8000 * ITER
        stair_level_replay_probability_curriculum_steps = 8000 * ITER
        stair_level_replay_max_level_start = 9
        stair_level_replay_max_level_final = 9
        stair_level_replay_max_level_start_step = 0
        stair_level_replay_max_level_curriculum_steps = 0
        stair_level_replay_min_level_start = 0
        stair_level_replay_min_level_final = 0
        stair_level_replay_min_level_start_step = 0
        stair_level_replay_min_level_curriculum_steps = 0
        stair_level_replay_ascent_only = False

    class commands(CyberdogRoughCfg.commands):
        # ---- non-stair: the baseline, untouched ------------------------------
        # Curriculum from +/-0.5/+/-0.3/+/-0.3 to +/-1.5/+/-1.0/+/-1.0, structured
        # sampling, low-speed stratification and no command ramp are all
        # inherited from CyberdogRoughCfg.  V3 narrowed this to 0.6/0.4/0.5.
        #
        # ---- stairs: the four requested speeds, three traversal modes -------
        # _sample_stair_forward_speeds signs 35 % of stair commands negative;
        # stair_ascent_force_positive_forward then flips ascent tiles back to
        # +x.  Result: forward ascent, forward descent, backward descent, and
        # never backward ascent.  forward_speed_choices stays unset: its branch
        # runs afterwards and would overwrite every stair command.
        terrain_aware_sampling = True
        stair_stand_probability = 0.08
        stair_forward_probability = 0.92
        stair_mixed_lateral_scale = 0.0
        stair_mixed_yaw_scale = 0.0
        stair_backward_fraction = 0.35
        stair_ascent_force_positive_forward = True

        stair_speed_ranges = [[0.30, 0.30], [0.40, 0.40], [0.50, 0.50], [0.60, 0.60]]
        stair_speed_probabilities = [0.25, 0.25, 0.25, 0.25]
        # Absolute iterations, as in V4 (which learned all four).  V6 halved
        # these and its completion rate peaked at iteration 1500, exactly when
        # 0.4 m/s unlocked, then declined.
        stair_speed_bin_unlock_steps = [
            0, 3000 * ITER, 7000 * ITER, 10000 * ITER
        ]

        adaptive_stair_resampling = True
        stair_target_command_distance = 3.5
        stair_resampling_time_min = 8.0
        stair_resampling_time_max = 16.0

        stair_pause_resume_probability = 0.0
        stair_pause_resume_probability_start = 0.0
        stair_pause_resume_probability_final = 0.0

    class domain_rand(CyberdogRoughCfg.domain_rand):
        # Baseline randomisation (friction, mass, CoM, inertia, Kp/Kd, motor
        # offset, pushes) plus a yaw offset at reset, so the stairs are never
        # approached perfectly square.  With the +/-0.15 m spawn scatter the
        # robot also starts laterally offset.
        randomize_base_yaw = True
        base_yaw_range = [math.radians(-10.0), math.radians(10.0)]

    class rewards(CyberdogRoughCfg.rewards):
        # ---- generic terms: baseline values ----------------------------------
        # tracking_sigma, base_height_target, cycle_time, target_foot_height and
        # every generic scale below are inherited from CyberdogRoughCfg.  The
        # only change is removing the stationary baseline, which makes standing
        # still under a moving command worth exactly zero.
        tracking_lin_vel_remove_stationary_baseline = True
        tracking_ang_vel_remove_stationary_baseline = True

        # V8: the inherited gait clock always wanted FR+RL to swing first, a
        # left-right asymmetric target that fights the symmetric update.  Both
        # diagonal assignments are scored and the better one kept; period,
        # lift profile and scale are unchanged.
        feet_clearance_symmetric_pairs = True

        # ---- stair masks and procedural geometry -----------------------------
        use_procedural_stair_geometry = True
        stair_forward_command_threshold = 0.15
        stair_backward_descent_rewards_enabled = True
        stair_backward_command_threshold = 0.15
        stair_foot_radius_m = 0.018
        stair_clearance_uses_foot_surface = True
        stair_riser_clearance_margin_start = 0.010
        stair_riser_clearance_margin_final = 0.030
        stair_riser_clearance_curriculum_steps = 10000 * ITER
        stair_riser_lateral_margin = 0.10
        stair_up_swing_clearance_lookahead_m = 0.22
        stair_up_swing_forward_velocity_normalizer_mps = 0.30
        stair_up_preclearance_swing_force_threshold = 3.0
        stair_up_preclearance_lookahead_m = 0.14
        stair_up_preclearance_normalizer = 0.08
        stair_up_preclearance_prediction_steps = 4
        stair_tread_contact_force_threshold = 3.0

        # ---- contact scoring --------------------------------------------------
        stair_riser_force_normalizer = 40.0
        stair_riser_min_opposing_force = 8.0
        stair_riser_vertical_force_ratio = 2.0
        stair_up_riser_min_opposing_force = 2.5
        stair_up_riser_vertical_force_ratio = 0.75
        stair_up_riser_huber_max = 6.0
        # At 0.4 N*s a 150 N strike scored 7.5 and sat on the huber ceiling of
        # 6.0 with no gradient; 1.0 keeps 50-150 N strikes in 0.5-2.5.
        stair_up_riser_impulse_normalizer_ns = 1.0
        stair_impact_new_contacts_only = True
        stair_impact_uses_precontact_velocity = True
        stair_contact_recovery_enabled = True
        stair_contact_recovery_steps = 10
        stair_contact_tracking_multiplier = 0.70
        stair_tracking_reward_multiplier = 0.75
        stair_riser_persistence_grace_steps = 2
        stair_riser_persistence_ramp_steps = 8

        # ---- gentleness normalisers -------------------------------------------
        # V4's 0.25 / 1.5 put the measured 4.5 m/s, 241 N touchdown at 21.2 on a
        # huber capped at 6.0 -- a constant, no gradient.  These keep it at ~4.
        stair_up_landing_velocity_normalizer_mps = 1.5
        stair_up_landing_impulse_normalizer_ns = 4.0
        stair_up_landing_huber_max = 6.0
        stair_down_landing_force_threshold = 70.0
        stair_down_landing_force_normalizer = 80.0
        stair_up_action_acceleration_weight = 0.5
        stair_up_base_vertical_acc_normalizer_mps2 = 15.0

        stair_reverse_motion_deadband_mps = 0.03
        stair_reverse_motion_normalizer_mps = 0.15
        stair_forward_overspeed_tolerance_mps = 0.05
        stair_forward_overspeed_normalizer_mps = 0.15
        stair_up_corridor_half_width_m = 0.35
        stair_up_corridor_normalizer_m = 0.12

        # ---- terminations ------------------------------------------------------
        # Off: corridor (52.7 % of V3's failures, all spurious), hard riser
        # collision and sweep (a blind robot must be allowed to touch a riser).
        terminate_on_stair_corridor_violation = False
        terminate_on_hard_stair_riser_collision = False
        terminate_on_stair_riser_sweep = False
        stair_termination_ascent_only = True
        terminate_on_stair_riser_persistence = True
        stair_riser_persistence_termination_steps = 20
        stair_riser_persistence_termination_warmup_steps = 8000 * ITER
        terminate_on_stair_reverse = True
        stair_reverse_termination_speed_mps = 0.08
        stair_reverse_termination_hold_s = 0.60
        stair_reverse_termination_episode_grace_s = 1.0
        stair_reverse_termination_warmup_steps = 5000 * ITER
        # V5 never reached its warmup and froze on descent; here it is active
        # from iteration 8000 of 30000.
        terminate_on_stair_stall = True
        stair_stall_termination_speed_mps = 0.05
        stair_stall_termination_hold_s = 3.0
        stair_stall_termination_episode_grace_s = 2.0
        stair_stall_termination_warmup_steps = 8000 * ITER
        # Off-map guard: the flat border is 1 m instead of the baseline's 15 m.
        terminate_on_low_base = True
        low_base_height = 0.10
        low_base_hold_s = 0.25

        # ---- staged stair shaping: succeed, then clean, then gentle ------------
        # Positive stair terms are at full strength from step zero and are not
        # listed here.  Penalties are held at 5 % until their stage begins.
        reward_curriculum_groups = {
            # Priority 2: do not touch the riser on the way up.
            "riser": dict(
                names=(
                    "stair_up_riser_contact_event",
                    "stair_up_riser_sweep",
                    "stair_up_preclearance",
                    "stair_forward_overspeed",
                ),
                start_step=6000 * ITER,
                ramp_steps=6000 * ITER,          # full at iteration 12000
                scale_start=0.05,
                scale_final=1.0,
            ),
            # Priority 3: low impulse on the way up; descent deliberately loose.
            "gentle": dict(
                names=(
                    "stair_up_landing_impact",
                    "stair_up_riser_impulse",
                    "stair_up_base_vertical_acceleration",
                    "stair_up_action_smoothness",
                    "stair_up_torque_limits",
                    "stair_down_landing_impact",
                    "stair_backward_landing_impact",
                ),
                start_step=12000 * ITER,
                ramp_steps=8000 * ITER,          # full at iteration 20000
                scale_start=0.05,
                scale_final=1.0,
            ),
        }

        class scales(CyberdogRoughCfg.rewards.scales):
            # Every generic scale is the baseline's.  The one exception is the
            # termination penalty: reward scales are multiplied by dt, so the
            # baseline's -2.0 is worth -0.04 once; -20 makes it -0.4.
            is_terminated = -20.0

            # ---- success: full strength from step zero ---------------------
            stair_vertical_progress = 8.0       # only climb signal before a clean crossing
            stair_forward_progress = 2.0
            stair_course_complete = 15.0        # one-shot, on the latch
            stair_up_swing_clearance = 2.0      # constructive: lift near a riser
            stair_up_clean_crossing = 6.0       # constructive: cross above it

            # ---- stage "riser" (iteration 6000 -> 12000) --------------------
            stair_up_riser_contact_event = -4.0
            stair_up_riser_sweep = -2.0
            stair_up_preclearance = -1.0
            stair_forward_overspeed = -1.0

            # ---- stage "gentle" (iteration 12000 -> 20000) ------------------
            stair_up_landing_impact = -2.0
            stair_up_riser_impulse = -1.0
            stair_up_base_vertical_acceleration = -0.30
            stair_up_action_smoothness = -0.15
            # V5 applied -0.10 on ascent (as a global term) and ascent held at
            # 95.8 %; V6's six-term stack killed it.  Half of V5's dose.
            stair_up_torque_limits = -0.05
            stair_down_landing_impact = -1.0     # descent: impact is expected
            stair_backward_landing_impact = -1.0

            # ---- always on --------------------------------------------------
            stair_reverse_motion = -3.0
            stair_up_corridor_violation = -1.0

            # ---- V8: heading on stairs ---------------------------------------
            # Global heading_drift stays at the baseline's -0.6; this adds -1.0
            # on stair tiles (smooth L1 of the heading error, capped at 1 rad).
            stair_heading_hold = -1.0


class CyberdogRoughV8CfgPPO(CyberdogRoughCfgPPO):
    """Baseline PPO recipe with a noise ceiling, made left-right symmetric.

    Learning rate, KL target, entropy coefficient, network and initial noise
    are the Aug19 values.  max_action_std = 1.0 blocks the noise runaway seen
    in V4 (1.23) without touching a healthy trajectory.
    """

    class policy(CyberdogRoughCfgPPO.policy):
        max_action_std = 1.0

    class algorithm(CyberdogRoughCfgPPO.algorithm):
        symmetry_data_augmentation = True
        symmetry_mirror_loss_coef = 1.0
        symmetric_action_std = True

    class runner(CyberdogRoughCfgPPO.runner):
        runner_class_name = 'SymmetricOnPolicyRunner'
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'SymmetricPPO'
        experiment_name = 'rough_cyberdog_v8'
        run_name = 'stair17x20_symmetric'
        resume = False
        num_steps_per_env = 24
        max_iterations = TOTAL_ITERS
        max_iterations_is_total = True       # --resume continues to TOTAL_ITERS
        restore_curriculum_on_resume = True
        save_interval = 100
