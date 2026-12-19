// Modified for CyberDog blind locomotion and offline policy checks.
/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rl_sdk.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace
{

double SteadyTimeSec()
{
    return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}


std::string GetPolicyRootDir()
{
    const char* override_dir = std::getenv("RL_SAR_POLICY_DIR");
    if (override_dir != nullptr && override_dir[0] != '\0')
    {
        return override_dir;
    }
    return POLICY_DIR;
}

std::string BuildPolicyPath(const std::string& subdir, const std::string& file_name = "")
{
    std::string path = GetPolicyRootDir();
    if (!subdir.empty())
    {
        path += "/" + subdir;
    }
    if (!file_name.empty())
    {
        path += "/" + file_name;
    }
    return path;
}

struct TeleopMoveBinding
{
    int x = 0;
    int y = 0;
    int yaw = 0;
    bool valid = false;
};

TeleopMoveBinding DecodeTeleopMoveKey(char key)
{
    switch (key)
    {
    case 'i': return {1, 0, 0, true};
    case 'o': return {1, 0, -1, true};
    case 'j': return {0, 0, 1, true};
    case 'l': return {0, 0, -1, true};
    case 'u': return {1, 0, 1, true};
    case ',': return {-1, 0, 0, true};
    case '.': return {-1, 0, 1, true};
    case 'm': return {-1, 0, -1, true};
    case 'I': return {1, 0, 0, true};
    case 'O': return {1, -1, 0, true};
    case 'J': return {0, 1, 0, true};
    case 'L': return {0, -1, 0, true};
    case 'U': return {1, 1, 0, true};
    case '<': return {-1, 0, 0, true};
    case '>': return {-1, -1, 0, true};
    case 'M': return {-1, 1, 0, true};
    default: return {};
    }
}

bool IsTeleopStopKey(char key)
{
    return key == 'k' || key == 'K' || key == ' ';
}

bool IsTeleopSpeedKey(char key)
{
    return key == 'q' || key == 'Q' ||
           key == 'z' || key == 'Z' ||
           key == 'w' || key == 'W' ||
           key == 'x' || key == 'X' ||
           key == 'e' || key == 'E' ||
           key == 'c' || key == 'C';
}

std::vector<float> ReadTripletParam(const YamlParams& params,
                                    const std::string& key,
                                    const std::vector<float>& fallback)
{
    auto values = params.Get<std::vector<float>>(key);
    if (values.size() >= 3)
    {
        return values;
    }
    return fallback;
}

std::vector<float> ReadTeleopCommandLimits(const YamlParams& params)
{
    auto command_limits = ReadTripletParam(params, "command_limits", {1.0f, 0.5f, 0.5f});
    auto teleop_limits = ReadTripletParam(params, "teleop_command_limits", command_limits);
    for (size_t i = 0; i < 3; ++i)
    {
        teleop_limits[i] = std::min(std::fabs(teleop_limits[i]), std::fabs(command_limits[i]));
    }
    return teleop_limits;
}

} // namespace

void RL::StateController(const RobotState<float>* state, RobotCommand<float>* command)
{
    std::lock_guard<std::mutex> input_lock(this->control_mutex);

    auto updateState = [&](std::shared_ptr<FSMState> statePtr)
    {
        if (auto rl_fsm_state = std::dynamic_pointer_cast<RLFSMState>(statePtr))
        {
            rl_fsm_state->fsm_state = state;
            rl_fsm_state->fsm_command = command;
        }
    };
    for (auto& pair : fsm.states_)
    {
        updateState(pair.second);
    }

    // Run the latched fall supervisor in the hardware-control thread before
    // the active FSM state can publish another policy command. A requested
    // FallDamping transition is therefore applied in this same control tick.
    this->UpdateFallProtection(state);
    fsm.Run();

    this->motiontime++;

    this->UpdateTeleopCommand();

    if (this->control.current_keyboard == Input::Keyboard::N || this->control.current_gamepad == Input::Gamepad::X)
    {
        this->control.navigation_mode = !this->control.navigation_mode;
        std::cout << std::endl << LOGGER::INFO << "Navigation mode: " << (this->control.navigation_mode ? "ON" : "OFF") << std::endl;
    }

    // Consume keyboard events while holding the same lock used by the reader
    // thread, so a newly arrived event cannot be erased before it is handled.
    this->control.ClearInput();
}

void RL::UpdateTeleopCommand()
{
    const bool in_rl_locomotion =
        this->fsm.current_state_ &&
        this->fsm.current_state_->GetStateName() == "RLFSMStateRLLocomotion";
    if (!in_rl_locomotion || this->policy_safe_hold_active)
    {
        this->control.ClearTeleopCommand();
        this->control.last_motion_key_time_s = 0.0;
        this->control.teleop_watchdog_active = false;
        this->control.teleop_deadman_active = false;
        return;
    }

    const double now = SteadyTimeSec();
    const float watchdog_timeout = std::max(0.0f, this->params.Get<float>("teleop_watchdog_timeout", 0.7f));
    const float keyboard_health_timeout = std::max(
        watchdog_timeout,
        this->params.Get<float>("teleop_keyboard_health_timeout", watchdog_timeout));
    const bool heartbeat_missing = this->control.last_keyboard_heartbeat_time_s <= 0.0;
    const bool heartbeat_stale = heartbeat_missing ||
        (now - this->control.last_keyboard_heartbeat_time_s) > keyboard_health_timeout;
    const bool keyboard_healthy = this->control.keyboard_input_healthy && !heartbeat_stale;

    const auto teleop_limits = ReadTeleopCommandLimits(this->params);
    const float linear_step = std::fabs(this->params.Get<float>("teleop_linear_step", 0.1f));
    const float angular_step = std::fabs(this->params.Get<float>("teleop_angular_step", 0.1f));
    const float linear_speed_limit = std::max(std::fabs(teleop_limits[0]), std::fabs(teleop_limits[1]));
    const float angular_speed_limit = std::fabs(teleop_limits[2]);

    const char key = this->control.current_raw_key;
    if (key != '\0')
    {
        const auto move = DecodeTeleopMoveKey(key);
        if (move.valid)
        {
            this->control.teleop_dir_x = move.x;
            this->control.teleop_dir_y = move.y;
            this->control.teleop_dir_yaw = move.yaw;
            this->control.last_motion_key_time_s = now;
            this->control.teleop_motion_active = true;
            this->control.teleop_fast_stop_requested = false;
        }
        else if (IsTeleopStopKey(key))
        {
            this->control.ClearTeleopCommand();
            this->control.last_motion_key_time_s = 0.0;
            this->control.teleop_watchdog_active = false;
            this->control.teleop_deadman_active = false;
        }
        else if (IsTeleopSpeedKey(key))
        {
            if (key == 'q' || key == 'Q' || key == 'w' || key == 'W')
            {
                this->control.teleop_linear_speed += linear_step;
            }
            if (key == 'z' || key == 'Z' || key == 'x' || key == 'X')
            {
                this->control.teleop_linear_speed -= linear_step;
            }
            if (key == 'q' || key == 'Q' || key == 'e' || key == 'E')
            {
                this->control.teleop_angular_speed += angular_step;
            }
            if (key == 'z' || key == 'Z' || key == 'c' || key == 'C')
            {
                this->control.teleop_angular_speed -= angular_step;
            }
        }
    }

    this->control.teleop_linear_speed = clamp(
        this->control.teleop_linear_speed, 0.0f, linear_speed_limit);
    this->control.teleop_angular_speed = clamp(
        this->control.teleop_angular_speed, 0.0f, angular_speed_limit);

    const bool motion_timestamp_valid = this->control.last_motion_key_time_s > 0.0;
    const bool motion_fresh = motion_timestamp_valid &&
        (now - this->control.last_motion_key_time_s) <= watchdog_timeout;
    const bool motion_alive = this->control.teleop_motion_active && motion_fresh && keyboard_healthy;

    if (!motion_alive)
    {
        const bool deadman_expired = this->control.teleop_motion_active &&
            (!motion_fresh || !keyboard_healthy);
        this->control.ClearTeleopCommand();
        this->control.teleop_deadman_active =
            deadman_expired || this->control.teleop_watchdog_active;
        if (deadman_expired && !this->control.teleop_watchdog_active)
        {
            this->control.teleop_watchdog_active = true;
            std::cout << std::endl << LOGGER::WARNING
                      << "Teleop dead-man started fast stop" << std::endl;
        }
        return;
    }

    if (this->control.teleop_watchdog_active)
    {
        this->control.teleop_watchdog_active = false;
        std::cout << std::endl << LOGGER::INFO << "Teleop dead-man recovered" << std::endl;
    }
    this->control.teleop_deadman_active = false;
    this->control.teleop_fast_stop_requested = false;

    this->control.x = clamp(
        this->control.teleop_dir_x * this->control.teleop_linear_speed,
        -std::fabs(teleop_limits[0]),
        std::fabs(teleop_limits[0]));
    this->control.y = clamp(
        this->control.teleop_dir_y * this->control.teleop_linear_speed,
        -std::fabs(teleop_limits[1]),
        std::fabs(teleop_limits[1]));
    this->control.yaw = clamp(
        this->control.teleop_dir_yaw * this->control.teleop_angular_speed,
        -std::fabs(teleop_limits[2]),
        std::fabs(teleop_limits[2]));
}

std::vector<float> RL::ComputeObservation()
{
    std::vector<std::vector<float>> obs_list;

    for (const std::string &observation : this->params.Get<std::vector<std::string>>("observations"))
    {
        // ============= Base Observations =============
        if (observation == "lin_vel")
        {
            obs_list.push_back(this->obs.lin_vel * this->params.Get<float>("lin_vel_scale"));
        }
        else if (observation == "ang_vel")
        {
            // Some policies expect body-frame angular velocity.
            if (this->ang_vel_axis == "body")
            {
                obs_list.push_back(this->obs.ang_vel * this->params.Get<float>("ang_vel_scale"));
            }
            else if (this->ang_vel_axis == "world")
            {
                obs_list.push_back(QuatRotateInverse(this->obs.base_quat, this->obs.ang_vel) * this->params.Get<float>("ang_vel_scale"));
            }
        }
        else if (observation == "gravity_vec")
        {
            obs_list.push_back(QuatRotateInverse(this->obs.base_quat, this->obs.gravity_vec));
        }
        else if (observation == "commands")
        {
            obs_list.push_back(this->obs.commands * this->params.Get<std::vector<float>>("commands_scale"));
        }
        else if (observation == "dof_pos")
        {
            auto obs_default_dof_pos = this->params.Get<std::vector<float>>(
                "obs_default_dof_pos",
                this->params.Get<std::vector<float>>("default_dof_pos"));
            if (obs_default_dof_pos.size() != this->obs.dof_pos.size())
            {
                obs_default_dof_pos = this->params.Get<std::vector<float>>("default_dof_pos");
            }
            std::vector<float> dof_pos_rel = this->obs.dof_pos - obs_default_dof_pos;
            for (int i : this->params.Get<std::vector<int>>("wheel_indices"))
            {
                dof_pos_rel[i] = 0.0f;
            }
            obs_list.push_back(dof_pos_rel * this->params.Get<float>("dof_pos_scale"));
        }
        else if (observation == "dof_vel")
        {
            obs_list.push_back(this->obs.dof_vel * this->params.Get<float>("dof_vel_scale"));
        }
        else if (observation == "actions")
        {
            obs_list.push_back(this->obs.actions);
        }
    }

    this->obs_dims.clear();
    for (const auto& obs : obs_list)
    {
       this->obs_dims.push_back(obs.size());
    }

    std::vector<float> obs;
    for (const auto& obs_vec : obs_list)
    {
        obs.insert(obs.end(), obs_vec.begin(), obs_vec.end());
    }
    std::vector<float> clamped_obs = clamp(obs, -this->params.Get<float>("clip_obs"), this->params.Get<float>("clip_obs"));
    return clamped_obs;
}

void RL::InitObservations()
{
    this->obs.lin_vel = {0.0f, 0.0f, 0.0f};
    this->obs.ang_vel = {0.0f, 0.0f, 0.0f};
    this->obs.gravity_vec = {0.0f, 0.0f, -1.0f};
    this->obs.commands = {0.0f, 0.0f, 0.0f};
    this->obs.base_quat = {0.0f, 0.0f, 0.0f, 1.0f};
    this->obs.dof_pos = this->params.Get<std::vector<float>>("default_dof_pos");
    this->obs.dof_vel.clear();
    this->obs.dof_vel.resize(this->params.Get<int>("num_of_dofs"), 0.0f);
    this->obs.actions.clear();
    this->obs.actions.resize(this->params.Get<int>("num_of_dofs"), 0.0f);
    this->ComputeObservation();
}

void RL::InitOutputs()
{
    int num_of_dofs = this->params.Get<int>("num_of_dofs");
    this->output_dof_tau.clear();
    this->output_dof_tau.resize(num_of_dofs, 0.0f);
    this->output_dof_pos = this->params.Get<std::vector<float>>("default_dof_pos");
    this->output_dof_vel.clear();
    this->output_dof_vel.resize(num_of_dofs, 0.0f);
}

void RL::InitControl()
{
    this->control.x = 0.0f;
    this->control.y = 0.0f;
    this->control.yaw = 0.0f;
    this->control.teleop_dir_x = 0;
    this->control.teleop_dir_y = 0;
    this->control.teleop_dir_yaw = 0;
    const auto teleop_limits = ReadTeleopCommandLimits(this->params);
    const float linear_speed_limit = std::max(std::fabs(teleop_limits[0]), std::fabs(teleop_limits[1]));
    const float angular_speed_limit = std::fabs(teleop_limits[2]);
    this->control.teleop_linear_speed = clamp(
        std::fabs(this->params.Get<float>("teleop_initial_linear_speed", 0.1f)),
        0.0f,
        linear_speed_limit);
    this->control.teleop_angular_speed = clamp(
        std::fabs(this->params.Get<float>("teleop_initial_angular_speed", 0.1f)),
        0.0f,
        angular_speed_limit);
    this->control.current_raw_key = '\0';
    this->control.last_raw_key = '\0';
    this->control.last_raw_key_time_s = 0.0;
    this->control.last_motion_key_time_s = 0.0;
    this->control.last_keyboard_heartbeat_time_s = SteadyTimeSec();
    this->control.keyboard_input_healthy = true;
    this->control.teleop_motion_active = false;
    this->control.teleop_watchdog_active = false;
    this->control.teleop_deadman_active = false;
    this->control.teleop_fast_stop_requested = true;
}

void RL::ResetPolicyCommandState()
{
    PolicyCommandPacket packet;
    while (this->policy_command_queue.try_pop(packet)) {}
    this->last_policy_command = PolicyCommandPacket{};
    this->last_queue_pop_rl_step = 0;
    this->last_command_age_ms = 0.0;
    this->last_command_metadata_valid = false;
    this->policy_watchdog_warning_active = false;
    this->policy_safe_hold_active = false;
    this->policy_watchdog_start_time_s = SteadyTimeSec();
    this->last_valid_policy_packet_time_s = 0.0;
    this->last_policy_apply_time_s = 0.0;
    this->policy_safe_hold_pos.clear();
    this->CancelPolicyEntryTransition();
}

void RL::UpdateFallProtection(const RobotState<float>* state)
{
    if (!this->fall_protection_runtime_enabled ||
        !this->params.Get<bool>("fall_protection_enabled", false) ||
        state == nullptr || !this->fsm.current_state_)
    {
        return;
    }

    const double now = SteadyTimeSec();
    const float nominal_dt = 1.0f / std::max(
        1.0f, this->params.Get<float>("loco_control_rate_hz", 500.0f));
    float update_dt = nominal_dt;
    if (this->fall_last_update_time_s > 0.0)
    {
        update_dt = static_cast<float>(std::max(
            0.0, std::min(0.05, now - this->fall_last_update_time_s)));
    }
    this->fall_last_update_time_s = now;

    const float imu_timeout_s = std::max(
        0.02f, this->params.Get<float>("fall_imu_stale_timeout_s", 0.20f));
    const auto& quaternion = state->imu.quaternion;
    bool quaternion_valid = state->imu.valid && quaternion.size() >= 4u &&
        state->imu.stamp_s > 0.0;
    float norm_sq = 0.0f;
    if (quaternion_valid)
    {
        for (std::size_t i = 0; i < 4u; ++i)
        {
            quaternion_valid = quaternion_valid && std::isfinite(quaternion[i]);
            norm_sq += quaternion[i] * quaternion[i];
        }
        quaternion_valid = quaternion_valid && std::isfinite(norm_sq) &&
            norm_sq >= 0.64f && norm_sq <= 1.44f;
    }
    const double sample_age_s = state->imu.stamp_s > 0.0
        ? std::max(0.0, now - state->imu.stamp_s)
        : std::numeric_limits<double>::infinity();
    this->fall_imu_healthy = quaternion_valid &&
        sample_age_s <= static_cast<double>(imu_timeout_s);

    if (this->fall_imu_healthy)
    {
        const float inv_norm = 1.0f / std::sqrt(norm_sq);
        const float x = quaternion[1] * inv_norm;
        const float y = quaternion[2] * inv_norm;
        const float up_z = std::max(-1.0f, std::min(
            1.0f, 1.0f - 2.0f * (x * x + y * y)));
        this->fall_tilt_deg = std::acos(up_z) * 57.29577951308232f;
        this->fall_imu_bad_time_s = 0.0f;
    }
    else
    {
        this->fall_tilt_deg = -1.0f;
        this->fall_imu_bad_time_s += update_dt;
        if (std::isfinite(sample_age_s))
        {
            this->fall_imu_bad_time_s = std::max(
                this->fall_imu_bad_time_s,
                static_cast<float>(sample_age_s));
        }
    }

    const std::string current_state =
        this->fsm.current_state_->GetStateName();
    if (current_state == "RLFSMStateFallDamping")
    {
        const float rearm_tilt_deg = this->params.Get<float>(
            "fall_rearm_tilt_deg", 45.0f);
        if (this->fall_imu_healthy &&
            this->fall_tilt_deg <= rearm_tilt_deg)
        {
            this->fall_upright_time_s += update_dt;
        }
        else
        {
            this->fall_upright_time_s = 0.0f;
        }
        return;
    }

    if (current_state != "RLFSMStateRLLocomotion")
    {
        this->fall_confirm_time_s = 0.0f;
        this->fall_emergency_time_s = 0.0f;
        this->fall_imu_bad_time_s = 0.0f;
        this->fall_upright_time_s = 0.0f;
        this->fall_shadow_trigger_reported = false;
        return;
    }

    if (this->fall_protection_latched)
    {
        this->fsm.RequestStateChange("RLFSMStateFallDamping");
        return;
    }

    const float confirm_tilt_deg = this->params.Get<float>(
        "fall_confirm_tilt_deg", 75.0f);
    const float confirm_duration_s = std::max(0.0f, this->params.Get<float>(
        "fall_confirm_duration_s", 0.60f));
    const float emergency_tilt_deg = this->params.Get<float>(
        "fall_emergency_tilt_deg", 85.0f);
    const float emergency_duration_s = std::max(0.0f, this->params.Get<float>(
        "fall_emergency_duration_s", 0.08f));
    const float candidate_reset_tilt_deg = this->params.Get<float>(
        "fall_candidate_reset_tilt_deg", 65.0f);

    if (this->fall_imu_healthy)
    {
        if (this->fall_tilt_deg >= confirm_tilt_deg)
            this->fall_confirm_time_s += update_dt;
        else if (this->fall_tilt_deg <= candidate_reset_tilt_deg)
            this->fall_confirm_time_s = 0.0f;
        else
            this->fall_confirm_time_s = std::max(
                0.0f, this->fall_confirm_time_s - update_dt);

        if (this->fall_tilt_deg >= emergency_tilt_deg)
            this->fall_emergency_time_s += update_dt;
        else
            this->fall_emergency_time_s = 0.0f;
    }
    else
    {
        this->fall_confirm_time_s = 0.0f;
        this->fall_emergency_time_s = 0.0f;
    }

    int reason = 0;
    if (this->fall_imu_bad_time_s >= imu_timeout_s)
        reason = 3;
    else if (this->fall_emergency_time_s >= emergency_duration_s)
        reason = 2;
    else if (this->fall_confirm_time_s >= confirm_duration_s)
        reason = 1;
    if (reason == 0) return;

    const bool shadow_mode = this->params.Get<bool>(
        "fall_protection_shadow_mode", false);
    if (shadow_mode)
    {
        if (!this->fall_shadow_trigger_reported)
        {
            this->fall_shadow_trigger_reported = true;
            std::cout << std::endl << LOGGER::WARNING
                      << "[Fall protection shadow] would trigger: reason="
                      << reason << " tilt_deg=" << this->fall_tilt_deg
                      << " confirm_s=" << this->fall_confirm_time_s
                      << " emergency_s=" << this->fall_emergency_time_s
                      << " imu_bad_s=" << this->fall_imu_bad_time_s
                      << std::endl;
        }
        return;
    }

    this->fall_protection_latched = true;
    this->fall_trigger_reason = reason;
    ++this->fall_trigger_count;
    this->fall_upright_time_s = 0.0f;
    this->rl_init_done.store(false);
    this->control.ClearTeleopCommand();
    this->control.teleop_deadman_active = false;
    this->ResetPolicyCommandState();
    std::cout << std::endl << LOGGER::ERROR
              << "[Fall protection] LATCHED: reason=" << reason
              << " tilt_deg=" << this->fall_tilt_deg
              << ". Switching to joint damping; automatic RL recovery is disabled."
              << std::endl;
    this->fsm.RequestStateChange("RLFSMStateFallDamping");
}

bool RL::CanRearmFallProtection() const
{
    if (!this->fall_protection_latched || !this->fall_imu_healthy)
        return false;
    const float upright_hold_s = std::max(0.0f, this->params.Get<float>(
        "fall_rearm_upright_hold_s", 1.0f));
    return this->fall_upright_time_s >= upright_hold_s;
}

void RL::ClearFallProtectionLatch()
{
    this->fall_protection_latched = false;
    this->fall_trigger_reason = 0;
    this->fall_confirm_time_s = 0.0f;
    this->fall_emergency_time_s = 0.0f;
    this->fall_imu_bad_time_s = 0.0f;
    this->fall_upright_time_s = 0.0f;
    this->fall_shadow_trigger_reported = false;
    this->ResetPolicyCommandState();
    std::cout << std::endl << LOGGER::INFO
              << "[Fall protection] Latch cleared; Passive is active. "
                 "Press '0' to get up only after checking the robot and surroundings."
              << std::endl;
}

void RL::BeginPolicyEntryTransition(const RobotState<float>& policy_state)
{
    this->policy_entry_hold_pos = policy_state.motor_state.q;
    const size_t num_dofs = static_cast<size_t>(std::max(0, this->params.Get<int>("num_of_dofs")));
    this->policy_entry_transition_active = num_dofs > 0 &&
        this->policy_entry_hold_pos.size() >= num_dofs;
    this->policy_entry_policy_seen = false;
    this->policy_entry_transition_percent = 0.0f;
}

void RL::CancelPolicyEntryTransition()
{
    this->policy_entry_hold_pos.clear();
    this->policy_entry_transition_active = false;
    this->policy_entry_policy_seen = false;
    this->policy_entry_transition_percent = 0.0f;
}

void RL::InitJointNum(size_t num_joints)
{
    this->robot_state.motor_state.resize(num_joints);
    this->start_state.motor_state.resize(num_joints);
    this->now_state.motor_state.resize(num_joints);
    this->robot_command.motor_command.resize(num_joints);
}

void RL::InitRL(const std::string& robot_config_path)
{
    std::lock_guard<std::mutex> lock(this->model_mutex);

    this->ReadYaml(robot_config_path, "config.yaml");

    // init joint num first
    this->InitJointNum(this->params.Get<int>("num_of_dofs"));

    // init rl
    this->InitObservations();
    this->InitOutputs();
    this->InitControl();

    // init obs history
    const auto& observations_history = this->params.Get<std::vector<int>>("observations_history");  // avoid dangling reference
    if (!observations_history.empty())
    {
        int history_length = *std::max_element(observations_history.begin(), observations_history.end()) + 1;
        this->history_obs_buf = ObservationBuffer(1, this->obs_dims, history_length, this->params.Get<std::string>("observations_history_priority"));
    }

    // init model
    std::string model_path = BuildPolicyPath(robot_config_path, this->params.Get<std::string>("model_name"));
    this->model = InferenceRuntime::ModelFactory::load_model(model_path);
    if (!this->model)
    {
        throw std::runtime_error("Failed to load model from: " + model_path);
    }
    this->ResetPolicyCommandState();
    this->OnPolicyConfigLoaded();
}


void RL::ComputeOutput(const std::vector<float> &actions,
                       std::vector<float> &output_dof_pos,
                       std::vector<float> &output_dof_vel,
                       std::vector<float> &output_dof_tau)
{
    // 1) clip policy actions (match training: self.actions = clip(actions))
    std::vector<float> clipped_actions = clamp(
        actions,
        this->params.Get<std::vector<float>>("clip_actions_lower"),
        this->params.Get<std::vector<float>>("clip_actions_upper")
    );

    // 2) IMPORTANT: cache last executed policy action for next observation step
    // Training puts self.actions (NOT scaled) into obs.
    this->obs.actions = clipped_actions;

    // 3) then compute PD targets/torques using scaled action (match training _compute_torques)
    std::vector<float> actions_scaled = clipped_actions * this->params.Get<std::vector<float>>("action_scale");

    std::vector<float> pos_actions_scaled = actions_scaled;
    std::vector<float> vel_actions_scaled(actions.size(), 0.0f);

    for (int i : this->params.Get<std::vector<int>>("wheel_indices"))
    {
        pos_actions_scaled[i] = 0.0f;
        vel_actions_scaled[i] = actions_scaled[i];
    }

    std::vector<float> all_actions_scaled = pos_actions_scaled + vel_actions_scaled;

    // position target = default + scaled_action  (same as training)
    output_dof_pos = pos_actions_scaled + this->params.Get<std::vector<float>>("default_dof_pos");
    output_dof_vel = vel_actions_scaled;

    // PD torque: kp*(scaled_action + default - q) - kd*dq   (same as training)
    output_dof_tau =
        this->params.Get<std::vector<float>>("rl_kp") *
            (all_actions_scaled + this->params.Get<std::vector<float>>("default_dof_pos") - this->obs.dof_pos)
        - this->params.Get<std::vector<float>>("rl_kd") * this->obs.dof_vel;

    output_dof_tau = clamp(output_dof_tau,
                           -this->params.Get<std::vector<float>>("torque_limits"),
                           this->params.Get<std::vector<float>>("torque_limits"));
}


int RL::InverseJointMapping(int idx) const
{
    // Policy YAMLs own the active RL coordinate system.  Fall back to the
    // base FSM mapping for callers that use this helper before RL is loaded.
    auto joint_mapping = this->params.Get<std::vector<int>>(
        "policy_joint_mapping",
        this->params.Get<std::vector<int>>("fsm_joint_mapping"));
    for (size_t i = 0; i < joint_mapping.size(); ++i) {
        if (joint_mapping[i] == idx) return (int)i;
    }
    return -1;
}

void RL::TorqueProtect(const std::vector<float>& origin_output_dof_tau)
{
    std::vector<int> out_of_range_indices;
    std::vector<float> out_of_range_values;
    for (size_t i = 0; i < origin_output_dof_tau.size(); ++i)
    {
        float torque_value = origin_output_dof_tau[i];
        float limit_lower = -this->params.Get<std::vector<float>>("torque_limits")[i];
        float limit_upper = this->params.Get<std::vector<float>>("torque_limits")[i];

        if (torque_value < limit_lower || torque_value > limit_upper)
        {
            out_of_range_indices.push_back(i);
            out_of_range_values.push_back(torque_value);
        }
    }
    if (!out_of_range_indices.empty())
    {
        for (size_t i = 0; i < out_of_range_indices.size(); ++i)
        {
            int index = out_of_range_indices[i];
            float value = out_of_range_values[i];
            float limit_lower = -this->params.Get<std::vector<float>>("torque_limits")[index];
            float limit_upper = this->params.Get<std::vector<float>>("torque_limits")[index];

            std::cout << LOGGER::WARNING << "Torque(" << index + 1 << ")=" << value << " out of range(" << limit_lower << ", " << limit_upper << ")" << std::endl;
        }
        // Just a reminder, no protection
        // this->control.SetKeyboard(Input::Keyboard::P);
        std::cout << LOGGER::INFO << "Switching to STATE_POS_GETDOWN"<< std::endl;
    }
}

void RL::AttitudeProtect(const std::vector<float> &quaternion, float pitch_threshold, float roll_threshold)
{
    // Use QuaternionToEuler from vector_math.hpp
    std::vector<float> euler = QuaternionToEuler(quaternion);
    float roll = euler[0] * 57.2958f;   // Convert to degrees
    float pitch = euler[1] * 57.2958f;

    if (std::fabs(roll) > roll_threshold)
    {
        this->control.SetKeyboard(Input::Keyboard::P);
        std::cout << LOGGER::WARNING << "Roll exceeds " << roll_threshold << " degrees. Current: " << roll << " degrees." << std::endl;
    }
    if (std::fabs(pitch) > pitch_threshold)
    {
        this->control.SetKeyboard(Input::Keyboard::P);
        std::cout << LOGGER::WARNING << "Pitch exceeds " << pitch_threshold << " degrees. Current: " << pitch << " degrees." << std::endl;
    }
}

#include <termios.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>

static int kbhit()
{
    static bool initialized = false;
    static termios original_term;

    // Initialize terminal to non-canonical mode on first call
    if (!initialized)
    {
        if (tcgetattr(STDIN_FILENO, &original_term) != 0)
        {
            return -2;
        }

        termios new_term = original_term;
        new_term.c_lflag &= ~(ICANON | ECHO);  // Disable canonical mode and echo
        new_term.c_cc[VMIN] = 0;   // Non-blocking read
        new_term.c_cc[VTIME] = 0;  // No timeout

        if (tcsetattr(STDIN_FILENO, TCSANOW, &new_term) != 0)
        {
            return -2;
        }

        // Register cleanup function to restore terminal on exit
        static bool cleanup_registered = false;
        if (!cleanup_registered)
        {
            std::atexit([]() {
                tcsetattr(STDIN_FILENO, TCSANOW, &original_term);
            });
            cleanup_registered = true;
        }

        initialized = true;
    }

    // Non-blocking read of a single character
    char c;
    errno = 0;
    int result = read(STDIN_FILENO, &c, 1);

    if (result == 1)
    {
        return static_cast<unsigned char>(c);
    }
    if (result == 0 || errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
    {
        return -1;
    }
    return -2;
}

void RL::KeyboardInterface()
{
    int c = kbhit();
    const double now = SteadyTimeSec();
    std::lock_guard<std::mutex> input_lock(this->control_mutex);
    this->control.MarkKeyboardHeartbeat(now, c >= -1);
    if (c > 0)
    {
        const char raw_key = static_cast<char>(c);
        switch (c)
        {
        case '0': this->control.SetKeyboard(Input::Keyboard::Num0, raw_key, now); break;
        case '1': this->control.SetKeyboard(Input::Keyboard::Num1, raw_key, now); break;
        case '2': this->control.SetKeyboard(Input::Keyboard::Num2, raw_key, now); break;
        case '3': this->control.SetKeyboard(Input::Keyboard::Num3, raw_key, now); break;
        case '4': this->control.SetKeyboard(Input::Keyboard::Num4, raw_key, now); break;
        case '5': this->control.SetKeyboard(Input::Keyboard::Num5, raw_key, now); break;
        case '6': this->control.SetKeyboard(Input::Keyboard::Num6, raw_key, now); break;
        case '7': this->control.SetKeyboard(Input::Keyboard::Num7, raw_key, now); break;
        case '9': this->control.SetKeyboard(Input::Keyboard::Num9, raw_key, now); break;
        case 'a': case 'A': this->control.SetKeyboard(Input::Keyboard::A, raw_key, now); break;
        case 'b': case 'B': this->control.SetKeyboard(Input::Keyboard::B, raw_key, now); break;
        case 'c': case 'C': this->control.SetKeyboard(Input::Keyboard::C, raw_key, now); break;
        case 'd': case 'D': this->control.SetKeyboard(Input::Keyboard::D, raw_key, now); break;
        case 'e': case 'E': this->control.SetKeyboard(Input::Keyboard::E, raw_key, now); break;
        case 'f': case 'F': this->control.SetKeyboard(Input::Keyboard::F, raw_key, now); break;
        case 'g': case 'G': this->control.SetKeyboard(Input::Keyboard::G, raw_key, now); break;
        case 'h': case 'H': this->control.SetKeyboard(Input::Keyboard::H, raw_key, now); break;
        case 'i': case 'I': this->control.SetKeyboard(Input::Keyboard::I, raw_key, now); break;
        case 'j': case 'J': this->control.SetKeyboard(Input::Keyboard::J, raw_key, now); break;
        case 'k': case 'K': this->control.SetKeyboard(Input::Keyboard::K, raw_key, now); break;
        case 'l': case 'L': this->control.SetKeyboard(Input::Keyboard::L, raw_key, now); break;
        case 'm': case 'M': this->control.SetKeyboard(Input::Keyboard::M, raw_key, now); break;
        case 'n': case 'N': this->control.SetKeyboard(Input::Keyboard::N, raw_key, now); break;
        case 'o': case 'O': this->control.SetKeyboard(Input::Keyboard::O, raw_key, now); break;
        case 'p': case 'P': this->control.SetKeyboard(Input::Keyboard::P, raw_key, now); break;
        case 'q': case 'Q': this->control.SetKeyboard(Input::Keyboard::Q, raw_key, now); break;
        case 'r': case 'R': this->control.SetKeyboard(Input::Keyboard::R, raw_key, now); break;
        case 's': case 'S': this->control.SetKeyboard(Input::Keyboard::S, raw_key, now); break;
        case 't': case 'T': this->control.SetKeyboard(Input::Keyboard::T, raw_key, now); break;
        case 'u': case 'U': this->control.SetKeyboard(Input::Keyboard::U, raw_key, now); break;
        case 'v': case 'V': this->control.SetKeyboard(Input::Keyboard::V, raw_key, now); break;
        case 'w': case 'W': this->control.SetKeyboard(Input::Keyboard::W, raw_key, now); break;
        case 'x': case 'X': this->control.SetKeyboard(Input::Keyboard::X, raw_key, now); break;
        case 'y': case 'Y': this->control.SetKeyboard(Input::Keyboard::Y, raw_key, now); break;
        case 'z': case 'Z': this->control.SetKeyboard(Input::Keyboard::Z, raw_key, now); break;
        case ',': case '.': case '<': case '>': this->control.SetRawKeyboard(raw_key, now); break;
        case ']':
            this->control.ToggleTerrainLabel(
                Input::TerrainLabel::StairsUp, raw_key, now);
            std::cout << "\n[Terrain label] "
                      << Input::TerrainLabelName(this->control.terrain_label)
                      << " (] toggles STAIRS_UP)" << std::endl;
            break;
        case '\\':
            this->control.ToggleTerrainLabel(
                Input::TerrainLabel::StairsDown, raw_key, now);
            std::cout << "\n[Terrain label] "
                      << Input::TerrainLabelName(this->control.terrain_label)
                      << " (\\ toggles STAIRS_DOWN)" << std::endl;
            break;
        case ';':
            this->control.ToggleTerrainLabel(
                Input::TerrainLabel::TransitionUnknown, raw_key, now);
            std::cout << "\n[Terrain label] "
                      << Input::TerrainLabelName(this->control.terrain_label)
                      << " (; toggles TRANSITION/UNKNOWN)" << std::endl;
            break;
        case ' ': this->control.SetKeyboard(Input::Keyboard::Space, raw_key, now); break;
        case '\n': case '\r': this->control.SetKeyboard(Input::Keyboard::Enter, raw_key, now); break;
        case 27:  // Escape sequence (for arrow keys on Unix/Linux/macOS)
        {
            char seq[2];
            // Try to read escape sequence non-blockingly
            if (read(STDIN_FILENO, &seq[0], 1) == 1)
            {
                if (seq[0] == '[')
                {
                    if (read(STDIN_FILENO, &seq[1], 1) == 1)
                    {
                        switch (seq[1])
                        {
                        case 'A': this->control.SetKeyboard(Input::Keyboard::Up); break;
                        case 'B': this->control.SetKeyboard(Input::Keyboard::Down); break;
                        case 'C': this->control.SetKeyboard(Input::Keyboard::Right); break;
                        case 'D': this->control.SetKeyboard(Input::Keyboard::Left); break;
                        default: break;
                        }
                    }
                }
                else
                {
                    // Plain escape key
                    this->control.SetKeyboard(Input::Keyboard::Escape, raw_key, now);
                }
            }
            else
            {
                // Plain escape key
                this->control.SetKeyboard(Input::Keyboard::Escape, raw_key, now);
            }
        } break;
        default:  break;
        }
    }
}

template <typename T>
std::vector<T> ReadVectorFromYaml(const YAML::Node &node)
{
    std::vector<T> values;
    for (const auto &val : node)
    {
        values.push_back(val.as<T>());
    }
    return values;
}

void RL::ReadYaml(const std::string& file_path, const std::string& file_name)
{
    std::string config_path = BuildPolicyPath(file_path, file_name);
    YAML::Node config;
    try
    {
        config = YAML::LoadFile(config_path)[file_path];
    }
    catch (YAML::BadFile &e)
    {
        std::cout << LOGGER::ERROR << "The file '" << config_path << "' does not exist" << std::endl;
        return;
    }

    for (auto it = config.begin(); it != config.end(); ++it)
    {
        std::string key = it->first.as<std::string>();
        this->params.config_node[key] = it->second;
    }
}


bool RLFSMState::Interpolate(
    float& percent,
    const std::vector<float>& start_pos,
    const std::vector<float>& target_pos,
    float duration_seconds,
    const std::string& description,
    bool use_fixed_gains)
{
    if (percent >= 1.0f)
    {
        return false;
    }

    if (percent == 0.0f)
    {
        float max_diff = 0.0f;
        for (size_t i = 0; i < start_pos.size() && i < target_pos.size(); ++i)
        {
            max_diff = std::max(max_diff, std::abs(start_pos[i] - target_pos[i]));
        }

        if (max_diff < 0.1f)
        {
            percent = 1.0f;
        }
    }

    // FSM states run in the hardware control thread, not at the policy
    // decimation rate.  Use the real control period so the configured slow
    // get-up durations are honoured on the board.
    const float control_rate_hz = rl.params.Get<float>("loco_control_rate_hz", 0.0f);
    const float interpolation_dt = control_rate_hz > 0.0f
        ? 1.0f / control_rate_hz
        : std::max(1e-4f, rl.params.Get<float>("dt", 0.005f));
    int required_frames = std::max(1, static_cast<int>(std::ceil(duration_seconds / interpolation_dt)));
    float step = 1.0f / required_frames;

    percent += step;
    percent = std::min(percent, 1.0f);

    auto kp = use_fixed_gains ? rl.params.Get<std::vector<float>>("fixed_kp") : rl.params.Get<std::vector<float>>("rl_kp");
    auto kd = use_fixed_gains ? rl.params.Get<std::vector<float>>("fixed_kd") : rl.params.Get<std::vector<float>>("rl_kd");

    for (int i = 0; i < rl.params.Get<int>("num_of_dofs"); ++i)
    {
        fsm_command->motor_command.q[i] = (1 - percent) * start_pos[i] + percent * target_pos[i];
        fsm_command->motor_command.dq[i] = 0;
        fsm_command->motor_command.kp[i] = kp[i];
        fsm_command->motor_command.kd[i] = kd[i];
        fsm_command->motor_command.tau[i] = 0;
    }

    if (!description.empty())
    {
        LOGGER::PrintProgress(percent, description);
    }

    if (percent >= 1.0f)
    {
        return false;
    }

    return true;
}

void RLFSMState::RLControl()
{
    const int nd = rl.params.Get<int>("num_of_dofs");
    const double now = SteadyTimeSec();
    const double warning_timeout = std::max(
        0.0, static_cast<double>(rl.params.Get<float>("policy_watchdog_warning_timeout", 0.1f)));
    const double hold_timeout = std::max(
        warning_timeout,
        static_cast<double>(rl.params.Get<float>("policy_watchdog_hold_timeout", 0.5f)));

    PolicyCommandPacket packet;
    PolicyCommandPacket newest;
    bool got_packet = false;
    std::uint64_t drained = 0;
    while (rl.policy_command_queue.try_pop(packet))
    {
        newest = std::move(packet);
        got_packet = true;
        ++drained;
    }
    if (drained > 1) rl.policy_packets_skipped += drained - 1;

    if (got_packet)
    {
        const auto finite_vector = [](const std::vector<float>& values) {
            return std::all_of(values.begin(), values.end(), [](float value) {
                return std::isfinite(value);
            });
        };
        const bool valid = newest.dof_pos.size() >= static_cast<size_t>(nd) &&
            newest.dof_vel.size() >= static_cast<size_t>(nd) &&
            newest.dof_tau.size() >= static_cast<size_t>(nd) &&
            newest.raw_actions.size() >= static_cast<size_t>(nd) &&
            newest.clipped_actions.size() >= static_cast<size_t>(nd) &&
            finite_vector(newest.dof_pos) && finite_vector(newest.dof_vel) &&
            finite_vector(newest.dof_tau) && finite_vector(newest.raw_actions) &&
            finite_vector(newest.clipped_actions);
        if (valid)
        {
            rl.last_policy_command = std::move(newest);
            rl.last_queue_pop_rl_step = rl.last_policy_command.sequence;
            rl.last_valid_policy_packet_time_s =
                rl.last_policy_command.push_time_s > 0.0 &&
                rl.last_policy_command.push_time_s <= now
                    ? rl.last_policy_command.push_time_s : now;
            rl.last_policy_apply_time_s = now;
            if (rl.policy_watchdog_warning_active && !rl.policy_safe_hold_active)
            {
                std::cout << std::endl << LOGGER::INFO
                          << "Policy output watchdog recovered" << std::endl;
                rl.policy_watchdog_warning_active = false;
            }
        }
        else
        {
            ++rl.invalid_policy_packets;
        }
    }

    const bool have_valid_packet = rl.last_valid_policy_packet_time_s > 0.0;
    const double age_s = have_valid_packet
        ? now - rl.last_valid_policy_packet_time_s
        : now - rl.policy_watchdog_start_time_s;
    rl.last_command_age_ms = std::max(0.0, age_s * 1000.0);
    rl.last_command_metadata_valid = have_valid_packet &&
        age_s <= warning_timeout && !rl.policy_safe_hold_active;

    if (age_s > warning_timeout && !rl.policy_watchdog_warning_active)
    {
        rl.policy_watchdog_warning_active = true;
        std::cout << std::endl << LOGGER::WARNING
                  << "Policy output stale for " << rl.last_command_age_ms << " ms" << std::endl;
    }

    if (age_s > hold_timeout && !rl.policy_safe_hold_active)
    {
        rl.policy_safe_hold_active = true;
        rl.policy_safe_hold_pos = fsm_state->motor_state.q;
        rl.control.ClearTeleopCommand();
        rl.control.teleop_deadman_active = false;
        std::cout << std::endl << LOGGER::ERROR
                  << "Policy output watchdog latched current-pose hold; exit and re-enter RL to recover"
                  << std::endl;
    }

    const auto rl_kp = rl.params.Get<std::vector<float>>("rl_kp");
    const auto rl_kd = rl.params.Get<std::vector<float>>("rl_kd");
    auto fixed_kp = rl.params.Get<std::vector<float>>("fixed_kp");
    auto fixed_kd = rl.params.Get<std::vector<float>>("fixed_kd");
    if (fixed_kp.size() < static_cast<size_t>(nd)) fixed_kp = rl_kp;
    if (fixed_kd.size() < static_cast<size_t>(nd)) fixed_kd = rl_kd;

    const bool entry_hold_valid = rl.policy_entry_transition_active &&
        rl.policy_entry_hold_pos.size() >= static_cast<size_t>(nd);

    if (rl.policy_safe_hold_active)
    {
        auto kp = rl.params.Get<std::vector<float>>("policy_watchdog_hold_kp");
        auto kd = rl.params.Get<std::vector<float>>("policy_watchdog_hold_kd");
        if (kp.size() < static_cast<size_t>(nd)) kp = rl_kp;
        if (kd.size() < static_cast<size_t>(nd)) kd = rl_kd;
        if (rl.policy_safe_hold_pos.size() < static_cast<size_t>(nd))
            rl.policy_safe_hold_pos = fsm_state->motor_state.q;
        for (int i = 0; i < nd; ++i)
        {
            fsm_command->motor_command.q[i] = rl.policy_safe_hold_pos[i];
            fsm_command->motor_command.dq[i] = 0.0f;
            fsm_command->motor_command.kp[i] = kp[i];
            fsm_command->motor_command.kd[i] = kd[i];
            fsm_command->motor_command.tau[i] = 0.0f;
        }
        return;
    }

    if (!have_valid_packet)
    {
        // On entry to locomotion, the policy thread may not yet have produced
        // its first packet.  Hold the measured pose in the *active policy
        // coordinates* instead of re-sending a command left by a non-RL FSM
        // state, whose joint ordering can be different.
        for (int i = 0; i < nd; ++i)
        {
            fsm_command->motor_command.q[i] = entry_hold_valid
                ? rl.policy_entry_hold_pos[i] : fsm_state->motor_state.q[i];
            fsm_command->motor_command.dq[i] = 0.0f;
            fsm_command->motor_command.kp[i] = entry_hold_valid ? fixed_kp[i] : rl_kp[i];
            fsm_command->motor_command.kd[i] = entry_hold_valid ? fixed_kd[i] : rl_kd[i];
            fsm_command->motor_command.tau[i] = 0.0f;
        }
        return;
    }

    float transition_percent = 1.0f;
    bool entry_transition_completed = false;
    if (entry_hold_valid)
    {
        if (!rl.policy_entry_policy_seen)
        {
            rl.policy_entry_policy_seen = true;
            rl.policy_entry_transition_percent = 0.0f;
        }

        const float duration_s = std::max(
            0.0f, rl.params.Get<float>("policy_entry_transition_duration", 0.75f));
        const float control_rate_hz = rl.params.Get<float>("loco_control_rate_hz", 0.0f);
        const float control_dt = control_rate_hz > 0.0f
            ? 1.0f / control_rate_hz
            : std::max(1e-4f, rl.params.Get<float>("dt", 0.005f));
        if (duration_s <= 0.0f)
        {
            rl.policy_entry_transition_percent = 1.0f;
        }
        else
        {
            rl.policy_entry_transition_percent = std::min(
                1.0f, rl.policy_entry_transition_percent + control_dt / duration_s);
        }
        transition_percent = rl.policy_entry_transition_percent;
        if (transition_percent >= 1.0f)
        {
            entry_transition_completed = true;
        }
    }

    for (int i = 0; i < nd; ++i)
    {
        const float hold_pos = entry_hold_valid ? rl.policy_entry_hold_pos[i] : 0.0f;
        fsm_command->motor_command.q[i] = entry_hold_valid
            ? (1.0f - transition_percent) * hold_pos +
                transition_percent * rl.last_policy_command.dof_pos[i]
            : rl.last_policy_command.dof_pos[i];
        fsm_command->motor_command.dq[i] = rl.last_policy_command.dof_vel[i];
        fsm_command->motor_command.kp[i] = entry_hold_valid
            ? (1.0f - transition_percent) * fixed_kp[i] + transition_percent * rl_kp[i]
            : rl_kp[i];
        fsm_command->motor_command.kd[i] = entry_hold_valid
            ? (1.0f - transition_percent) * fixed_kd[i] + transition_percent * rl_kd[i]
            : rl_kd[i];
        fsm_command->motor_command.tau[i] = 0.0f;
    }
    if (entry_transition_completed)
    {
        rl.CancelPolicyEntryTransition();
    }
}
