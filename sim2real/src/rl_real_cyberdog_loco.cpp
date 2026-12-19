// Modified for CyberDog blind locomotion and offline policy checks.
#include "rl_real_cyberdog_loco.hpp"
#include "fsm_cyberdog.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <termios.h>
#include <unistd.h>

namespace
{

volatile std::sig_atomic_t g_shutdown_signal_count = 0;

double SteadyTimeSec()
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string FileFnv1a64(const std::string& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) return "unavailable";
    std::uint64_t hash = 14695981039346656037ull;
    std::array<char, 8192> buffer{};
    while (input)
    {
        input.read(buffer.data(), buffer.size());
        const std::streamsize count = input.gcount();
        for (std::streamsize i = 0; i < count; ++i)
        {
            hash ^= static_cast<unsigned char>(buffer[static_cast<size_t>(i)]);
            hash *= 1099511628211ull;
        }
    }
    std::ostringstream encoded;
    encoded << std::hex << std::setfill('0') << std::setw(16) << hash;
    return encoded.str();
}

std::array<float, 3> ReadTripletParam(const YamlParams& params,
                                      const std::string& key,
                                      const std::array<float, 3>& defaults)
{
    const auto values = params.Get<std::vector<float>>(key);
    if (values.size() < 3) return defaults;
    return {values[0], values[1], values[2]};
}

std::array<float, 12> ReadDoFParam(const YamlParams& params,
                                   const std::string& key,
                                   float fallback)
{
    std::array<float, 12> out{};
    out.fill(fallback);
    const auto values = params.Get<std::vector<float>>(key);
    for (size_t i = 0; i < out.size() && i < values.size(); ++i) out[i] = values[i];
    return out;
}

} // namespace

RL_Real_CyberdogLoco::RL_Real_CyberdogLoco(bool check_only) : RL()
{
    this->ang_vel_axis = "body";
    this->robot_name = "cyberdog";
    this->ReadYaml(this->robot_name, "base.yaml");
    this->shutdown_getdown_timeout_s_ = std::max(
        2.5, static_cast<double>(this->params.Get<float>(
            "shutdown_getdown_timeout_s", 5.0f)));
    if (this->params.Get<bool>("fall_protection_enabled", false))
    {
        const float reset_tilt = this->params.Get<float>(
            "fall_candidate_reset_tilt_deg", 65.0f);
        const float confirm_tilt = this->params.Get<float>(
            "fall_confirm_tilt_deg", 75.0f);
        const float emergency_tilt = this->params.Get<float>(
            "fall_emergency_tilt_deg", 85.0f);
        const float rearm_tilt = this->params.Get<float>(
            "fall_rearm_tilt_deg", 45.0f);
        const float confirm_duration = this->params.Get<float>(
            "fall_confirm_duration_s", 0.60f);
        const float emergency_duration = this->params.Get<float>(
            "fall_emergency_duration_s", 0.08f);
        const float imu_timeout = this->params.Get<float>(
            "fall_imu_stale_timeout_s", 0.20f);
        const float rearm_hold = this->params.Get<float>(
            "fall_rearm_upright_hold_s", 1.0f);
        const float damping_kp = this->params.Get<float>(
            "fall_damping_kp", 0.0f);
        const float damping_kd = this->params.Get<float>(
            "fall_damping_kd", 8.0f);
        if (!(rearm_tilt >= 0.0f && rearm_tilt < reset_tilt &&
              reset_tilt < confirm_tilt && confirm_tilt < emergency_tilt &&
              emergency_tilt <= 180.0f && confirm_duration > 0.0f &&
              emergency_duration > 0.0f && imu_timeout >= 0.02f &&
              rearm_hold > 0.0f && std::fabs(damping_kp) <= 1.0e-6f &&
              damping_kd > 0.0f && damping_kd <= 20.0f &&
              this->params.Get<bool>("fall_manual_rearm_only", true)))
        {
            throw std::runtime_error(
                "invalid fall protection configuration: require manual rearm, "
                "Kp=0, 0<=rearm<reset<confirm<emergency<=180, positive durations, "
                "and 0<Kd<=20");
        }
        this->fall_protection_runtime_enabled = true;
    }
    this->joint_mapping_ = this->ResolveJointMappingOrThrow("fsm_joint_mapping");
    this->fsm_joint_sign_ = this->ResolveJointSignOrThrow("fsm_joint_sign");

    if (FSMManager::GetInstance().IsTypeSupported(this->robot_name))
    {
        auto fsm_ptr = FSMManager::GetInstance().CreateFSM(this->robot_name, this);
        if (fsm_ptr) this->fsm = *fsm_ptr;
    }
    else
    {
        std::cout << LOGGER::ERROR << "[FSM] No FSM registered for robot: "
                  << this->robot_name << std::endl;
    }

    const int nd = this->params.Get<int>("num_of_dofs");
    this->InitJointNum(nd);
    if (nd > 0) this->rl_robot_state_.motor_state.resize(nd);
    this->InitOutputs();
    this->InitControl();

    if (check_only)
    {
        // Exercise the same YAML, model and frame history without opening devices.
        config_name = std::getenv("RL_SAR_POLICY_CONFIG");
        InitRL(robot_name + "/" + config_name);
        obs.base_quat = {1.f, 0.f, 0.f, 0.f};
        for (int frame = 0; frame < 6; ++frame)
        {
            obs.commands = {0.1f * frame, -0.05f, 0.1f};
            obs.actions = Forward();
            std::cout << "ACTION" << std::setprecision(9);
            for (float a : obs.actions) std::cout << " " << a;
            std::cout << std::endl;
        }
        return;
    }
    this->hardware_options_ = this->BuildHardwareOptions();

    if (!this->spi_.Initialize(this->hardware_options_.spi_dev0, this->hardware_options_.spi_dev1))
    {
        throw std::runtime_error("failed to initialize CyberDog SPI devices");
    }
    if (!this->imu_.Start(this->hardware_options_))
    {
        throw std::runtime_error("failed to initialize CyberDog IMU serial");
    }
    if (!this->imu_.WaitForFirstSample(std::chrono::milliseconds(3000)))
    {
        throw std::runtime_error("no valid IMU sample received within 3 seconds");
    }

    const float teleop_update_rate_hz = std::max(1.0f, this->params.Get<float>("teleop_update_rate_hz", 20.0f));
        this->loop_keyboard_ = std::make_shared<LoopFunc>(
            "loop_keyboard", 1.0 / teleop_update_rate_hz,
            std::bind(&RL::KeyboardInterface, this));
    this->loop_rl_ = std::make_shared<LoopFunc>(
        "loop_rl",
        this->params.Get<float>("dt") * this->params.Get<int>("decimation"),
        std::bind(&RL_Real_CyberdogLoco::RunModel, this));

    this->running_.store(true);
    try
    {
        if (this->loop_keyboard_) this->loop_keyboard_->start();
        this->loop_rl_->start();
        this->control_thread_ = std::thread(&RL_Real_CyberdogLoco::ControlLoop, this);
    }
    catch (...)
    {
        this->running_.store(false);
        if (this->loop_keyboard_) this->loop_keyboard_->shutdown();
        if (this->loop_rl_) this->loop_rl_->shutdown();
        if (this->control_thread_.joinable()) this->control_thread_.join();
        throw;
    }

    std::cout << LOGGER::INFO
              << "RL_Real_CyberdogLoco started (control=" << this->hardware_options_.control_rate_hz
              << "Hz, policy_dt=" << this->params.Get<float>("dt") * this->params.Get<int>("decimation")
              << "s)" << std::endl;
}

RL_Real_CyberdogLoco::~RL_Real_CyberdogLoco()
{
    this->ForceStop();
    if (this->loop_keyboard_) this->loop_keyboard_->shutdown();
    if (this->loop_rl_) this->loop_rl_->shutdown();
    if (this->control_thread_.joinable()) this->control_thread_.join();
}

void RL_Real_CyberdogLoco::RequestStop()
{
    this->stop_requested_.store(true);
}

void RL_Real_CyberdogLoco::ForceStop()
{
    this->stop_requested_.store(true);
    this->running_.store(false);
}

void RL_Real_CyberdogLoco::Spin()
{
    double graceful_stop_start_s = 0.0;
    while (this->running_.load())
    {
        const std::sig_atomic_t signal_count = g_shutdown_signal_count;
        if (signal_count >= 1 && !this->stop_requested_.load())
        {
            this->RequestStop();
            graceful_stop_start_s = SteadyTimeSec();
            std::cout << std::endl << LOGGER::WARNING
                      << "[Shutdown] Signal received: stopping motion and running "
                         "the controlled get-down. Press Ctrl+C again to force exit."
                      << std::endl;
        }

        if (this->stop_requested_.load())
        {
            if (graceful_stop_start_s <= 0.0)
                graceful_stop_start_s = SteadyTimeSec();

            if (this->graceful_stop_completed_.load())
            {
                std::cout << LOGGER::INFO
                          << "[Shutdown] Controlled get-down complete; stopping control."
                          << std::endl;
                this->running_.store(false);
                break;
            }

            if (signal_count >= 2 ||
                SteadyTimeSec() - graceful_stop_start_s >=
                    this->shutdown_getdown_timeout_s_)
            {
                std::cout << std::endl << LOGGER::WARNING
                          << "[Shutdown] Forcing control stop before controlled "
                             "get-down completion."
                          << std::endl;
                this->running_.store(false);
                break;
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    if (this->loop_keyboard_) this->loop_keyboard_->shutdown();
    if (this->loop_rl_) this->loop_rl_->shutdown();
    if (this->control_thread_.joinable()) this->control_thread_.join();

    this->spi_.SendZeroCommand(20);
    this->imu_.Stop();
}

cyberdog_loco::HardwareOptions RL_Real_CyberdogLoco::BuildHardwareOptions() const
{
    cyberdog_loco::HardwareOptions options;
    options.spi_dev0 = this->params.Get<std::string>("loco_spi_dev0", options.spi_dev0);
    options.spi_dev1 = this->params.Get<std::string>("loco_spi_dev1", options.spi_dev1);
    options.imu_port = this->params.Get<std::string>("loco_imu_port", options.imu_port);
    options.control_rate_hz = this->params.Get<double>("loco_control_rate_hz", options.control_rate_hz);
    options.imu_discard_samples = this->params.Get<int>("loco_imu_discard_samples", options.imu_discard_samples);
    options.imu_bias_estimation = this->params.Get<bool>("loco_imu_bias_estimation", options.imu_bias_estimation);
    options.imu_adaptive_gain = this->params.Get<bool>("loco_imu_adaptive_gain", options.imu_adaptive_gain);
    options.imu_free_acc_pred = this->params.Get<bool>("loco_imu_free_acc_pred", options.imu_free_acc_pred);
    options.imu_gain_acc = this->params.Get<double>("loco_imu_gain_acc", options.imu_gain_acc);
    options.imu_delt_roll = this->params.Get<double>("loco_imu_delt_roll", options.imu_delt_roll);
    options.imu_delt_pitch = this->params.Get<double>("loco_imu_delt_pitch", options.imu_delt_pitch);
    if (options.control_rate_hz < 100.0) options.control_rate_hz = 500.0;
    return options;
}

cyberdog_loco::SpiData RL_Real_CyberdogLoco::CopySpiData() const
{
    std::lock_guard<std::mutex> lock(this->spi_mutex_);
    return this->spi_data_;
}

std::array<int, 12> RL_Real_CyberdogLoco::ResolveJointMappingOrThrow(const std::string& key) const
{
    const auto mapping = this->params.Get<std::vector<int>>(key);
    if (mapping.size() != 12)
    {
        throw std::runtime_error("[Cyberdog] '" + key + "' must contain exactly 12 joint indices");
    }
    std::array<int, 12> parsed{};
    std::array<bool, 12> used{};
    for (size_t i = 0; i < mapping.size(); ++i)
    {
        if (mapping[i] < 0 || mapping[i] >= 12 || used[mapping[i]])
        {
            throw std::runtime_error("[Cyberdog] '" + key + "' must be a permutation of [0, ..., 11]");
        }
        parsed[i] = mapping[i];
        used[mapping[i]] = true;
    }
    return parsed;
}

std::array<float, 12> RL_Real_CyberdogLoco::ResolveJointSignOrThrow(const std::string& key) const
{
    const auto signs = this->params.Get<std::vector<float>>(key);
    if (signs.size() != 12)
    {
        throw std::runtime_error("[Cyberdog] '" + key + "' must contain exactly 12 signs");
    }
    std::array<float, 12> parsed{};
    for (size_t i = 0; i < signs.size(); ++i)
    {
        if (std::fabs(std::fabs(signs[i]) - 1.0f) > 1.0e-4f)
        {
            throw std::runtime_error("[Cyberdog] '" + key + "' values must be +1 or -1");
        }
        parsed[i] = signs[i] > 0.0f ? 1.0f : -1.0f;
    }
    return parsed;
}

bool RL_Real_CyberdogLoco::IsRLLocomotionState() const
{
    return this->fsm.current_state_ &&
           this->fsm.current_state_->GetStateName() == "RLFSMStateRLLocomotion";
}

const std::array<int, 12>& RL_Real_CyberdogLoco::ActiveCommandJointMapping() const
{
    return (this->policy_joint_adapter_ready_.load(std::memory_order_acquire) && this->IsRLLocomotionState())
        ? this->policy_joint_mapping_ : this->joint_mapping_;
}

const std::array<float, 12>& RL_Real_CyberdogLoco::ActiveCommandJointSign() const
{
    return (this->policy_joint_adapter_ready_.load(std::memory_order_acquire) && this->IsRLLocomotionState())
        ? this->policy_joint_sign_ : this->fsm_joint_sign_;
}

const std::array<int, 12>& RL_Real_CyberdogLoco::ActiveObservationJointMapping() const
{
    return (this->policy_joint_adapter_ready_.load(std::memory_order_acquire) && this->IsRLLocomotionState())
        ? this->policy_obs_joint_mapping_ : this->joint_mapping_;
}

const std::array<float, 12>& RL_Real_CyberdogLoco::ActiveObservationJointSign() const
{
    return (this->policy_joint_adapter_ready_.load(std::memory_order_acquire) && this->IsRLLocomotionState())
        ? this->policy_obs_joint_sign_ : this->fsm_joint_sign_;
}

void RL_Real_CyberdogLoco::OnPolicyConfigLoaded()
{
    this->policy_joint_adapter_ready_.store(false, std::memory_order_release);
    this->policy_joint_mapping_ = this->ResolveJointMappingOrThrow("policy_joint_mapping");
    this->policy_joint_sign_ = this->ResolveJointSignOrThrow("policy_joint_sign");
    this->policy_obs_joint_mapping_ = this->ResolveJointMappingOrThrow("obs_joint_mapping");
    this->policy_obs_joint_sign_ = this->ResolveJointSignOrThrow("obs_joint_sign");
    this->policy_history_initialized_ = false;
    this->ValidateSelectedPolicyContract();
    this->policy_joint_adapter_ready_.store(true, std::memory_order_release);
    const auto teleop_limits = ReadTripletParam(
        this->params, "teleop_command_limits", {1.0f, 0.5f, 0.5f});
    const float linear_step = std::fabs(
        this->params.Get<float>("teleop_linear_step", 0.1f));
    const float angular_step = std::fabs(
        this->params.Get<float>("teleop_angular_step", 0.1f));
    // OnPolicyConfigLoaded() is reached from FSM::Run() while the 500 Hz
    // control thread already owns control_mutex. Do not lock it recursively:
    // InitRL() called InitControl() immediately before this callback, so these
    // values are exactly the clamped initial speed settings.
    const float linear_speed_limit = std::max(
        std::fabs(teleop_limits[0]), std::fabs(teleop_limits[1]));
    const float angular_speed_limit = std::fabs(teleop_limits[2]);
    const float linear_speed = std::min(
        std::fabs(this->params.Get<float>("teleop_initial_linear_speed", 0.1f)),
        linear_speed_limit);
    const float angular_speed = std::min(
        std::fabs(this->params.Get<float>("teleop_initial_angular_speed", 0.1f)),
        angular_speed_limit);
    this->prev_status_speed_ = {-1.0f, -1.0f};
    std::cout << LOGGER::INFO
              << "[Cyberdog] Loaded YAML policy joint adapter (mapping/sign, observation mapping/sign)"
              << std::endl;
    std::cout << "\n[Teleop speed controls]\n"
              << "  q/Q : linear +, angular +     z/Z : linear -, angular -\n"
              << "  w/W : linear +                x/X : linear -\n"
              << "  e/E : angular +               c/C : angular -\n"
              << "  step: linear " << std::fixed << std::setprecision(2)
              << linear_step << " m/s, angular " << angular_step << " rad/s\n"
              << "  limits: x +/-" << std::fabs(teleop_limits[0])
              << " m/s, y +/-" << std::fabs(teleop_limits[1])
              << " m/s, yaw +/-" << std::fabs(teleop_limits[2]) << " rad/s\n"
              << "  current: linear " << linear_speed
              << " m/s, angular " << angular_speed << " rad/s\n"
              << "  The live RL status below updates these values in place."
              << std::endl;
}

void RL_Real_CyberdogLoco::ValidateSelectedPolicyContract()
{
    this->selected_policy_input_dim_ = 0;
    this->selected_policy_output_dim_ = 0;
    const int input_dim = this->params.Get<int>("policy_input_dim", 0);
    const int output_dim = this->params.Get<int>("policy_output_dim", 0);
    std::size_t expected_input_dim = 225u;
    if (input_dim <= 0 || static_cast<std::size_t>(input_dim) != expected_input_dim ||
        output_dim != 12)
        throw std::runtime_error(
            "policy tensor contract mismatch for " + this->config_name +
            ": expected " + std::to_string(expected_input_dim) + " -> 12");

    const std::string policy_root = std::getenv("RL_SAR_POLICY_DIR")
        ? std::getenv("RL_SAR_POLICY_DIR") : POLICY_DIR;
    const std::string model_path = policy_root + "/cyberdog/" +
        this->config_name + "/" + this->params.Get<std::string>("model_name");
    const std::string expected_hash =
        this->params.Get<std::string>("model_fnv1a64", "");
    const std::string actual_hash = FileFnv1a64(model_path);
    if (expected_hash.empty() || actual_hash == "unavailable" ||
        actual_hash != expected_hash)
        throw std::runtime_error(
            "policy model integrity check failed for " + this->config_name +
            ": expected FNV-1a64 " + expected_hash + ", got " + actual_hash);

    std::vector<float> dry_input(static_cast<std::size_t>(input_dim), 0.0f);
    const std::vector<float> dry_output = this->model->forward({dry_input});
    if (dry_output.size() != static_cast<std::size_t>(output_dim) ||
        !std::all_of(dry_output.begin(), dry_output.end(),
            [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(
            "policy model preflight failed for " + this->config_name +
            ": output must contain 12 finite actions");

    this->selected_policy_input_dim_ = static_cast<std::size_t>(input_dim);
    this->selected_policy_output_dim_ = static_cast<std::size_t>(output_dim);
    std::cout << LOGGER::INFO << "[Cyberdog] Verified " << this->config_name
              << " model " << input_dim << " -> " << output_dim
              << " (FNV-1a64 " << actual_hash << ')' << std::endl;
}

float RL_Real_CyberdogLoco::StepToward(float current, float target, float max_delta)
{
    if (max_delta <= 0.0f) return target;
    const float delta = target - current;
    if (delta > max_delta) return current + max_delta;
    if (delta < -max_delta) return current - max_delta;
    return target;
}

void RL_Real_CyberdogLoco::ResetRuntimeState()
{
    this->filtered_command_ = {0.0f, 0.0f, 0.0f};
    this->policy_command_ = {0.0f, 0.0f, 0.0f};
    this->fast_stop_start_command_ = {0.0f, 0.0f, 0.0f};
    this->fast_stop_filter_active_ = false;
    this->fast_stop_elapsed_s_ = 0.0f;
    this->FlushPolicyCommandQueue();
}

void RL_Real_CyberdogLoco::FlushPolicyCommandQueue()
{
    PolicyCommandPacket packet;
    while (this->policy_command_queue.try_pop(packet)) {}
}

std::array<float, 3> RL_Real_CyberdogLoco::GetCommandTargets(bool& fast_stop_requested) const
{
    const auto limits = ReadTripletParam(this->params, "command_limits", {1.0f, 0.5f, 0.5f});
    std::lock_guard<std::mutex> lock(this->control_mutex);
    std::array<float, 3> targets = {
        clamp(this->control.x, -std::fabs(limits[0]), std::fabs(limits[0])),
        clamp(this->control.y, -std::fabs(limits[1]), std::fabs(limits[1])),
        clamp(this->control.yaw, -std::fabs(limits[2]), std::fabs(limits[2]))
    };
    fast_stop_requested = this->control.teleop_fast_stop_requested;
    const float deadband = std::max(0.0f, this->params.Get<float>("command_deadzone", 0.05f));
    if (std::sqrt(targets[0] * targets[0] + targets[1] * targets[1]) <= deadband)
    {
        targets[0] = 0.0f;
        targets[1] = 0.0f;
    }
    if (std::fabs(targets[2]) <= deadband) targets[2] = 0.0f;
    return targets;
}

void RL_Real_CyberdogLoco::UpdateCommandFilter(const std::array<float, 3>& targets,
                                                float step_dt,
                                                bool fast_stop_requested)
{
    if (fast_stop_requested)
    {
        const float stop_time = std::max(
            step_dt, this->params.Get<float>("teleop_fast_stop_time", 0.2f));
        if (!this->fast_stop_filter_active_)
        {
            const float magnitude = std::max({
                std::fabs(this->filtered_command_[0]),
                std::fabs(this->filtered_command_[1]),
                std::fabs(this->filtered_command_[2])});
            if (magnitude <= 1e-6f)
            {
                this->filtered_command_ = {0.0f, 0.0f, 0.0f};
                return;
            }
            this->fast_stop_filter_active_ = true;
            this->fast_stop_elapsed_s_ = 0.0f;
            this->fast_stop_start_command_ = this->filtered_command_;
        }
        this->fast_stop_elapsed_s_ = std::min(stop_time, this->fast_stop_elapsed_s_ + step_dt);
        const float alpha = this->fast_stop_elapsed_s_ / stop_time;
        for (size_t i = 0; i < this->filtered_command_.size(); ++i)
            this->filtered_command_[i] = (1.0f - alpha) * this->fast_stop_start_command_[i];
        if (alpha >= 1.0f) this->fast_stop_filter_active_ = false;
        return;
    }

    this->fast_stop_filter_active_ = false;
    this->fast_stop_elapsed_s_ = 0.0f;
    const auto rates = ReadTripletParam(this->params, "command_ramp_rate", {1.0f, 0.5f, 0.5f});
    for (size_t i = 0; i < this->filtered_command_.size(); ++i)
        this->filtered_command_[i] = StepToward(this->filtered_command_[i], targets[i], std::fabs(rates[i]) * step_dt);
}

void RL_Real_CyberdogLoco::FillRobotState(const cyberdog_loco::ImuSample& imu,
                                          const std::array<float, 12>& q_hw,
                                          const std::array<float, 12>& qd_hw,
                                          const std::array<float, 12>& tau_hw,
                                          RobotState<float>& out)
{
    const auto& mapping = this->ActiveCommandJointMapping();
    const auto& signs = this->ActiveCommandJointSign();
    out.imu.quaternion.assign(imu.quat_wxyz.begin(), imu.quat_wxyz.end());
    out.imu.gyroscope.assign(imu.gyro.begin(), imu.gyro.end());
    out.imu.accelerometer.assign(imu.acc.begin(), imu.acc.end());
    out.imu.stamp_s = imu.stamp_s;
    out.imu.valid = imu.valid;

    const int nd = std::min(this->params.Get<int>("num_of_dofs"), 12);
    for (int i = 0; i < nd; ++i)
    {
        const int hw = mapping[i];
        out.motor_state.q[i] = q_hw[hw] * signs[i];
        out.motor_state.dq[i] = qd_hw[hw] * signs[i];
        out.motor_state.tau_est[i] = tau_hw[hw] * signs[i];
    }
}

void RL_Real_CyberdogLoco::FillObservationRobotState(const cyberdog_loco::ImuSample& imu,
                                                     const std::array<float, 12>& q_hw,
                                                     const std::array<float, 12>& qd_hw,
                                                     const std::array<float, 12>& tau_hw,
                                                     RobotState<float>& out)
{
    const auto& obs_mapping = this->ActiveObservationJointMapping();
    const auto& signs = this->ActiveObservationJointSign();
    out.imu.quaternion.assign(imu.quat_wxyz.begin(), imu.quat_wxyz.end());
    out.imu.gyroscope.assign(imu.gyro.begin(), imu.gyro.end());
    out.imu.accelerometer.assign(imu.acc.begin(), imu.acc.end());
    out.imu.stamp_s = imu.stamp_s;
    out.imu.valid = imu.valid;

    const int nd = std::min(this->params.Get<int>("num_of_dofs"), 12);
    for (int i = 0; i < nd; ++i)
    {
        const int hw = obs_mapping[i];
        out.motor_state.q[i] = q_hw[hw] * signs[i];
        out.motor_state.dq[i] = qd_hw[hw] * signs[i];
        out.motor_state.tau_est[i] = tau_hw[hw] * signs[i];
    }
}

void RL_Real_CyberdogLoco::GetState(RobotState<float>* state)
{
    const auto data = this->CopySpiData();
    const auto imu = this->imu_.GetLatest();
    std::array<float, 12> q{};
    std::array<float, 12> qd{};
    std::array<float, 12> tau{};
    cyberdog_loco::ExtractJointArrays(data, q, qd, tau);
    this->FillRobotState(imu, q, qd, tau, *state);
}

void RL_Real_CyberdogLoco::SetCommand(const RobotCommand<float>* command)
{
    const auto data = this->CopySpiData();
    std::array<float, 12> q_des{};
    std::array<float, 12> qd_des{};
    std::array<float, 12> tau_ff{};
    std::array<float, 12> q_now{};
    std::array<float, 12> qd_now{};
    std::array<float, 12> tau_now{};
    cyberdog_loco::ExtractJointArrays(data, q_now, qd_now, tau_now);
    q_des = q_now;
    qd_des.fill(0.0f);
    tau_ff.fill(0.0f);

    std::array<float, 12> kp = ReadDoFParam(this->params, "fixed_kp", 0.0f);
    std::array<float, 12> kd = ReadDoFParam(this->params, "fixed_kd", 0.0f);
    kp.fill(0.0f);
    kd.fill(0.0f);

    const auto& mapping = this->ActiveCommandJointMapping();
    const auto& signs = this->ActiveCommandJointSign();
    const int nd = std::min<int>(this->params.Get<int>("num_of_dofs"), command->motor_command.q.size());
    for (int i = 0; i < nd; ++i)
    {
        const int hw = mapping[i];
        q_des[hw] = command->motor_command.q[i] * signs[i];
        qd_des[hw] = command->motor_command.dq[i] * signs[i];
        tau_ff[hw] = command->motor_command.tau[i] * signs[i];
        kp[hw] = command->motor_command.kp[i];
        kd[hw] = command->motor_command.kd[i];
    }

    cyberdog_loco::SpiCommand next_command{};
    const bool enabled = true;
    this->joint_adapter_.BuildCommand(data, q_des, qd_des, kp, kd, tau_ff, enabled, next_command);
    {
        std::lock_guard<std::mutex> lock(this->spi_mutex_);
        this->spi_command_ = next_command;
    }
}

std::vector<float> RL_Real_CyberdogLoco::Forward()
{
    std::unique_lock<std::mutex> lock(this->model_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return this->obs.actions;

    std::vector<float> clamped_obs = this->ComputeObservation();

    std::vector<float> model_input;
    if (!this->params.Get<std::vector<int>>("observations_history").empty())
    {
        // Seed all five history slots with the first valid observation, as in MuJoCo.
        if (!this->policy_history_initialized_)
        {
            this->history_obs_buf.reset({0}, clamped_obs);
            this->policy_history_initialized_ = true;
        }
        else
        {
            this->history_obs_buf.insert(clamped_obs);
        }
        this->history_obs = this->history_obs_buf.get_obs_vec(
            this->params.Get<std::vector<int>>("observations_history"));
        model_input = this->history_obs;
    }
    else
    {
        model_input = clamped_obs;
    }

    if (this->selected_policy_input_dim_ != 0u)
    {
        if (model_input.size() != this->selected_policy_input_dim_)
            throw std::runtime_error(
                "policy input assembly produced " +
                std::to_string(model_input.size()) + " values; expected " +
                std::to_string(this->selected_policy_input_dim_));
        if (!std::all_of(model_input.begin(), model_input.end(),
                [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("policy input contains a non-finite value");
    }
    std::vector<float> actions = this->model->forward({model_input});
    if (this->selected_policy_output_dim_ != 0u &&
        (actions.size() != this->selected_policy_output_dim_ ||
         !std::all_of(actions.begin(), actions.end(),
             [](float value) { return std::isfinite(value); })))
        throw std::runtime_error(
            "policy inference did not return the configured finite action vector");

    this->last_raw_actions_ = actions;
    const auto upper = this->params.Get<std::vector<float>>("clip_actions_upper");
    const auto lower = this->params.Get<std::vector<float>>("clip_actions_lower");
    if (!upper.empty() && !lower.empty()) actions = clamp(actions, lower, upper);
    return actions;
}

void RL_Real_CyberdogLoco::RunModel()
{
    if (!this->rl_init_done.load() || !this->running_.load()) return;

    const double run_start_s = SteadyTimeSec();
    const auto data = this->CopySpiData();
    const auto imu = this->imu_.GetLatest();
    if (!imu.valid || !this->have_spi_data_.load()) this->stale_obs_count_.fetch_add(1);

    std::array<float, 12> q{};
    std::array<float, 12> qd{};
    std::array<float, 12> tau{};
    cyberdog_loco::ExtractJointArrays(data, q, qd, tau);
    this->FillObservationRobotState(imu, q, qd, tau, this->rl_robot_state_);

    const auto episode_step = this->episode_length_buf.fetch_add(1) + 1;
    if (episode_step == 1) this->ResetRuntimeState();

    const float rl_step_dt = this->params.Get<float>("dt") * this->params.Get<int>("decimation");
    bool fast_stop_requested = false;
    const auto command_target = this->GetCommandTargets(fast_stop_requested);
    this->UpdateCommandFilter(command_target, rl_step_dt, fast_stop_requested);
    // Commands are passed to the policy exactly as requested by the operator.
    // There is intentionally no deployment-side yaw/heading navigator.
    this->policy_command_ = this->filtered_command_;

    this->obs.commands = {
        this->policy_command_[0], this->policy_command_[1], this->policy_command_[2]};
    this->obs.ang_vel = this->rl_robot_state_.imu.gyroscope;
    this->obs.base_quat = this->rl_robot_state_.imu.quaternion;
    this->obs.dof_pos = this->rl_robot_state_.motor_state.q;
    this->obs.dof_vel = this->rl_robot_state_.motor_state.dq;

    const double inference_start_s = SteadyTimeSec();
    double inference_end_s = inference_start_s;
    try
    {
        this->obs.actions = this->Forward();
        inference_end_s = SteadyTimeSec();
        this->ComputeOutput(this->obs.actions, this->output_dof_pos,
                            this->output_dof_vel, this->output_dof_tau);
    }
    catch (const std::exception& exception)
    {
        ++this->invalid_policy_packets;
        bool expected = false;
        if (this->policy_inference_error_printed_.compare_exchange_strong(
                expected, true, std::memory_order_acq_rel))
        {
            std::cerr << "\n[Cyberdog] Policy inference failed; no new command will be "
                         "published and the policy watchdog will enter safe hold: "
                      << exception.what() << std::endl;
        }
        return;
    }

    PolicyCommandPacket packet;
    packet.sequence = ++this->policy_sequence_;
    packet.observation_time_s = run_start_s;
    packet.imu_time_s = imu.stamp_s;
    packet.inference_start_time_s = inference_start_s;
    packet.inference_end_time_s = inference_end_s;
    packet.dof_pos = this->output_dof_pos;
    packet.dof_vel = this->output_dof_vel;
    packet.dof_tau = this->output_dof_tau;
    packet.raw_actions = this->last_raw_actions_;
    packet.clipped_actions = this->obs.actions;
    packet.command_target = command_target;
    packet.command_filtered = this->filtered_command_;
    packet.command_policy = this->policy_command_;
    packet.fast_stop_active = this->fast_stop_filter_active_;
    packet.imu_valid = imu.valid;
    packet.push_time_s = SteadyTimeSec();
    this->policy_command_queue.push(std::move(packet));

    const std::string fsm_name = "RLFSMStateRLLocomotion";
    std::array<float, 2> teleop_speed{};
    {
        std::lock_guard<std::mutex> lock(this->control_mutex);
        teleop_speed = {
            this->control.teleop_linear_speed,
            this->control.teleop_angular_speed};
    }
    const bool fsm_changed = (fsm_name != this->prev_status_fsm_name_);
    const bool speed_changed = (
        std::fabs(teleop_speed[0] - this->prev_status_speed_[0]) >= 0.001f ||
        std::fabs(teleop_speed[1] - this->prev_status_speed_[1]) >= 0.001f);
    // Keep terminal output strictly event-driven.  Repainting this line from
    // the 50 Hz policy loop (even with a slower timer) is rendered as a stream
    // of messages by the old TinaLinux console.  Entering RL prints once;
    // afterwards only a real q/z/w/x/e/c speed-setting change redraws it.
    if (fsm_changed || speed_changed)
    {
        if (fsm_changed) std::cout << '\n';
        std::cout << "\r\033[K" << LOGGER::INFO
                  << "Teleop speed | linear:"
                  << std::fixed << std::setprecision(2) << teleop_speed[0]
                  << "m/s angular:" << teleop_speed[1] << "rad/s"
                  << std::flush;
        this->prev_status_fsm_name_ = fsm_name;
        this->prev_status_speed_ = teleop_speed;
    }
}

void RL_Real_CyberdogLoco::RobotControl()
{

    cyberdog_loco::SpiCommand command{};
    {
        std::lock_guard<std::mutex> lock(this->spi_mutex_);
        command = this->spi_command_;
    }

    this->spi_.SetCommand(command);
    const bool spi_ok = this->spi_.DriverRun();
    cyberdog_loco::SpiData data{};
    this->spi_.GetData(data);
    {
        std::lock_guard<std::mutex> lock(this->spi_mutex_);
        this->spi_data_ = data;
        this->have_spi_data_ = true;
    }
    if (!spi_ok && (++this->spi_error_count_ % 100 == 0))
        std::cerr << "[SPI] consecutive/periodic SPI errors: " << this->spi_error_count_ << std::endl;

    this->GetState(&this->robot_state);
    this->PrepareGracefulShutdownControlStep();
    this->StateController(&this->robot_state, &this->robot_command);
    this->UpdateGracefulShutdownCompletion();
    this->SetCommand(&this->robot_command);
}

void RL_Real_CyberdogLoco::PrepareGracefulShutdownControlStep()
{
    if (!this->stop_requested_.load()) return;

    {
        std::lock_guard<std::mutex> lock(this->control_mutex);
        this->control.ClearTeleopCommand();
        this->control.teleop_deadman_active = false;
    }

    if (!this->fsm.current_state_)
    {
        this->graceful_stop_completed_.store(true);
        return;
    }

    const std::string state = this->fsm.current_state_->GetStateName();
    if (state == "RLFSMStatePassive" || state == "RLFSMStateFallDamping")
    {
        this->graceful_stop_completed_.store(true);
        return;
    }
    if (state == "RLFSMStateGetDown")
    {
        this->graceful_getdown_requested_ = true;
        return;
    }
    if (!this->graceful_getdown_requested_)
    {
        this->graceful_getdown_requested_ = true;
        this->rl_init_done.store(false);
        this->fsm.RequestStateChange("RLFSMStateGetDown");
    }
}

void RL_Real_CyberdogLoco::UpdateGracefulShutdownCompletion()
{
    if (!this->stop_requested_.load() || !this->fsm.current_state_) return;
    const std::string state = this->fsm.current_state_->GetStateName();
    if (state == "RLFSMStatePassive" || state == "RLFSMStateFallDamping")
        this->graceful_stop_completed_.store(true);
}

void RL_Real_CyberdogLoco::ControlLoop()
{
    using Clock = std::chrono::steady_clock;
    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / this->hardware_options_.control_rate_hz));
    auto next = Clock::now() + period;

    while (this->running_.load())
    {
        this->RobotControl();
        std::this_thread::sleep_until(next);
        next += period;
        if (Clock::now() > next + period) next = Clock::now() + period;
    }
}


static std::shared_ptr<RL_Real_CyberdogLoco> g_node;

static void SigHandler(int)
{
    if (g_shutdown_signal_count < 2) ++g_shutdown_signal_count;
}

int main(int argc, char** argv)
{
    try
    {
        const bool check_only = argc == 3 && std::string(argv[1]) == "--check";
        if (argc != 3 || (!check_only && std::string(argv[1]) != "--hardware") ||
            (std::string(argv[2]) != "flat" && std::string(argv[2]) != "rough"))
            throw std::runtime_error("Use --check flat|rough for offline inference.");
        if (!check_only && !isatty(STDIN_FILENO)) throw std::runtime_error("Local terminal required");
        if (::setenv("RL_SAR_POLICY_CONFIG", argv[2], 1) != 0)
            throw std::runtime_error("Cannot select policy");
        std::signal(SIGINT, SigHandler);
        std::signal(SIGTERM, SigHandler);
        g_node = std::make_shared<RL_Real_CyberdogLoco>(check_only);
        if (check_only) { g_node.reset(); return 0; }
        g_node->Spin();
        g_node.reset();
    }
    catch (const std::exception& e)
    {
        std::cerr << LOGGER::ERROR << "rl_real_cyberdog_loco failed: " << e.what() << std::endl;
        if (g_node) g_node->ForceStop();
        return 1;
    }
    return 0;
}
