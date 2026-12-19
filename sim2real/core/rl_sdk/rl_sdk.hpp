// Modified for CyberDog blind locomotion and offline policy checks.
/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef RL_SDK_HPP
#define RL_SDK_HPP

#include <array>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <string>
#include <exception>
#include <unistd.h>
#include <algorithm>
#include <tbb/concurrent_queue.h>
#include <vector>
#include <memory>
#include <fstream>
#include <mutex>

#include <yaml-cpp/yaml.h>
#include "fsm.hpp"
#include "observation_buffer.hpp"
#include "vector_math.hpp"
#include "inference_runtime.hpp"
#include "logger.hpp"

template <typename T>
struct RobotCommand
{
    struct MotorCommand
    {
        std::vector<int> mode;
        std::vector<T> q;
        std::vector<T> dq;
        std::vector<T> tau;
        std::vector<T> kp;
        std::vector<T> kd;

        void resize(size_t num_joints)
        {
            mode.resize(num_joints, 0);
            q.resize(num_joints, 0.0f);
            dq.resize(num_joints, 0.0f);
            tau.resize(num_joints, 0.0f);
            kp.resize(num_joints, 0.0f);
            kd.resize(num_joints, 0.0f);
        }
    } motor_command;
};

template <typename T>
struct RobotState
{
    struct IMU
    {
        std::vector<T> quaternion = {1.0f, 0.0f, 0.0f, 0.0f}; // w, x, y, z
        std::vector<T> gyroscope = {0.0f, 0.0f, 0.0f};
        std::vector<T> accelerometer = {0.0f, 0.0f, 0.0f};
        double stamp_s = 0.0;
        bool valid = false;
    } imu;

    struct MotorState
    {
        std::vector<T> q;
        std::vector<T> dq;
        std::vector<T> ddq;
        std::vector<T> tau_est;
        std::vector<T> cur;

        void resize(size_t num_joints)
        {
            q.resize(num_joints, 0.0f);
            dq.resize(num_joints, 0.0f);
            ddq.resize(num_joints, 0.0f);
            tau_est.resize(num_joints, 0.0f);
            cur.resize(num_joints, 0.0f);
        }
    } motor_state;
};

namespace Input
{
    // Recommend: Num0-GetUp Num9-GetDown N-ToggleNavMode
    //            M-MotorEnable K-MotorDisable P-MotorPassive
    //            Num1-BaseLocomotion
    //            WS-AxisX AD-AxisY QE-AxisYaw Space-AxisClear
    enum class Keyboard
    {
        None = 0,
        A, B, C, D, E, F, G, H, I, J, K, L, M,
        N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
        Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num9,
        Space, Enter, Escape,
        Up, Down, Left, Right
    };

    // Recommend: A-GetUp B-GetDown X-ToggleNavMode Y-None
    //            LB_A-MotorEnable LB_B-MotorDisable LB_X-MotorPassive
    //            RB_DPadUp-BaseLocomotion
    //            LY-AxisX LX-AxisY RX-AxisYaw
    enum class Gamepad
    {
        None = 0,
        A, B, X, Y, LB, RB, LStick, RStick, DPadUp, DPadDown, DPadLeft, DPadRight,
        LB_A, LB_B, LB_X, LB_Y, LB_LStick, LB_RStick, LB_DPadUp, LB_DPadDown, LB_DPadLeft, LB_DPadRight,
        RB_A, RB_B, RB_X, RB_Y, RB_LStick, RB_RStick, RB_DPadUp, RB_DPadDown, RB_DPadLeft, RB_DPadRight,
        LB_RB
    };

    // Operator annotations used only by the real-robot log.  FLAT is the
    // default, so an unmarked interval is always interpreted as flat ground.
    enum class TerrainLabel : std::uint8_t
    {
        Flat = 0,
        StairsUp = 1,
        StairsDown = 2,
        TransitionUnknown = 3
    };

    inline const char* TerrainLabelName(TerrainLabel label)
    {
        switch (label)
        {
        case TerrainLabel::Flat: return "FLAT";
        case TerrainLabel::StairsUp: return "STAIRS_UP";
        case TerrainLabel::StairsDown: return "STAIRS_DOWN";
        case TerrainLabel::TransitionUnknown: return "TRANSITION_UNKNOWN";
        }
        return "FLAT";
    }
}

struct Control
{
    Input::Keyboard current_keyboard = Input::Keyboard::None, last_keyboard = Input::Keyboard::None;
    Input::Gamepad current_gamepad = Input::Gamepad::None, last_gamepad = Input::Gamepad::None;
    char current_raw_key = '\0';
    char last_raw_key = '\0';
    double last_raw_key_time_s = 0.0;
    double last_keyboard_heartbeat_time_s = 0.0;
    double last_motion_key_time_s = 0.0;
    bool keyboard_input_healthy = false;

    float x = 0.0f;
    float y = 0.0f;
    float yaw = 0.0f;
    int teleop_dir_x = 0;
    int teleop_dir_y = 0;
    int teleop_dir_yaw = 0;
    float teleop_linear_speed = 0.1f;
    float teleop_angular_speed = 0.1f;
    bool teleop_motion_active = false;
    bool teleop_watchdog_active = false;
    bool teleop_deadman_active = false;
    bool teleop_fast_stop_requested = true;
    bool navigation_mode = false;
    Input::TerrainLabel terrain_label = Input::TerrainLabel::Flat;
    std::uint64_t terrain_label_sequence = 0;
    double terrain_label_change_time_s = 0.0;

    void SetRawKeyboard(char raw_key, double time_s)
    {
        current_raw_key = raw_key;
        last_raw_key = raw_key;
        last_raw_key_time_s = time_s;
    }

    void SetKeyboard(Input::Keyboard keyboad, char raw_key = '\0', double time_s = 0.0)
    {
        if (current_keyboard != keyboad)
        {
            last_keyboard = current_keyboard;
            current_keyboard = keyboad;
        }
        if (raw_key != '\0')
        {
            SetRawKeyboard(raw_key, time_s);
        }
    }

    void SetGamepad(Input::Gamepad gamepad)
    {
        if (current_gamepad != gamepad)
        {
            last_gamepad = current_gamepad;
            current_gamepad = gamepad;
        }
    }

    void ToggleTerrainLabel(Input::TerrainLabel requested, char raw_key,
                            double time_s)
    {
        terrain_label = terrain_label == requested
            ? Input::TerrainLabel::Flat : requested;
        ++terrain_label_sequence;
        terrain_label_change_time_s = time_s;
        SetRawKeyboard(raw_key, time_s);
    }

    void MarkKeyboardHeartbeat(double time_s, bool healthy)
    {
        keyboard_input_healthy = healthy;
        if (healthy)
        {
            last_keyboard_heartbeat_time_s = time_s;
        }
    }

    void ClearTeleopCommand()
    {
        teleop_dir_x = 0;
        teleop_dir_y = 0;
        teleop_dir_yaw = 0;
        x = 0.0f;
        y = 0.0f;
        yaw = 0.0f;
        teleop_motion_active = false;
        teleop_fast_stop_requested = true;
    }

    void ClearInput()
    {
        current_keyboard = last_keyboard;
        current_raw_key = '\0';
        current_gamepad = Input::Gamepad::None;
    }
};

struct PolicyCommandPacket
{
    std::uint64_t sequence = 0;
    double observation_time_s = 0.0;
    double imu_time_s = 0.0;
    double inference_start_time_s = 0.0;
    double inference_end_time_s = 0.0;
    double push_time_s = 0.0;
    std::vector<float> dof_pos;
    std::vector<float> dof_vel;
    std::vector<float> dof_tau;
    std::vector<float> raw_actions;
    std::vector<float> clipped_actions;
    std::array<float, 3> command_target{0.0f, 0.0f, 0.0f};
    std::array<float, 3> command_filtered{0.0f, 0.0f, 0.0f};
    std::array<float, 3> command_policy{0.0f, 0.0f, 0.0f};
    bool fast_stop_active = false;
    bool imu_valid = false;
};

struct YamlParams
{
    YAML::Node config_node;

    // Get config value by key
    // WARNING: For vectors/containers, store result in a variable before using iterators/references:
    //   ✓ auto vec = params.Get<std::vector<int>>("key"); vec.begin()
    //   ✗ params.Get<std::vector<int>>("key").begin()  // dangling reference!
    template<typename T>
    T Get(const std::string& key, const T& default_value = T()) const
    {
        if (config_node[key])
        {
            return config_node[key].as<T>();
        }
        return default_value;
    }

    bool Has(const std::string& key) const
    {
        return config_node[key].IsDefined();
    }
};

template <typename T>
struct Observations
{
    std::vector<T> lin_vel;
    std::vector<T> ang_vel;
    std::vector<T> gravity_vec;
    std::vector<T> commands;
    std::vector<T> base_quat;
    std::vector<T> dof_pos;
    std::vector<T> dof_vel;
    std::vector<T> actions;
};

class RL
{
public:
    RL() {};
    ~RL() {};

    YamlParams params;
    Observations<float> obs;
    std::vector<int> obs_dims;

    RobotState<float> robot_state;
    RobotCommand<float> robot_command;
    tbb::concurrent_queue<PolicyCommandPacket> policy_command_queue;
    PolicyCommandPacket last_policy_command;
    std::uint64_t last_queue_pop_rl_step = 0;
    std::uint64_t policy_packets_skipped = 0;
    std::uint64_t invalid_policy_packets = 0;
    double last_command_age_ms = 0.0;
    bool last_command_metadata_valid = false;
    bool policy_watchdog_warning_active = false;
    bool policy_safe_hold_active = false;
    double policy_watchdog_start_time_s = 0.0;
    double last_valid_policy_packet_time_s = 0.0;
    double last_policy_apply_time_s = 0.0;
    std::vector<float> policy_safe_hold_pos;

    // Latched real-robot fall supervisor. It runs in the hardware control
    // thread and has higher priority than teleoperation and policy output.
    bool fall_protection_runtime_enabled = false;
    bool fall_protection_latched = false;
    bool fall_imu_healthy = false;
    float fall_tilt_deg = -1.0f;
    float fall_confirm_time_s = 0.0f;
    float fall_emergency_time_s = 0.0f;
    float fall_imu_bad_time_s = 0.0f;
    float fall_upright_time_s = 0.0f;
    int fall_trigger_reason = 0; // 0=none, 1=tilt, 2=emergency tilt, 3=IMU stale/invalid
    std::uint64_t fall_trigger_count = 0;
    double fall_last_update_time_s = 0.0;
    bool fall_shadow_trigger_reported = false;

    // RL policies can use a different joint ordering from the non-RL FSM.
    // Keep the first command in policy coordinates and blend toward the
    // first policy output instead of issuing a coordinate-mismatched step.
    std::vector<float> policy_entry_hold_pos;
    bool policy_entry_transition_active = false;
    bool policy_entry_policy_seen = false;
    float policy_entry_transition_percent = 0.0f;

    FSM fsm;
    RobotState<float> start_state;
    RobotState<float> now_state;
    std::atomic<bool> rl_init_done{false};

    // init
    void InitObservations();
    void InitOutputs();
    void InitControl();
    void InitRL(const std::string& robot_config_path);
    void InitJointNum(size_t num_joints);
    void ResetPolicyCommandState();
    void BeginPolicyEntryTransition(const RobotState<float>& policy_state);
    void CancelPolicyEntryTransition();
    void UpdateFallProtection(const RobotState<float>* state);
    bool CanRearmFallProtection() const;
    void ClearFallProtectionLatch();

protected:
    // Called after an RL policy YAML and model have been loaded.  Hardware
    // front-ends can use this hook to refresh their policy-coordinate adapter
    // without coupling the generic SDK to a particular robot joint order.
    virtual void OnPolicyConfigLoaded() {}

public:

    // rl functions
    virtual std::vector<float> Forward() = 0;
    std::vector<float> ComputeObservation();
    virtual void GetState(RobotState<float> *state) = 0;
    virtual void SetCommand(const RobotCommand<float> *command) = 0;
    void StateController(const RobotState<float> *state, RobotCommand<float> *command);
    void UpdateTeleopCommand();
    void ComputeOutput(const std::vector<float> &actions, std::vector<float> &output_dof_pos, std::vector<float> &output_dof_vel, std::vector<float> &output_dof_tau);

    // yaml params
    void ReadYaml(const std::string& file_path, const std::string& file_name);

    // control
    Control control;
    void KeyboardInterface();

    // history buffer
    ObservationBuffer history_obs_buf;
    std::vector<float> history_obs;

    // others
    int motiontime = 0;
    std::string robot_name, config_name;
    std::string ang_vel_axis = "body";  // "world" or "body"
    std::atomic<unsigned long long> episode_length_buf{0};
    int InverseJointMapping(int idx) const;

    // protect func
    void TorqueProtect(const std::vector<float> &origin_output_dof_tau);
    void AttitudeProtect(const std::vector<float> &quaternion, float pitch_threshold, float roll_threshold);

    // rl module
    std::unique_ptr<InferenceRuntime::Model> model;
    // output buffer
    std::vector<float> output_dof_tau;
    std::vector<float> output_dof_pos;
    std::vector<float> output_dof_vel;

    // thread safety
    mutable std::mutex control_mutex;
    std::mutex model_mutex;
};

class RLFSMState : public FSMState
{
public:
    RLFSMState(RL& rl, const std::string& name)
        : FSMState(name), rl(rl), fsm_state(nullptr), fsm_command(nullptr) {}

    RL& rl;
    const RobotState<float> *fsm_state;
    RobotCommand<float> *fsm_command;

    bool Interpolate(
        float& percent,
        const std::vector<float>& start_pos,
        const std::vector<float>& target_pos,
        float duration_seconds,
        const std::string& description = "",
        bool use_fixed_gains = true
    );

    void RLControl();
};

#endif // RL_SDK_HPP
