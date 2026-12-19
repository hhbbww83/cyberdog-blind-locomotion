// Modified for CyberDog blind locomotion and offline policy checks.
/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CYBERDOG_FSM_HPP
#define CYBERDOG_FSM_HPP

#include "fsm.hpp"                //#include "fsm_core.hpp"
#include "rl_sdk.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace cyberdog_fsm
{

inline std::string GetRuntimePolicyRootForFSM()
{
    const char* override_dir = std::getenv("RL_SAR_POLICY_DIR");
    if (override_dir != nullptr && override_dir[0] != '\0')
    {
        return override_dir;
    }
    return POLICY_DIR;
}

inline void QuatToRollPitchDeg(const std::vector<float>& quat, float& roll_deg, float& pitch_deg)
{
    if (quat.size() < 4)
    {
        roll_deg = 0.0f;
        pitch_deg = 0.0f;
        return;
    }

    const float w = quat[0];
    const float x = quat[1];
    const float y = quat[2];
    const float z = quat[3];

    const float sinr_cosp = 2.0f * (w * x + y * z);
    const float cosr_cosp = 1.0f - 2.0f * (x * x + y * y);
    const float sinp = 2.0f * (w * y - z * x);

    const float roll = std::atan2(sinr_cosp, cosr_cosp);
    constexpr float kHalfPi = 1.5707963267948966f;
    const float pitch = (std::fabs(sinp) >= 1.0f) ? std::copysign(kHalfPi, sinp) : std::asin(sinp);

    constexpr float kRadToDeg = 57.29577951308232f;
    roll_deg = roll * kRadToDeg;
    pitch_deg = pitch * kRadToDeg;
}

class RLFSMStatePassive : public RLFSMState
{
public:
    RLFSMStatePassive(RL *rl) : RLFSMState(*rl, "RLFSMStatePassive") {}

    void Enter() override
    {
        std::cout << LOGGER::NOTE
                  << "Entered passive mode. Press '0' for controlled getup, "
                     "or 'A' (Gamepad). Press 'P' to remain passive."
                  << std::endl;
    }

    void Run() override
    {
        for (int i = 0; i < rl.params.Get<int>("num_of_dofs"); ++i)       //for (int i = 0; i < rl.params.num_of_dofs; ++i)          新版本变成可变的参数了
        {
            // fsm_command->motor_command.q[i] = fsm_state->motor_state.q[i];
            fsm_command->motor_command.dq[i] = 0;
            fsm_command->motor_command.kp[i] = 0;
            fsm_command->motor_command.kd[i] = 8;
            fsm_command->motor_command.tau[i] = 0;
        }
    }

    void Exit() override {}

    std::string CheckChange() override
    {
        // Num0 is the only get-up entry; Num9 remains get-down once upright.
        if (rl.control.current_keyboard == Input::Keyboard::Num0 ||
            rl.control.current_gamepad == Input::Gamepad::A)
        {
            return "RLFSMStateGetUp";
        }
        return state_name_;
    }
};

class RLFSMStateFallDamping : public RLFSMState
{
public:
    explicit RLFSMStateFallDamping(RL *rl)
        : RLFSMState(*rl, "RLFSMStateFallDamping") {}

    void Enter() override
    {
        rl.rl_init_done.store(false);
        rl.ResetPolicyCommandState();
        rl.control.ClearTeleopCommand();
        rl.control.teleop_deadman_active = false;
        std::cout << LOGGER::ERROR
                  << "Entered latched fall damping: Kp=0, dq=0, tau=0. "
                     "Physically place the robot upright, wait for the rearm interval, "
                     "then press 'P' to return to Passive."
                  << std::endl;
    }

    void Run() override
    {
        const int nd = rl.params.Get<int>("num_of_dofs");
        const float damping_kp = std::max(
            0.0f, rl.params.Get<float>("fall_damping_kp", 0.0f));
        const float damping_kd = std::max(
            0.0f, rl.params.Get<float>("fall_damping_kd", 8.0f));
        for (int i = 0; i < nd; ++i)
        {
            fsm_command->motor_command.q[i] =
                i < static_cast<int>(fsm_state->motor_state.q.size())
                    ? fsm_state->motor_state.q[i] : 0.0f;
            fsm_command->motor_command.dq[i] = 0.0f;
            fsm_command->motor_command.kp[i] = damping_kp;
            fsm_command->motor_command.kd[i] = damping_kd;
            fsm_command->motor_command.tau[i] = 0.0f;
        }
    }

    void Exit() override {}

    std::string CheckChange() override
    {
        const bool manual_rearm_requested =
            rl.control.current_keyboard == Input::Keyboard::P ||
            rl.control.current_gamepad == Input::Gamepad::LB_X;
        if (!manual_rearm_requested) return state_name_;

        if (!rl.CanRearmFallProtection())
        {
            std::cout << std::endl << LOGGER::WARNING
                      << "Fall protection remains latched: IMU healthy="
                      << static_cast<int>(rl.fall_imu_healthy)
                      << " tilt_deg=" << rl.fall_tilt_deg
                      << " upright_hold_s=" << rl.fall_upright_time_s
                      << std::endl;
            return state_name_;
        }

        rl.ClearFallProtectionLatch();
        return "RLFSMStatePassive";
    }
};

class RLFSMStateGetUp : public RLFSMState
{
public:
    RLFSMStateGetUp(RL *rl) : RLFSMState(*rl, "RLFSMStateGetUp") {}

    float percent_pre_getup = 0.0f;
    float percent_getup = 0.0f;
    std::vector<float> pre_running_pos = {
        0.00, 1.36, -2.65,
        0.00, 1.36, -2.65,
        0.00, 1.36, -2.65,
        0.00, 1.36, -2.65,
        0.00, 0.00, 0.00, 0.00
    };
    bool stand_from_passive = true;

    void Enter() override
    {
        percent_pre_getup = 0.0f;
        percent_getup = 0.0f;
        stand_from_passive =
            rl.fsm.previous_state_ &&
            rl.fsm.previous_state_->GetStateName() == "RLFSMStatePassive";
        rl.now_state = *fsm_state;
        rl.start_state = rl.now_state;
        std::cout << LOGGER::WARNING
                  << "Controlled getup started. Keep clear of the robot and press 'P' to abort to passive."
                  << std::endl;
    }

    void Run() override
    {
        const float pre_duration = rl.params.Get<float>("getup_pre_duration", 3.0f);
        const float getup_duration = rl.params.Get<float>("getup_duration", 5.0f);
        const float direct_duration = rl.params.Get<float>("getup_direct_duration", 4.0f);

        if (stand_from_passive)
        {
            if (Interpolate(percent_pre_getup, rl.now_state.motor_state.q, pre_running_pos,
                            pre_duration, "Controlled pre getting up", true)) return;
            if (Interpolate(percent_getup, pre_running_pos,
                            rl.params.Get<std::vector<float>>("default_dof_pos"),
                            getup_duration, "Controlled getting up", true)) return;
        }
        else
        {
            if (Interpolate(percent_getup, rl.now_state.motor_state.q,
                            rl.params.Get<std::vector<float>>("default_dof_pos"),
                            direct_duration, "Controlled getting up", true)) return;
        }
    }

    void Exit() override {}

    std::string CheckChange() override
    {
        if (rl.control.current_keyboard == Input::Keyboard::P ||
            rl.control.current_gamepad == Input::Gamepad::LB_X)
        {
            return "RLFSMStatePassive";
        }
        if (percent_getup >= 1.0f)
        {
            if (rl.control.current_keyboard == Input::Keyboard::Num1 ||
                rl.control.current_gamepad == Input::Gamepad::RB_DPadUp)
            {
                return "RLFSMStateRLLocomotion";
            }
            else if (rl.control.current_keyboard == Input::Keyboard::Num9 ||
                     rl.control.current_gamepad == Input::Gamepad::B)
            {
                return "RLFSMStateGetDown";
            }
        }
        return state_name_;
    }
};


class RLFSMStateGetDown : public RLFSMState
{
public:
    RLFSMStateGetDown(RL *rl) : RLFSMState(*rl, "RLFSMStateGetDown") {}

    float percent_getdown = 0.0f;

    void Enter() override
    {
        percent_getdown = 0.0f;
        rl.now_state = *fsm_state;
    }

    void Run() override
    {
        Interpolate(percent_getdown, rl.now_state.motor_state.q, rl.start_state.motor_state.q, 2.0f, "Getting down", true);
    }

    void Exit() override {}

    std::string CheckChange() override
    {
        if (rl.control.current_keyboard == Input::Keyboard::P || rl.control.current_gamepad == Input::Gamepad::LB_X || percent_getdown >= 1.0f)
        {
            return "RLFSMStatePassive";
        }
        return state_name_;
    }
};

class RLFSMStateRLLocomotion : public RLFSMState
{
public:
    RLFSMStateRLLocomotion(RL *rl) : RLFSMState(*rl, "RLFSMStateRLLocomotion") {}

    float percent_transition = 0.0f;

    void Enter() override
    {
        percent_transition = 0.0f;
        rl.episode_length_buf = 0;

        const char* requested_config = std::getenv("RL_SAR_POLICY_CONFIG");
        if (requested_config == nullptr || requested_config[0] == '\0')
        {
            throw std::runtime_error("Missing policy selection");
        }
        else
        {
            const std::string selected_config(requested_config);
            if (selected_config != "flat" && selected_config != "rough")
            {
                std::cout << LOGGER::ERROR
                          << "Unsupported RL_SAR_POLICY_CONFIG: " << selected_config
                          << " (expected a configured CyberDog policy pipeline)" << std::endl;
                rl.rl_init_done = false;
                rl.fsm.RequestStateChange("RLFSMStatePassive");
                return;
            }
            rl.config_name = selected_config;
        }
        std::cout << LOGGER::INFO << "Loading RL policy pipeline: "
                  << rl.config_name << std::endl;
        std::string robot_config_path = rl.robot_name + "/" + rl.config_name;
        try
        {
            rl.InitRL(robot_config_path);
            // InitRL installs the policy joint adapter.  Re-read the latest
            // hardware state after that switch so the temporary hold target
            // is expressed in the policy's coordinate order, not the old FSM
            // order that was used to enter this state.
            rl.GetState(&rl.now_state);
            rl.BeginPolicyEntryTransition(rl.now_state);
        }
        catch (const std::exception& e)
        {
            std::cout << LOGGER::ERROR << "InitRL() failed: " << e.what() << std::endl;
            rl.rl_init_done = false;
            rl.fsm.RequestStateChange("RLFSMStatePassive");
        }
    }

    void Run() override
    {
        if (!rl.rl_init_done) rl.rl_init_done = true;

        RLControl();
    }

    void Exit() override
    {
        rl.rl_init_done = false;
        rl.policy_safe_hold_active = false;
        rl.policy_watchdog_warning_active = false;
        rl.last_command_metadata_valid = false;
        rl.CancelPolicyEntryTransition();
        rl.control.ClearTeleopCommand();
    }

    std::string CheckChange() override
    {
        if (rl.control.current_keyboard == Input::Keyboard::P || rl.control.current_gamepad == Input::Gamepad::LB_X)
        {
            return "RLFSMStatePassive";
        }
        else if (rl.control.current_keyboard == Input::Keyboard::Num9 || rl.control.current_gamepad == Input::Gamepad::B)
        {
            return "RLFSMStateGetDown";
        }
        else if (rl.control.current_keyboard == Input::Keyboard::Num1 || rl.control.current_gamepad == Input::Gamepad::RB_DPadUp)
        {
            return "RLFSMStateRLLocomotion";
        }
        return state_name_;
    }
};

} // namespace cyberdog_fsm

class CYBERDOGFSMFactory : public FSMFactory
{
public:
    CYBERDOGFSMFactory(const std::string& initial) : initial_state_(initial) {}
    std::shared_ptr<FSMState> CreateState(void *context, const std::string &state_name) override
    {
        RL *rl = static_cast<RL *>(context);
        if (state_name == "RLFSMStatePassive")
            return std::make_shared<cyberdog_fsm::RLFSMStatePassive>(rl);
        else if (state_name == "RLFSMStateFallDamping")
            return std::make_shared<cyberdog_fsm::RLFSMStateFallDamping>(rl);
        else if (state_name == "RLFSMStateGetUp")
            return std::make_shared<cyberdog_fsm::RLFSMStateGetUp>(rl);
        else if (state_name == "RLFSMStateGetDown")
            return std::make_shared<cyberdog_fsm::RLFSMStateGetDown>(rl);
        else if (state_name == "RLFSMStateRLLocomotion")
            return std::make_shared<cyberdog_fsm::RLFSMStateRLLocomotion>(rl);
        return nullptr;
    }
    std::string GetType() const override { return "cyberdog"; }
    std::vector<std::string> GetSupportedStates() const override
    {
        return {
            "RLFSMStatePassive",
            "RLFSMStateFallDamping",
            "RLFSMStateGetUp",
            "RLFSMStateGetDown",
            "RLFSMStateRLLocomotion"
        };
    }
    std::string GetInitialState() const override { return initial_state_; }
private:
    std::string initial_state_;
};

REGISTER_FSM_FACTORY(CYBERDOGFSMFactory, "RLFSMStatePassive")

#endif // CYBERDOG_FSM_HPP
