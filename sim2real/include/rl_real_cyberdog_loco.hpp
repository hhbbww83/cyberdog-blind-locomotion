// Modified for CyberDog blind locomotion and offline policy checks.
#ifndef RL_REAL_CYBERDOG_LOCO_HPP
#define RL_REAL_CYBERDOG_LOCO_HPP

#include "cyberdog_loco_hardware.hpp"
#include "inference_runtime.hpp"
#include "loop.hpp"
#include "observation_buffer.hpp"
#include "rl_sdk.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tbb/concurrent_queue.h>
#include <vector>

class RL_Real_CyberdogLoco : public RL
{
public:
    explicit RL_Real_CyberdogLoco(bool check_only);
    ~RL_Real_CyberdogLoco();

    void RequestStop();
    void ForceStop();
    void Spin();

private:
    std::vector<float> Forward() override;
    void GetState(RobotState<float>* state) override;
    void SetCommand(const RobotCommand<float>* command) override;
    void OnPolicyConfigLoaded() override;

    void FillRobotState(const cyberdog_loco::ImuSample& imu,
                        const std::array<float, 12>& q_hw,
                        const std::array<float, 12>& qd_hw,
                        const std::array<float, 12>& tau_hw,
                        RobotState<float>& out);
    void FillObservationRobotState(const cyberdog_loco::ImuSample& imu,
                                   const std::array<float, 12>& q_hw,
                                   const std::array<float, 12>& qd_hw,
                                   const std::array<float, 12>& tau_hw,
                                   RobotState<float>& out);

    void ControlLoop();
    void RobotControl();
    void RunModel();
    void PrepareGracefulShutdownControlStep();
    void UpdateGracefulShutdownCompletion();
    void ResetRuntimeState();
    void FlushPolicyCommandQueue();
    void ValidateSelectedPolicyContract();

    std::array<int, 12> ResolveJointMappingOrThrow(const std::string& key) const;
    std::array<float, 12> ResolveJointSignOrThrow(const std::string& key) const;
    bool IsRLLocomotionState() const;
    const std::array<int, 12>& ActiveCommandJointMapping() const;
    const std::array<float, 12>& ActiveCommandJointSign() const;
    const std::array<int, 12>& ActiveObservationJointMapping() const;
    const std::array<float, 12>& ActiveObservationJointSign() const;

    std::array<float, 3> GetCommandTargets(bool& fast_stop_requested) const;
    void UpdateCommandFilter(const std::array<float, 3>& targets,
                             float step_dt,
                             bool fast_stop_requested);
    static float StepToward(float current, float target, float max_delta);

    cyberdog_loco::HardwareOptions BuildHardwareOptions() const;
    cyberdog_loco::SpiData CopySpiData() const;

private:
    std::shared_ptr<LoopFunc> loop_keyboard_;
    std::shared_ptr<LoopFunc> loop_rl_;
    std::thread control_thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> graceful_stop_completed_{false};
    // Accessed only by the 500 Hz hardware-control thread.
    bool graceful_getdown_requested_ = false;
    double shutdown_getdown_timeout_s_ = 5.0;

    cyberdog_loco::SpiHandler spi_;
    cyberdog_loco::ImuReader imu_;
    cyberdog_loco::JointCommandAdapter joint_adapter_;
    cyberdog_loco::HardwareOptions hardware_options_{};

    mutable std::mutex spi_mutex_;
    cyberdog_loco::SpiData spi_data_{};
    cyberdog_loco::SpiCommand spi_command_{};
    std::atomic<bool> have_spi_data_{false};

    RobotState<float> rl_robot_state_;
    // These two fields are read from base.yaml and are intentionally used by
    // the non-RL FSM states (stand, get-down, and safety holds).
    std::array<int, 12> joint_mapping_{};
    std::array<float, 12> fsm_joint_sign_{};

    // Policy-coordinate transforms are supplied by the active policy YAML.
    std::array<int, 12> policy_joint_mapping_{};
    std::array<float, 12> policy_joint_sign_{};
    std::array<int, 12> policy_obs_joint_mapping_{};
    std::array<float, 12> policy_obs_joint_sign_{};
    std::atomic<bool> policy_joint_adapter_ready_{false};
    bool policy_history_initialized_ = false;
    std::size_t selected_policy_input_dim_ = 0;
    std::size_t selected_policy_output_dim_ = 0;

    std::atomic<bool> policy_inference_error_printed_{false};

    std::array<float, 3> filtered_command_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> policy_command_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> fast_stop_start_command_{0.0f, 0.0f, 0.0f};
    bool fast_stop_filter_active_ = false;
    float fast_stop_elapsed_s_ = 0.0f;

    std::uint64_t policy_sequence_ = 0;
    std::vector<float> last_raw_actions_;


    std::atomic<int> stale_obs_count_{0};
    int spi_error_count_ = 0;

    std::string prev_status_fsm_name_;
    std::array<float, 2> prev_status_speed_{-1.0f, -1.0f};
};

#endif // RL_REAL_CYBERDOG_LOCO_HPP
