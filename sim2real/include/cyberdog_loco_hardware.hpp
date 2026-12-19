// Modified for CyberDog blind locomotion and offline policy checks.
#ifndef CYBERDOG_LOCO_HARDWARE_HPP
#define CYBERDOG_LOCO_HARDWARE_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace cyberdog_loco
{

constexpr int kNumLegs = 4;
constexpr int kDofsPerLeg = 3;
constexpr int kNumJoints = kNumLegs * kDofsPerLeg;
constexpr int kWordsPerMessage = 66;
constexpr int kZeroFlag = 0xdead;

// Canonical locomotion order is [FR, FL, RR, RL] x [abad, hip, knee].
struct SpiCommand
{
    float q_des_abad[4]{};
    float q_des_hip[4]{};
    float q_des_knee[4]{};

    float qd_des_abad[4]{};
    float qd_des_hip[4]{};
    float qd_des_knee[4]{};

    float kp_abad[4]{};
    float kp_hip[4]{};
    float kp_knee[4]{};

    float kd_abad[4]{};
    float kd_hip[4]{};
    float kd_knee[4]{};

    float tau_abad_ff[4]{};
    float tau_hip_ff[4]{};
    float tau_knee_ff[4]{};

    int32_t flags[4]{};

    void Reset();
};

struct SpiData
{
    float q_abad[4]{};
    float q_hip[4]{};
    float q_knee[4]{};
    float qd_abad[4]{};
    float qd_hip[4]{};
    float qd_knee[4]{};
    int32_t flags[12]{};
    int32_t spi_driver_status{};

    float tau_abad[4]{};
    float tau_hip[4]{};
    float tau_knee[4]{};

    int16_t tmp_abad[4]{};
    int16_t tmp_hip[4]{};
    int16_t tmp_knee[4]{};

    uint8_t reserve[40]{};
};

struct ImuSample
{
    std::array<float, 4> quat_wxyz{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 3> gyro{0.0f, 0.0f, 0.0f};
    std::array<float, 3> acc{0.0f, 0.0f, 9.81f};
    float temperature = 0.0f;
    double stamp_s = 0.0;
    bool valid = false;
};

struct HardwareOptions
{
    std::string spi_dev0 = "/dev/spidev0.0";
    std::string spi_dev1 = "/dev/spidev0.1";
    std::string imu_port = "/dev/ttyUSB0";
    double control_rate_hz = 500.0;
    int imu_discard_samples = 1000;
    bool imu_bias_estimation = false;
    bool imu_adaptive_gain = true;
    bool imu_free_acc_pred = true;
    double imu_gain_acc = 0.001;
    double imu_delt_roll = 0.0;
    double imu_delt_pitch = 0.0;
};

class SpiHandler
{
public:
    SpiHandler();
    ~SpiHandler();

    SpiHandler(const SpiHandler&) = delete;
    SpiHandler& operator=(const SpiHandler&) = delete;

    bool Initialize(const std::string& dev0, const std::string& dev1);
    void Close();
    bool IsOpen() const;

    void SetCommand(const SpiCommand& command);
    void GetData(SpiData& data) const;
    bool DriverRun();
    void Reset();
    void SendZeroCommand(int cycles = 20);

private:
    struct SpineCommand
    {
        float q_des_abad[2]{};
        float q_des_hip[2]{};
        float q_des_knee[2]{};
        float qd_des_abad[2]{};
        float qd_des_hip[2]{};
        float qd_des_knee[2]{};
        float kp_abad[2]{};
        float kp_hip[2]{};
        float kp_knee[2]{};
        float kd_abad[2]{};
        float kd_hip[2]{};
        float kd_knee[2]{};
        float tau_abad_ff[2]{};
        float tau_hip_ff[2]{};
        float tau_knee_ff[2]{};
        int32_t flags[2]{};
        int32_t checksum{};
    };

    struct SpineData
    {
        float q_abad[2]{};
        float q_hip[2]{};
        float q_knee[2]{};
        float qd_abad[2]{};
        float qd_hip[2]{};
        float qd_knee[2]{};
        float tau_abad[2]{};
        float tau_hip[2]{};
        float tau_knee[2]{};
        int16_t tmp_abad[2]{};
        int16_t tmp_hip[2]{};
        int16_t tmp_knee[2]{};
        uint8_t reserve[20]{};
        int32_t flags[6]{};
        int32_t checksum{};
    };

    struct SpiParams
    {
        std::array<float, 4> abad_side_sign{-1.0f, -1.0f, 1.0f, 1.0f};
        std::array<float, 4> hip_side_sign{-1.0f, 1.0f, -1.0f, 1.0f};
        std::array<float, 4> knee_side_sign{-1.0f, 1.0f, -1.0f, 1.0f};
        std::array<float, 4> abad_offset{0.761f, -0.761f, -0.761f, 0.761f};
        std::array<float, 4> hip_offset{-4.397357f, 4.397357f, -3.61161f, 3.61161f};
        std::array<float, 4> knee_offset{2.494948f, -2.494948f, 2.494948f, -2.494948f};
        std::array<float, 8> hip_range{-6.28f, 0.1f, -0.1f, 6.28f, -6.28f, 0.1f, -0.1f, 6.28f};
        std::array<float, 4> hip_range_offset{-6.283185f, 6.283185f, -6.283185f, 6.283185f};
    };

    struct JointCalibration
    {
        std::array<float, 4> abad{};
        std::array<float, 4> hip{};
        std::array<float, 4> knee{};
    };

    bool ConfigureDevice(int fd) const;
    bool LoadJointCalibration();
    void SpiToSpine(const SpiCommand& command, SpineCommand& spine_command, int leg_0);
    bool SpineToSpi(SpiData& data, const SpineData& spine_data, int leg_0);
    bool FindHipOffset(float q_hip, int leg);
    static uint32_t CheckSum(const uint32_t* data, size_t len);

    SpiCommand command_{};
    SpiData data_{};
    SpiParams params_{};
    JointCalibration calibration_{};
    std::array<bool, 4> apply_hip_range_offset_{};
    int spi_fd1_ = -1;
    int spi_fd2_ = -1;
    int iteration_ = 0;
    int wrong_iteration_ = 0;
    int spi_driver_iteration_ = 0;
    int spi_data_size_ = 50;
};

class ImuReader
{
public:
    ImuReader();
    ~ImuReader();

    ImuReader(const ImuReader&) = delete;
    ImuReader& operator=(const ImuReader&) = delete;

    bool Start(const HardwareOptions& options);
    void Stop();
    bool WaitForFirstSample(std::chrono::milliseconds timeout) const;
    ImuSample GetLatest() const;

private:
    class ComplementaryFilter;

    void Run();
    bool LoadCalibration();

    HardwareOptions options_{};
    std::unique_ptr<ComplementaryFilter> filter_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    mutable std::mutex mutex_;
    ImuSample latest_{};
    int fd_ = -1;

    std::array<std::array<double, 3>, 3> ta_inv_{};
    std::array<std::array<double, 3>, 3> tg_inv_{};
    std::array<double, 3> a_bias_{};
    std::array<double, 3> g_bias_{};
    std::array<double, 3> inrun_w_bias_{};
    double init_delta_roll_ = 0.0;
    double init_delta_pitch_ = 0.0;
};

class JointCommandAdapter
{
public:
    void BuildCommand(const SpiData& data,
                      const std::array<float, kNumJoints>& q_des,
                      const std::array<float, kNumJoints>& qd_des,
                      const std::array<float, kNumJoints>& kp,
                      const std::array<float, kNumJoints>& kd,
                      const std::array<float, kNumJoints>& tau_ff,
                      bool enabled,
                      SpiCommand& out) const;
};

void ExtractJointArrays(const SpiData& data,
                        std::array<float, kNumJoints>& q,
                        std::array<float, kNumJoints>& qd,
                        std::array<float, kNumJoints>& tau);

} // namespace cyberdog_loco

#endif // CYBERDOG_LOCO_HARDWARE_HPP
