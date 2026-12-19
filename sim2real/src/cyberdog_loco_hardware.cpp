// Modified for CyberDog blind locomotion and offline policy checks.
#include "cyberdog_loco_hardware.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <thread>
#include <unistd.h>

namespace cyberdog_loco
{
namespace
{

constexpr double kGravity = 9.81;
constexpr double kPi = 3.14159265358979323846;

using Vec3d = std::array<double, 3>;
using Mat3d = std::array<std::array<double, 3>, 3>;

struct RawImuData
{
    uint8_t len{};
    uint8_t type{};
    uint8_t frame_count{};
    uint32_t stamp_us{};
    uint16_t acc_range{};
    int16_t acc_x{};
    int16_t acc_y{};
    int16_t acc_z{};
    uint16_t gyro_range{};
    int16_t gyro_x{};
    int16_t gyro_y{};
    int16_t gyro_z{};
    int16_t temperature{};
    int16_t sum_check{};
};

struct ImuVector
{
    Vec3d acc{};
    Vec3d gyro{};
    double temperature = 0.0;
};

double SteadyTimeSec()
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

Mat3d IdentityMat3()
{
    return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}

Vec3d MatVec(const Mat3d& m, const Vec3d& v)
{
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]
    };
}

Vec3d Sub(const Vec3d& a, const Vec3d& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vec3d Mul(const Vec3d& a, double s)
{
    return {a[0] * s, a[1] * s, a[2] * s};
}

Mat3d InvertMat3(const Mat3d& m, bool& ok)
{
    const double det =
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

    if (std::fabs(det) < 1e-12)
    {
        ok = false;
        return IdentityMat3();
    }

    const double inv_det = 1.0 / det;
    Mat3d inv{};
    inv[0][0] =  (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det;
    inv[0][1] = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv_det;
    inv[0][2] =  (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det;
    inv[1][0] = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv_det;
    inv[1][1] =  (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det;
    inv[1][2] = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv_det;
    inv[2][0] =  (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det;
    inv[2][1] = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv_det;
    inv[2][2] =  (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det;
    ok = true;
    return inv;
}

Mat3d RpyToRotMat(double roll, double pitch, double yaw)
{
    const double cr = std::cos(roll);
    const double sr = std::sin(roll);
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);

    return {{{
        cy * cp,
        cy * sp * sr - sy * cr,
        cy * sp * cr + sy * sr
    }, {
        sy * cp,
        sy * sp * sr + cy * cr,
        sy * sp * cr - cy * sr
    }, {
        -sp,
        cp * sr,
        cp * cr
    }}};
}

bool ReadVec3(const YAML::Node& node, const std::string& key, Vec3d& out)
{
    const YAML::Node value = node[key];
    if (!value || !value.IsSequence() || value.size() < 3) return false;
    for (int i = 0; i < 3; ++i) out[i] = value[i].as<double>();
    return true;
}

bool ReadMat3(const YAML::Node& node, const std::string& key, Mat3d& out)
{
    const YAML::Node value = node[key];
    if (!value || !value.IsSequence()) return false;

    if (value.size() >= 3 && value[0].IsSequence())
    {
        for (int r = 0; r < 3; ++r)
        {
            if (!value[r].IsSequence() || value[r].size() < 3) return false;
            for (int c = 0; c < 3; ++c) out[r][c] = value[r][c].as<double>();
        }
        return true;
    }

    if (value.size() >= 9)
    {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                out[r][c] = value[r * 3 + c].as<double>();
        return true;
    }
    return false;
}

bool ReadArray4(const YAML::Node& node, const std::string& key, std::array<float, 4>& out)
{
    const YAML::Node value = node[key];
    if (!value || !value.IsSequence() || value.size() < 4) return false;
    for (int i = 0; i < 4; ++i) out[i] = value[i].as<float>();
    return true;
}

int BaudRate(int speed)
{
    switch (speed)
    {
    case 0: return B2400;
    case 1: return B4800;
    case 2: return B9600;
    case 3: return B19200;
    case 4: return B38400;
#ifndef __APPLE__
    case 5: return B576000;
    case 6: return B921600;
#endif
    case 7: return B115200;
    default: return B9600;
    }
}

bool ConfigureSerial(int fd, int speed)
{
    termios termios_new{};
    termios_new.c_cflag = BaudRate(speed);
    termios_new.c_cflag |= CLOCAL | CREAD;
    termios_new.c_cflag &= ~CSIZE;
    termios_new.c_cflag |= CS8;
    termios_new.c_cflag &= ~PARENB;
    termios_new.c_cflag &= ~CSTOPB;
    termios_new.c_cflag &= ~CRTSCTS;
    termios_new.c_lflag = 0;
    termios_new.c_oflag = 0;
    termios_new.c_cc[VMIN] = 0;
    termios_new.c_cc[VTIME] = 1;
    termios_new.c_iflag &= ~(IXON | IXOFF | IXANY);
    termios_new.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);
    termios_new.c_oflag &= ~OPOST;
    termios_new.c_iflag &= ~(ICRNL | IGNCR | INLCR | ISTRIP | PARMRK | BRKINT | IGNBRK);
    tcflush(fd, TCIFLUSH);
    tcflush(fd, TCOFLUSH);
    return tcsetattr(fd, TCSANOW, &termios_new) == 0;
}

int ReadSerial(int fd, unsigned char* data, int length, bool block)
{
    if (fd < 0) return -1;
    int read_count = 0;
    while (read_count < length)
    {
        const ssize_t ret = read(fd, data + read_count, length - read_count);
        if (ret < 0)
        {
            if (errno == EINTR) continue;
            return -1;
        }
        if (ret == 0)
        {
            if (!block) return read_count;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            continue;
        }
        read_count += static_cast<int>(ret);
        if (!block) break;
    }
    return read_count;
}

uint16_t GetU16(const unsigned char* ptr)
{
    return static_cast<uint16_t>((static_cast<uint16_t>(ptr[1]) << 8) | ptr[0]);
}

uint32_t GetU32(const unsigned char* ptr)
{
    return (static_cast<uint32_t>(ptr[3]) << 24) |
           (static_cast<uint32_t>(ptr[2]) << 16) |
           (static_cast<uint32_t>(ptr[1]) << 8) |
           static_cast<uint32_t>(ptr[0]);
}

bool ConvertBuff2ImuData(const unsigned char* buff, RawImuData& data)
{
    data.len = buff[0];
    data.type = buff[1];
    data.frame_count = buff[2];
    data.stamp_us = GetU32(buff + 3);
    data.acc_range = GetU16(buff + 7);
    data.acc_x = static_cast<int16_t>(GetU16(buff + 9));
    data.acc_y = static_cast<int16_t>(GetU16(buff + 11));
    data.acc_z = static_cast<int16_t>(GetU16(buff + 13));
    data.gyro_range = GetU16(buff + 15);
    data.gyro_x = static_cast<int16_t>(GetU16(buff + 17));
    data.gyro_y = static_cast<int16_t>(GetU16(buff + 19));
    data.gyro_z = static_cast<int16_t>(GetU16(buff + 21));
    data.temperature = static_cast<int16_t>(GetU16(buff + 23));
    data.sum_check = static_cast<int16_t>(GetU16(buff + 25));

    int16_t checksum = 0;
    for (int i = 0; i < 25; ++i)
        checksum = static_cast<int16_t>(checksum + buff[i]);

    if (checksum != data.sum_check)
    {
        std::cerr << "[IMU] checksum mismatch, expect " << checksum
                  << ", got " << data.sum_check << std::endl;
        return false;
    }
    return true;
}

bool ReadImuFrame(int fd, RawImuData& imu_data, ImuVector& result)
{
    unsigned char head1 = 0;
    unsigned char head2 = 0;
    int err_num = 0;

    while (true)
    {
        if (ReadSerial(fd, &head1, 1, true) != 1) return false;
        if (head1 == 0x5a)
        {
            if (ReadSerial(fd, &head2, 1, true) != 1) return false;
            if (head2 == 0xa5) break;
        }

        if (++err_num >= 200)
        {
            std::cerr << "[IMU] too many bytes before header" << std::endl;
            err_num = 0;
        }
        usleep(1);
    }

    std::array<unsigned char, 256> buff{};
    if (ReadSerial(fd, &buff[0], 1, true) != 1) return false;
    const int len = std::min<int>(buff[0], 200);
    const int real_len = len + 2;
    if (ReadSerial(fd, buff.data() + 1, real_len, true) != real_len) return false;

    if (buff[1] != 0x01)
    {
        std::cerr << "[IMU] unsupported frame type " << static_cast<int>(buff[1]) << std::endl;
        return false;
    }
    if (!ConvertBuff2ImuData(buff.data(), imu_data)) return false;

    const double acc_range = static_cast<double>(imu_data.acc_range) / 1000.0 / 32768.0;
    const double gyro_range = static_cast<double>(imu_data.gyro_range) * kPi / 180.0 / 32768.0;
    result.acc = {
        static_cast<double>(imu_data.acc_x) * acc_range,
        static_cast<double>(imu_data.acc_y) * acc_range,
        static_cast<double>(imu_data.acc_z) * acc_range
    };
    result.gyro = {
        static_cast<double>(imu_data.gyro_x) * gyro_range,
        static_cast<double>(imu_data.gyro_y) * gyro_range,
        static_cast<double>(imu_data.gyro_z) * gyro_range
    };
    result.temperature = static_cast<double>(imu_data.temperature) * 0.1;
    return true;
}

template <typename T>
T SoftClamp(T value, T low, T high)
{
    return std::min(std::max(value, low), high);
}

} // namespace

class ImuReader::ComplementaryFilter
{
public:
    ComplementaryFilter()
        : gain_acc_(0.01), bias_alpha_(0.01), do_bias_estimation_(true),
          do_adaptive_gain_(false), do_free_acc_pred_(false), initialized_(false),
          steady_state_(false), q0_(1.0), q1_(0.0), q2_(0.0), q3_(0.0),
          wx_prev_(0.0), wy_prev_(0.0), wz_prev_(0.0),
          wx_bias_(0.0), wy_bias_(0.0), wz_bias_(0.0)
    {
    }

    void SetDoBiasEstimation(bool value) { do_bias_estimation_ = value; }
    void SetDoAdaptiveGain(bool value) { do_adaptive_gain_ = value; }
    void SetDoFreeAccPred(bool value) { do_free_acc_pred_ = value; }

    bool SetGainAcc(double gain)
    {
        if (gain < 0.0 || gain > 1.0) return false;
        gain_acc_ = gain;
        return true;
    }

    bool SetBiasAlpha(double alpha)
    {
        if (alpha < 0.0 || alpha > 1.0) return false;
        bias_alpha_ = alpha;
        return true;
    }

    void Update(double ax, double ay, double az, double wx, double wy, double wz, double dt)
    {
        if (!initialized_)
        {
            GetMeasurement(ax, ay, az, q0_, q1_, q2_, q3_);
            initialized_ = true;
            return;
        }

        const int cur = iter_ % free_acc_pred_size_;
        const int pre = (iter_ - 1) % free_acc_pred_size_;
        const int ppre = (iter_ - 2) % free_acc_pred_size_;
        const int pppre = (iter_ - 3) % free_acc_pred_size_;

        if (do_free_acc_pred_)
        {
            ax -= 0.6 * free_acc_[pre][0] + 0.3 * free_acc_[ppre][0] + 0.1 * free_acc_[pppre][0];
            ay -= 0.6 * free_acc_[pre][1] + 0.3 * free_acc_[ppre][1] + 0.1 * free_acc_[pppre][1];
            az -= 0.6 * free_acc_[pre][2] + 0.3 * free_acc_[ppre][2] + 0.1 * free_acc_[pppre][2];
        }

        if (do_bias_estimation_) UpdateBiases(ax, ay, az, wx, wy, wz);

        double q0_pred = 1.0, q1_pred = 0.0, q2_pred = 0.0, q3_pred = 0.0;
        GetPrediction(wx, wy, wz, dt, q0_pred, q1_pred, q2_pred, q3_pred);

        double dq0 = 1.0, dq1 = 0.0, dq2 = 0.0, dq3 = 0.0;
        GetAccCorrection(ax, ay, az, q0_pred, q1_pred, q2_pred, q3_pred, dq0, dq1, dq2, dq3);

        const double gain = do_adaptive_gain_ ? GetAdaptiveGain(gain_acc_, ax, ay, az) : gain_acc_;
        ScaleQuaternion(gain, dq0, dq1, dq2, dq3);

        QuaternionMultiplication(q0_pred, q1_pred, q2_pred, q3_pred, dq0, dq1, dq2, dq3,
                                 q0_, q1_, q2_, q3_);
        NormalizeQuaternion(q0_, q1_, q2_, q3_);

        double free_ax = 0.0, free_ay = 0.0, free_az = 0.0;
        GetFreeAcc(ax, ay, az, free_ax, free_ay, free_az);
        free_acc_[cur][0] = free_ax;
        free_acc_[cur][1] = free_ay;
        free_acc_[cur][2] = free_az;
        iter_++;
    }

    void GetOrientation(double& q0, double& q1, double& q2, double& q3) const
    {
        InvertQuaternion(q0_, q1_, q2_, q3_, q0, q1, q2, q3);
    }

private:
    static constexpr double kGamma = 0.01;
    static constexpr double kAngularVelocityThreshold = 0.2;
    static constexpr double kAccelerationThreshold = 0.1;
    static constexpr double kDeltaAngularVelocityThreshold = 0.01;

    double gain_acc_;
    double bias_alpha_;
    bool do_bias_estimation_;
    bool do_adaptive_gain_;
    bool do_free_acc_pred_;
    bool initialized_;
    bool steady_state_;
    int free_acc_pred_size_ = 3;
    int iter_ = 3;
    double free_acc_[3][3]{};
    double q0_, q1_, q2_, q3_;
    double wx_prev_, wy_prev_, wz_prev_;
    double wx_bias_, wy_bias_, wz_bias_;

    bool CheckState(double ax, double ay, double az, double wx, double wy, double wz) const
    {
        const double acc_mag = std::sqrt(ax * ax + ay * ay + az * az);
        if (std::fabs(acc_mag - kGravity) > kAccelerationThreshold) return false;
        if (std::fabs(wx - wx_prev_) > kDeltaAngularVelocityThreshold ||
            std::fabs(wy - wy_prev_) > kDeltaAngularVelocityThreshold ||
            std::fabs(wz - wz_prev_) > kDeltaAngularVelocityThreshold) return false;
        if (std::fabs(wx - wx_bias_) > kAngularVelocityThreshold ||
            std::fabs(wy - wy_bias_) > kAngularVelocityThreshold ||
            std::fabs(wz - wz_bias_) > kAngularVelocityThreshold) return false;
        return true;
    }

    void UpdateBiases(double ax, double ay, double az, double wx, double wy, double wz)
    {
        steady_state_ = CheckState(ax, ay, az, wx, wy, wz);
        if (steady_state_)
        {
            wx_bias_ += bias_alpha_ * (wx - wx_bias_);
            wy_bias_ += bias_alpha_ * (wy - wy_bias_);
            wz_bias_ += bias_alpha_ * (wz - wz_bias_);
        }
        wx_prev_ = wx;
        wy_prev_ = wy;
        wz_prev_ = wz;
    }

    void GetPrediction(double wx, double wy, double wz, double dt,
                       double& q0, double& q1, double& q2, double& q3)
    {
        const double wx_unb = wx - wx_bias_;
        const double wy_unb = wy - wy_bias_;
        const double wz_unb = wz - wz_bias_;
        q0 = q0_ + 0.5 * dt * (wx_unb * q1_ + wy_unb * q2_ + wz_unb * q3_);
        q1 = q1_ + 0.5 * dt * (-wx_unb * q0_ - wy_unb * q3_ + wz_unb * q2_);
        q2 = q2_ + 0.5 * dt * (wx_unb * q3_ - wy_unb * q0_ - wz_unb * q1_);
        q3 = q3_ + 0.5 * dt * (-wx_unb * q2_ + wy_unb * q1_ - wz_unb * q0_);
        NormalizeQuaternion(q0, q1, q2, q3);
    }

    static void GetMeasurement(double ax, double ay, double az,
                               double& q0, double& q1, double& q2, double& q3)
    {
        NormalizeVector(ax, ay, az);
        if (az >= 0.0)
        {
            q0 = std::sqrt((az + 1.0) * 0.5);
            q1 = -ay / (2.0 * q0);
            q2 = ax / (2.0 * q0);
            q3 = 0.0;
        }
        else
        {
            const double x = std::sqrt((1.0 - az) * 0.5);
            q0 = -ay / (2.0 * x);
            q1 = x;
            q2 = 0.0;
            q3 = ax / (2.0 * x);
        }
    }

    static void GetAccCorrection(double ax, double ay, double az,
                                 double p0, double p1, double p2, double p3,
                                 double& dq0, double& dq1, double& dq2, double& dq3)
    {
        NormalizeVector(ax, ay, az);
        double gx = 0.0, gy = 0.0, gz = 0.0;
        RotateVectorByQuaternion(ax, ay, az, p0, -p1, -p2, -p3, gx, gy, gz);
        dq0 = std::sqrt((gz + 1.0) * 0.5);
        dq1 = -gy / (2.0 * dq0);
        dq2 = gx / (2.0 * dq0);
        dq3 = 0.0;
    }

    static double GetAdaptiveGain(double alpha, double ax, double ay, double az)
    {
        const double a_mag = std::sqrt(ax * ax + ay * ay + az * az);
        const double error = std::fabs(a_mag - kGravity) / kGravity;
        if (error < 0.1) return alpha;
        if (error < 0.2) return (-10.0 * error + 2.0) * alpha;
        return 0.0;
    }

    void GetFreeAcc(double ax, double ay, double az,
                    double& free_ax, double& free_ay, double& free_az) const
    {
        double ag_x = 0.0, ag_y = 0.0, ag_z = 0.0;
        RotateVectorByQuaternion(0.0, 0.0, kGravity, q0_, q1_, q2_, q3_, ag_x, ag_y, ag_z);
        free_ax = ax - ag_x;
        free_ay = ay - ag_y;
        free_az = az - ag_z;
    }

    static void NormalizeVector(double& x, double& y, double& z)
    {
        const double norm = std::sqrt(x * x + y * y + z * z);
        if (norm < 1e-12) return;
        x /= norm;
        y /= norm;
        z /= norm;
    }

    static void NormalizeQuaternion(double& q0, double& q1, double& q2, double& q3)
    {
        const double norm = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        if (norm < 1e-12)
        {
            q0 = 1.0; q1 = 0.0; q2 = 0.0; q3 = 0.0;
            return;
        }
        q0 /= norm;
        q1 /= norm;
        q2 /= norm;
        q3 /= norm;
    }

    static void InvertQuaternion(double q0, double q1, double q2, double q3,
                                 double& q0_inv, double& q1_inv, double& q2_inv, double& q3_inv)
    {
        q0_inv = q0;
        q1_inv = -q1;
        q2_inv = -q2;
        q3_inv = -q3;
    }

    static void ScaleQuaternion(double gain, double& dq0, double& dq1, double& dq2, double& dq3)
    {
        if (dq0 < 0.0)
        {
            const double angle = std::acos(dq0);
            const double denom = std::sin(angle);
            if (std::fabs(denom) > 1e-12)
            {
                const double a = std::sin(angle * (1.0 - gain)) / denom;
                const double b = std::sin(angle * gain) / denom;
                dq0 = a + b * dq0;
                dq1 = b * dq1;
                dq2 = b * dq2;
                dq3 = b * dq3;
            }
        }
        else
        {
            dq0 = (1.0 - gain) + gain * dq0;
            dq1 = gain * dq1;
            dq2 = gain * dq2;
            dq3 = gain * dq3;
        }
        NormalizeQuaternion(dq0, dq1, dq2, dq3);
    }

    static void QuaternionMultiplication(double p0, double p1, double p2, double p3,
                                         double q0, double q1, double q2, double q3,
                                         double& r0, double& r1, double& r2, double& r3)
    {
        r0 = p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3;
        r1 = p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2;
        r2 = p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1;
        r3 = p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0;
    }

    static void RotateVectorByQuaternion(double x, double y, double z,
                                         double q0, double q1, double q2, double q3,
                                         double& vx, double& vy, double& vz)
    {
        vx = (q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3) * x +
             2.0 * (q1 * q2 - q0 * q3) * y +
             2.0 * (q1 * q3 + q0 * q2) * z;
        vy = 2.0 * (q1 * q2 + q0 * q3) * x +
             (q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3) * y +
             2.0 * (q2 * q3 - q0 * q1) * z;
        vz = 2.0 * (q1 * q3 - q0 * q2) * x +
             2.0 * (q2 * q3 + q0 * q1) * y +
             (q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3) * z;
    }
};

void SpiCommand::Reset()
{
    std::memset(this, 0, sizeof(SpiCommand));
}

SpiHandler::SpiHandler()
{
    Reset();
}

SpiHandler::~SpiHandler()
{
    Close();
}

bool SpiHandler::Initialize(const std::string& dev0, const std::string& dev1)
{
    LoadJointCalibration();

    spi_fd1_ = open(dev0.c_str(), O_RDWR);
    if (spi_fd1_ < 0)
    {
        perror(("[SPI] open " + dev0).c_str());
        return false;
    }
    spi_fd2_ = open(dev1.c_str(), O_RDWR);
    if (spi_fd2_ < 0)
    {
        perror(("[SPI] open " + dev1).c_str());
        Close();
        return false;
    }

    if (!ConfigureDevice(spi_fd1_) || !ConfigureDevice(spi_fd2_))
    {
        Close();
        return false;
    }

    std::cout << "[SPI] Opened CyberDog1 SPI devices: " << dev0 << ", " << dev1 << std::endl;
    return true;
}

void SpiHandler::Close()
{
    if (spi_fd1_ >= 0)
    {
        close(spi_fd1_);
        spi_fd1_ = -1;
    }
    if (spi_fd2_ >= 0)
    {
        close(spi_fd2_);
        spi_fd2_ = -1;
    }
}

bool SpiHandler::IsOpen() const
{
    return spi_fd1_ >= 0 && spi_fd2_ >= 0;
}

bool SpiHandler::ConfigureDevice(int fd) const
{
    unsigned char spi_mode = SPI_MODE_0;
    unsigned char spi_bits_per_word = 8;
    unsigned int spi_speed = 10000000;
    uint8_t lsb = 0x01;

    bool ok = true;
    ok &= ioctl(fd, SPI_IOC_WR_MODE, &spi_mode) >= 0;
    ok &= ioctl(fd, SPI_IOC_RD_MODE, &spi_mode) >= 0;
    ok &= ioctl(fd, SPI_IOC_WR_BITS_PER_WORD, &spi_bits_per_word) >= 0;
    ok &= ioctl(fd, SPI_IOC_RD_BITS_PER_WORD, &spi_bits_per_word) >= 0;
    ok &= ioctl(fd, SPI_IOC_WR_MAX_SPEED_HZ, &spi_speed) >= 0;
    ok &= ioctl(fd, SPI_IOC_RD_MAX_SPEED_HZ, &spi_speed) >= 0;
    ok &= ioctl(fd, SPI_IOC_RD_LSB_FIRST, &lsb) >= 0;
    if (!ok) perror("[SPI] ioctl configure");
    return ok;
}

bool SpiHandler::LoadJointCalibration()
{
    const char* path = "/mnt/misc/joints_calibrate_param.yaml";
    std::fstream file(path, std::ios::in);
    if (!file.good())
    {
        calibration_ = JointCalibration{};
        return false;
    }

    try
    {
        YAML::Node node = YAML::LoadFile(path);
        ReadArray4(node, "abad_calibrate", calibration_.abad);
        ReadArray4(node, "hip_calibrate", calibration_.hip);
        ReadArray4(node, "knee_calibrate", calibration_.knee);
        std::cout << "[SPI] Loaded joint calibration from " << path << std::endl;
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[SPI] Failed to load joint calibration: " << e.what() << std::endl;
        calibration_ = JointCalibration{};
        return false;
    }
}

void SpiHandler::SetCommand(const SpiCommand& command)
{
    command_ = command;
}

void SpiHandler::GetData(SpiData& data) const
{
    data = data_;
}

bool SpiHandler::DriverRun()
{
    if (!IsOpen()) return false;

    spi_driver_iteration_++;
    data_.spi_driver_status = spi_driver_iteration_ << 16;

    bool ok = true;
    unsigned char spi_bits_per_word = 8;
    uint16_t tx_buf[kWordsPerMessage]{};
    uint16_t rx_buf[kWordsPerMessage]{};

    for (int spi_board = 0; spi_board < 2; ++spi_board)
    {
        SpineCommand spine_cmd{};
        SpineData spine_data{};
        SpiToSpine(command_, spine_cmd, spi_board * 2);

        const uint16_t* cmd_words = reinterpret_cast<const uint16_t*>(&spine_cmd);
        uint16_t* data_words = reinterpret_cast<uint16_t*>(&spine_data);
        std::memset(rx_buf, 0, sizeof(rx_buf));
        for (int i = 0; i < kWordsPerMessage; ++i) tx_buf[i] = cmd_words[i];

        spi_ioc_transfer message{};
        message.bits_per_word = spi_bits_per_word;
        message.cs_change = 1;
        message.delay_usecs = 0;
        message.len = 2 * kWordsPerMessage;
        message.rx_buf = reinterpret_cast<uint64_t>(rx_buf);
        message.tx_buf = reinterpret_cast<uint64_t>(tx_buf);

        errno = 0;
        const int rv = ioctl(spi_board == 0 ? spi_fd1_ : spi_fd2_, SPI_IOC_MESSAGE(1), &message);
        if (rv < 0 || errno != 0)
        {
            perror("[SPI] SPI_IOC_MESSAGE");
            ok = false;
            continue;
        }

        for (int i = 0; i < kWordsPerMessage; ++i)
        {
            if (i < spi_data_size_ + 2) data_words[i] = rx_buf[i];
            else data_words[i] = rx_buf[i - 16];
        }
        ok &= SpineToSpi(data_, spine_data, spi_board * 2);
    }
    return ok;
}

void SpiHandler::Reset()
{
    command_.Reset();
    data_ = SpiData{};
    iteration_ = 0;
    wrong_iteration_ = 0;
    spi_driver_iteration_ = 0;
    apply_hip_range_offset_.fill(false);
}

void SpiHandler::SendZeroCommand(int cycles)
{
    SpiCommand zero{};
    zero.Reset();
    SetCommand(zero);
    for (int i = 0; i < cycles; ++i)
    {
        DriverRun();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

void SpiHandler::SpiToSpine(const SpiCommand& command, SpineCommand& spine_cmd, int leg_0)
{
    for (int i = 0; i < 2; ++i)
    {
        const int leg = i + leg_0;
        const int spine_i = (leg_0 == 2 ? 1 - i : i);

        spine_cmd.q_des_abad[spine_i] = command.q_des_abad[leg] * params_.abad_side_sign[leg] + params_.abad_offset[leg] + calibration_.abad[leg];
        spine_cmd.q_des_hip[spine_i] = command.q_des_hip[leg] * params_.hip_side_sign[leg] + params_.hip_offset[leg] + calibration_.hip[leg];
        spine_cmd.q_des_knee[spine_i] = command.q_des_knee[leg] * params_.knee_side_sign[leg] + params_.knee_offset[leg] + calibration_.knee[leg];

        if (apply_hip_range_offset_[leg])
            spine_cmd.q_des_hip[spine_i] -= params_.hip_range_offset[leg];

        spine_cmd.qd_des_abad[spine_i] = command.qd_des_abad[leg] * params_.abad_side_sign[leg];
        spine_cmd.qd_des_hip[spine_i] = command.qd_des_hip[leg] * params_.hip_side_sign[leg];
        spine_cmd.qd_des_knee[spine_i] = command.qd_des_knee[leg] * params_.knee_side_sign[leg];

        spine_cmd.kp_abad[spine_i] = command.kp_abad[leg];
        spine_cmd.kp_hip[spine_i] = command.kp_hip[leg];
        spine_cmd.kp_knee[spine_i] = command.kp_knee[leg];
        spine_cmd.kd_abad[spine_i] = command.kd_abad[leg];
        spine_cmd.kd_hip[spine_i] = command.kd_hip[leg];
        spine_cmd.kd_knee[spine_i] = command.kd_knee[leg];

        spine_cmd.tau_abad_ff[spine_i] = command.tau_abad_ff[leg] * params_.abad_side_sign[leg];
        spine_cmd.tau_hip_ff[spine_i] = command.tau_hip_ff[leg] * params_.hip_side_sign[leg];
        spine_cmd.tau_knee_ff[spine_i] = command.tau_knee_ff[leg] * params_.knee_side_sign[leg];
        spine_cmd.flags[spine_i] = command.flags[leg];
    }
    spine_cmd.checksum = static_cast<int32_t>(CheckSum(reinterpret_cast<const uint32_t*>(&spine_cmd), 32));
}

bool SpiHandler::FindHipOffset(float q_hip, int leg)
{
    if (params_.hip_range[2 * leg] < q_hip && q_hip < params_.hip_range[2 * leg + 1])
        apply_hip_range_offset_[leg] = false;
    else
        apply_hip_range_offset_[leg] = true;
    return apply_hip_range_offset_[leg];
}

bool SpiHandler::SpineToSpi(SpiData& data, const SpineData& spine_data, int leg_0)
{
    const uint32_t calc_checksum = CheckSum(reinterpret_cast<const uint32_t*>(&spine_data), spi_data_size_ / 2 - 1);
    if (calc_checksum != static_cast<uint32_t>(spine_data.checksum))
    {
        std::cerr << "[SPI] bad checksum, got 0x" << std::hex << calc_checksum
                  << " expected 0x" << spine_data.checksum << std::dec << std::endl;
        return false;
    }

    iteration_++;
    for (int i = 0; i < 2; ++i)
    {
        const int leg = i + leg_0;
        const int spine_i = (leg_0 == 2 ? 1 - i : i);
        float q_hip = spine_data.q_hip[spine_i];
        if (iteration_ < 2000) FindHipOffset(q_hip, leg);
        if (apply_hip_range_offset_[leg]) q_hip += params_.hip_range_offset[leg];

        bool is_data_wrong = false;
        constexpr int wrong_reset = 100;

        float tmp = (spine_data.q_abad[spine_i] - params_.abad_offset[leg] - calibration_.abad[leg]) * params_.abad_side_sign[leg];
        if (std::fabs(tmp - data.q_abad[leg]) < 0.1875f || iteration_ < 3000 || wrong_iteration_ == wrong_reset)
            data.q_abad[leg] = tmp;
        else
            is_data_wrong = true;

        tmp = (q_hip - params_.hip_offset[leg] - calibration_.hip[leg]) * params_.hip_side_sign[leg];
        if (std::fabs(tmp - data.q_hip[leg]) < 0.1875f || iteration_ < 3000 || wrong_iteration_ == wrong_reset)
            data.q_hip[leg] = tmp;
        else
            is_data_wrong = true;

        tmp = (spine_data.q_knee[spine_i] - params_.knee_offset[leg] - calibration_.knee[leg]) * params_.knee_side_sign[leg];
        if (std::fabs(tmp - data.q_knee[leg]) < 0.1875f || iteration_ < 3000 || wrong_iteration_ == wrong_reset)
            data.q_knee[leg] = tmp;
        else
            is_data_wrong = true;

        if (is_data_wrong)
        {
            if (wrong_iteration_ % 10 == 0) std::cerr << "[SPI] wrong joint data rejected" << std::endl;
            wrong_iteration_++;
            if (wrong_iteration_ > wrong_reset) wrong_iteration_ = 0;
        }

        data.qd_abad[leg] = spine_data.qd_abad[spine_i] * params_.abad_side_sign[leg];
        data.qd_hip[leg] = spine_data.qd_hip[spine_i] * params_.hip_side_sign[leg];
        data.qd_knee[leg] = spine_data.qd_knee[spine_i] * params_.knee_side_sign[leg];

        for (int motor = 0; motor < 3; ++motor)
            data.flags[motor + 3 * i + 3 * leg_0] = spine_data.flags[motor + 3 * spine_i];

        data.tau_abad[leg] = spine_data.tau_abad[spine_i] * params_.abad_side_sign[leg];
        data.tau_hip[leg] = spine_data.tau_hip[spine_i] * params_.hip_side_sign[leg];
        data.tau_knee[leg] = spine_data.tau_knee[spine_i] * params_.knee_side_sign[leg];
        data.tmp_abad[leg] = spine_data.tmp_abad[spine_i];
        data.tmp_hip[leg] = spine_data.tmp_hip[spine_i];
        data.tmp_knee[leg] = spine_data.tmp_knee[spine_i];
    }
    return true;
}

uint32_t SpiHandler::CheckSum(const uint32_t* data, size_t len)
{
    uint32_t checksum = 0;
    for (size_t i = 0; i < len; ++i) checksum ^= data[i];
    return checksum;
}

ImuReader::ImuReader()
    : filter_(std::make_unique<ComplementaryFilter>()), ta_inv_(IdentityMat3()), tg_inv_(IdentityMat3())
{
}

ImuReader::~ImuReader()
{
    Stop();
}

bool ImuReader::Start(const HardwareOptions& options)
{
    if (running_.load()) return true;
    options_ = options;
    fd_ = open(options_.imu_port.c_str(), O_RDWR | O_NOCTTY);
    if (fd_ < 0)
    {
        perror(("[IMU] open " + options_.imu_port).c_str());
        return false;
    }
    if (!ConfigureSerial(fd_, 6))
    {
        perror("[IMU] configure serial");
        close(fd_);
        fd_ = -1;
        return false;
    }
    tcflush(fd_, TCIOFLUSH);

    LoadCalibration();
    filter_ = std::make_unique<ComplementaryFilter>();
    filter_->SetDoBiasEstimation(options_.imu_bias_estimation);
    if (options_.imu_bias_estimation) filter_->SetBiasAlpha(0.01);
    filter_->SetDoAdaptiveGain(options_.imu_adaptive_gain);
    filter_->SetDoFreeAccPred(options_.imu_free_acc_pred);
    filter_->SetGainAcc(options_.imu_gain_acc);

    running_.store(true);
    thread_ = std::thread(&ImuReader::Run, this);
    std::cout << "[IMU] Opened CyberDog IMU serial: " << options_.imu_port << std::endl;
    return true;
}

void ImuReader::Stop()
{
    running_.store(false);
    if (fd_ >= 0)
    {
        close(fd_);
        fd_ = -1;
    }
    if (thread_.joinable()) thread_.join();
}

bool ImuReader::WaitForFirstSample(std::chrono::milliseconds timeout) const
{
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < timeout)
    {
        if (GetLatest().valid) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

ImuSample ImuReader::GetLatest() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
}

bool ImuReader::LoadCalibration()
{
    ta_inv_ = IdentityMat3();
    tg_inv_ = IdentityMat3();
    a_bias_.fill(0.0);
    g_bias_.fill(0.0);
    inrun_w_bias_.fill(0.0);
    init_delta_roll_ = 0.0;
    init_delta_pitch_ = 0.0;

    bool loaded = false;
    try
    {
        const char* imu_path = "/mnt/misc/imu_calibrate_param.yaml";
        std::fstream imu_file(imu_path, std::ios::in);
        if (imu_file.good())
        {
            YAML::Node node = YAML::LoadFile(imu_path);
            Mat3d ta = IdentityMat3();
            Mat3d tg = IdentityMat3();
            ReadVec3(node, "a_bias", a_bias_);
            ReadVec3(node, "w_bias", g_bias_);
            ReadVec3(node, "inrun_w_bias", inrun_w_bias_);
            if (ReadMat3(node, "Ta", ta))
            {
                bool ok = false;
                ta_inv_ = InvertMat3(ta, ok);
                if (!ok) ta_inv_ = IdentityMat3();
            }
            if (ReadMat3(node, "Tg", tg))
            {
                bool ok = false;
                tg_inv_ = InvertMat3(tg, ok);
                if (!ok) tg_inv_ = IdentityMat3();
            }
            loaded = true;
            std::cout << "[IMU] Loaded calibration from " << imu_path << std::endl;
        }

        const char* pose_path = "/mnt/misc/pose_calibrate_param.yaml";
        std::fstream pose_file(pose_path, std::ios::in);
        if (pose_file.good())
        {
            YAML::Node pose = YAML::LoadFile(pose_path);
            Vec3d init_acc{};
            if (ReadVec3(pose, "init_acc", init_acc))
            {
                init_acc = MatVec(ta_inv_, Sub(init_acc, a_bias_));
                init_delta_pitch_ = -std::atan2(init_acc[0], init_acc[2]);
                init_delta_roll_ = std::atan2(init_acc[1], init_acc[2]);
                loaded = true;
                std::cout << "[IMU] Loaded pose calibration from " << pose_path << std::endl;
            }
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "[IMU] Calibration load warning: " << e.what() << std::endl;
    }
    return loaded;
}

void ImuReader::Run()
{
    int discarded = 0;
    auto last_time = std::chrono::steady_clock::now();

    while (running_.load())
    {
        RawImuData raw{};
        ImuVector imu{};
        if (!ReadImuFrame(fd_, raw, imu))
        {
            if (running_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        const auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last_time).count();
        last_time = now;

        if (discarded < options_.imu_discard_samples)
        {
            discarded++;
            continue;
        }

        if (dt < 0.0002 || dt > 0.01) dt = 0.001;

        Vec3d acc = Mul(MatVec(ta_inv_, Sub(imu.acc, a_bias_)), kGravity);
        Vec3d gyro = MatVec(tg_inv_, Sub(imu.gyro, g_bias_));

        const Mat3d r_imu = RpyToRotMat(
            options_.imu_delt_roll + init_delta_roll_,
            options_.imu_delt_pitch + init_delta_pitch_,
            -kPi);
        acc = MatVec(r_imu, acc);
        gyro = Sub(MatVec(r_imu, gyro), inrun_w_bias_);

        filter_->Update(acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2], dt);
        double q0 = 1.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
        filter_->GetOrientation(q0, q1, q2, q3);

        ImuSample sample{};
        sample.quat_wxyz = {
            static_cast<float>(q0), static_cast<float>(q1),
            static_cast<float>(q2), static_cast<float>(q3)
        };
        sample.gyro = {
            static_cast<float>(gyro[0]), static_cast<float>(gyro[1]), static_cast<float>(gyro[2])
        };
        sample.acc = {
            static_cast<float>(acc[0]), static_cast<float>(acc[1]), static_cast<float>(acc[2])
        };
        sample.temperature = static_cast<float>(imu.temperature);
        sample.stamp_s = SteadyTimeSec();
        sample.valid = true;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_ = sample;
        }
    }
}

void ExtractJointArrays(const SpiData& data,
                        std::array<float, kNumJoints>& q,
                        std::array<float, kNumJoints>& qd,
                        std::array<float, kNumJoints>& tau)
{
    for (int leg = 0; leg < kNumLegs; ++leg)
    {
        q[leg * 3 + 0] = data.q_abad[leg];
        q[leg * 3 + 1] = data.q_hip[leg];
        q[leg * 3 + 2] = data.q_knee[leg];
        qd[leg * 3 + 0] = data.qd_abad[leg];
        qd[leg * 3 + 1] = data.qd_hip[leg];
        qd[leg * 3 + 2] = data.qd_knee[leg];
        tau[leg * 3 + 0] = data.tau_abad[leg];
        tau[leg * 3 + 1] = data.tau_hip[leg];
        tau[leg * 3 + 2] = data.tau_knee[leg];
    }
}

void JointCommandAdapter::BuildCommand(const SpiData& data,
                                       const std::array<float, kNumJoints>& q_des,
                                       const std::array<float, kNumJoints>& qd_des,
                                       const std::array<float, kNumJoints>& kp,
                                       const std::array<float, kNumJoints>& kd,
                                       const std::array<float, kNumJoints>& tau_ff,
                                       bool enabled,
                                       SpiCommand& out) const
{
    constexpr float abad_min = -0.823f;
    constexpr float abad_max = 0.779f;
    constexpr float hip_min_f = -4.406f;
    constexpr float hip_max_f = 1.266f;
    constexpr float hip_min_r = -3.611f;
    constexpr float hip_max_r = 2.051f;
    constexpr float knee_min = 0.524f;
    constexpr float knee_max = 2.491f;
    constexpr float delta = 0.05f;

    std::array<float, kNumJoints> q{};
    std::array<float, kNumJoints> qd{};
    std::array<float, kNumJoints> tau_actual{};
    ExtractJointArrays(data, q, qd, tau_actual);

    out.Reset();

    auto apply_limit = [](float q_now, float tau_est, float lower, float upper,
                          float lower_tau_threshold, float upper_tau_threshold,
                          float& tau_cmd, float& kp_cmd, float& kd_cmd)
    {
        if (q_now < lower + delta && tau_est < lower_tau_threshold)
        {
            const float diff_q = lower - q_now;
            tau_cmd = diff_q > -0.0125f ? 8.0f : 0.5f * 0.0025f / (diff_q * diff_q);
            kp_cmd = 0.0f;
            kd_cmd = 0.0f;
        }
        if (q_now > upper - delta && tau_est > upper_tau_threshold)
        {
            const float diff_q = upper - q_now;
            tau_cmd = diff_q < 0.0125f ? -8.0f : -0.5f * 0.0025f / (diff_q * diff_q);
            kp_cmd = 0.0f;
            kd_cmd = 0.0f;
        }
    };

    for (int leg = 0; leg < kNumLegs; ++leg)
    {
        float tau_cmd[3] = {
            tau_ff[leg * 3 + 0], tau_ff[leg * 3 + 1], tau_ff[leg * 3 + 2]
        };
        float kp_cmd[3] = {
            kp[leg * 3 + 0], kp[leg * 3 + 1], kp[leg * 3 + 2]
        };
        float kd_cmd[3] = {
            kd[leg * 3 + 0], kd[leg * 3 + 1], kd[leg * 3 + 2]
        };

        float tau_est[3]{};
        for (int axis = 0; axis < 3; ++axis)
        {
            const int idx = leg * 3 + axis;
            tau_est[axis] = tau_cmd[axis] + kp_cmd[axis] * (q_des[idx] - q[idx]) +
                            kd_cmd[axis] * (qd_des[idx] - qd[idx]);
        }

        apply_limit(q[leg * 3 + 0], tau_est[0], abad_min, abad_max, 0.0f, 0.0f,
                    tau_cmd[0], kp_cmd[0], kd_cmd[0]);

        const float hip_min = (leg == 0 || leg == 1) ? hip_min_f : hip_min_r;
        const float hip_max = (leg == 0 || leg == 1) ? hip_max_f : hip_max_r;
        apply_limit(q[leg * 3 + 1], tau_est[1], hip_min, hip_max, 0.0f, 0.0f,
                    tau_cmd[1], kp_cmd[1], kd_cmd[1]);

        apply_limit(q[leg * 3 + 2], tau_est[2], knee_min, knee_max, -1.0f, 1.0f,
                    tau_cmd[2], kp_cmd[2], kd_cmd[2]);

        out.tau_abad_ff[leg] = tau_cmd[0];
        out.tau_hip_ff[leg] = tau_cmd[1];
        out.tau_knee_ff[leg] = tau_cmd[2];
        out.kp_abad[leg] = kp_cmd[0];
        out.kp_hip[leg] = kp_cmd[1];
        out.kp_knee[leg] = kp_cmd[2];
        out.kd_abad[leg] = kd_cmd[0];
        out.kd_hip[leg] = kd_cmd[1];
        out.kd_knee[leg] = kd_cmd[2];
        out.q_des_abad[leg] = q_des[leg * 3 + 0];
        out.q_des_hip[leg] = q_des[leg * 3 + 1];
        out.q_des_knee[leg] = q_des[leg * 3 + 2];
        out.qd_des_abad[leg] = qd_des[leg * 3 + 0];
        out.qd_des_hip[leg] = qd_des[leg * 3 + 1];
        out.qd_des_knee[leg] = qd_des[leg * 3 + 2];
        out.flags[leg] = enabled ? 1 : 0;
    }

    for (int leg = 0; leg < kNumLegs; ++leg)
    {
        out.q_des_abad[leg] = SoftClamp(out.q_des_abad[leg], abad_min - 0.2f, abad_max + 0.2f);
        const float hip_min = (leg == 0 || leg == 1) ? hip_min_f : hip_min_r;
        const float hip_max = (leg == 0 || leg == 1) ? hip_max_f : hip_max_r;
        out.q_des_hip[leg] = SoftClamp(out.q_des_hip[leg], hip_min - 0.2f, hip_max + 0.2f);
        out.q_des_knee[leg] = SoftClamp(out.q_des_knee[leg], knee_min - 0.2f, knee_max + 0.2f);
    }
}

} // namespace cyberdog_loco
