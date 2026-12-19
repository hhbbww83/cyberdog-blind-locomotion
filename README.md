# CyberDog Blind Locomotion

A minimal CyberDog 1 pipeline for training in Isaac Gym, testing in MuJoCo and running a C++ controller on the locomotion board. Two policies share one proprioceptive interface. Neither actor requires an image, scan or terrain map.

[中文说明与改动记录](CHANGES.zh-CN.md) · [Upstream sources and licenses](NOTICE.md)

| Profile | Training task | Bundled actor | MuJoCo scene |
|---|---|---|---|
| flat | `cyberdog_flat` | Example fine-tuned from rough V8 in Isaac Gym for this release, model_50.pt | Plane |
| rough | `cyberdog_rough` | Symmetric PPO V8, checkpoint 17500 | Steps and uneven ground |

## Choose the model before training

**For a simulation demo, use the included policies directly. For training your own CyberDog, replace the training URDF and matching MuJoCo model with descriptions of your actual robot.** Match the joint names, axes, limits, nominal pose, inertias, payload, collisions and actuator settings across simulators. Recheck the observation and action mapping after any change. The bundled policies are for testing in simulation. They have not been validated on your hardware.

**仿真测试可直接使用仓库提供的策略。训练自己的 CyberDog 时，请替换为真实机器对应的 URDF 和 MuJoCo 模型，核对关节、惯量、载荷及电机参数后重新训练。** 盲爬策略不使用雷达数据，但雷达和安装板的重量仍会影响步态。

Training and simulation use the [training URDF](assets/urdf/cyberdog.urdf) and [MuJoCo model](assets/cyberdog.xml) with the mounting plate and Livox Avia (14.2315 kg total). The [bare CyberDog URDF](assets/urdf/cyberdog_bare.urdf) is a reference only. It removes both payloads from that same model and shares the mesh folder. There is no bare simulation or training profile.

**裸机仅提供 [URDF](assets/urdf/cyberdog_bare.urdf) 作建模参考。** 训练与仿真均使用带安装板和 Livox Avia 的模型。单帧观测 45 维，策略输入为 5 帧共 225 维。

## Keyboard control in MuJoCo

Install dependencies from the repository root with `python -m pip install -r sim2sim/requirements.txt`. In an interactive Linux terminal, choose one command. The native MuJoCo viewer opens in a separate window.

```bash
cd sim2sim
# Rough terrain
python deploy_mujoco.py cyberdog_rough_4.yaml
# Flat ground
python deploy_mujoco.py cyberdog_flat.yaml
```

**Click the terminal to drive. A single keypress keeps the command active until you change it. Press k to stop before switching windows.** The viewer handles mouse controls. The terminal shows the current command and speed settings.

**请在启动程序的终端里控制机器狗。** 按一次方向键后持续运动，松手或切换窗口不会自动停下。切换窗口前按 `k` 停止。启动时指令为零，线速度和角速度档位均从 0.1 开始。按三次 `w`，再按 `i`，即以 0.4 m/s 前进。

| Key | Control | 操作 |
|---|---|---|
| `i` / `,` | Forward / backward | 前进 / 后退 |
| `j` / `l` | Turn left / right | 原地左转 / 右转 |
| `u` / `o` | Forward with left / right yaw | 前进并左转 / 右转 |
| `m` / `.` | Reverse with negative / positive yaw | 后退并右转 / 左转 |
| `Shift + J/L` | Strafe left / right | 向左 / 向右平移 |
| `Shift + U/O/M/.` | Diagonal translation | 左前 / 右前 / 左后 / 右后平移 |
| `q` / `z` | Increase / decrease both speeds | 同时调高 / 调低两档速度 |
| `w` / `x` | Linear speed ±0.1 m/s | 仅调线速度 |
| `e` / `c` | Angular speed ±0.1 rad/s | 仅调角速度 |
| `k` or Space | Stop | 停止 |
| `r` | Reset pose and policy history | 复位 |
| Esc or Ctrl+C | Quit | 退出 |

## Train and export

Use a separate Python 3.8 environment with [NVIDIA Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) and a CUDA-compatible PyTorch build. The development system used a local PyTorch 2.3 development build. The simulator, CUDA and PyTorch are external dependencies. The training folder includes the matching rsl_rl sources. Run from that folder so unrelated editable installs do not take precedence.

```bash
cd training
python -m pip install -r requirements.txt
python -m legged_gym.scripts.train --task cyberdog_flat --headless --num_envs 1024 --max_iterations 100 --from_rough
python -m legged_gym.scripts.train --task cyberdog_rough --headless
```

The first command reproduces the flat fine-tuning recipe. It initializes only the actor from the bundled rough ONNX, creates a fresh critic and uses a fixed learning rate of 1e-5. Omit `--from_rough` for the original flat training recipe from scratch. The second command starts the full rough training schedule. The terrain mesh itself requires substantial GPU memory. GPU simulation is not bitwise deterministic.

Checkpoints are written under `training/logs/`, which Git ignores. To replace a bundled policy, run the following from `training/` after setting FLAT_RUN or ROUGH_RUN to the run directory name, with a trusted checkpoint from the matching task. The exporter replaces that profile's model and updates its YAML identifiers after checking PyTorch versus ONNX outputs. Exporting a new rough actor also changes the initialization used by future flat fine-tuning runs.

```bash
python export.py flat "logs/flat_cyberdog/${FLAT_RUN}/model_50.pt"
python export.py rough "logs/rough_cyberdog_v8/${ROUGH_RUN}/model_17500.pt"
```

## Policy interface

Each 50 Hz decision uses five frames in chronological order. The deployment interfaces repeat the first frame on entry. Training clears history on reset. The critic may use privileged simulation state.

| Single frame | Values | Scale |
|---|---:|---|
| Body angular velocity | 3 | 0.25 |
| Gravity in the body frame | 3 | 1 |
| Velocity command | 3 | 2, 2, 0.25 |
| Joint position relative to nominal pose | 12 | 1 |
| Joint velocity | 12 | 0.05 |
| Previous action | 12 | 1 |

The actor maps 225 inputs to 12 actions ordered FL, FR, RL, RR with hip, thigh and calf per leg. Deployment clips actions to ±6, scales them by 0.125, 0.25 and 0.25 rad, and adds the nominal pose. The original flat training clip is ±100. MuJoCo maps joint names to actuator addresses. The hardware adapter also applies joint signs. Both backends read the same files under `policies/cyberdog/`.

## C++ build

Install CMake, a C++17 compiler, oneTBB, yaml-cpp and ONNX Runtime C++ headers and shared library for the target architecture. Use a runtime that supports opset 13. Set ORT_ROOT to the directory containing include and lib.

```bash
cmake -S sim2real -B build -DORT_ROOT="$ORT_ROOT" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

The build uses the source tree's policies by default. Set `RL_SAR_POLICY_DIR` to the absolute path of a copied `policies` directory when relocating the binary.

## Locomotion board

### Connect a PC to CyberDog 1

See Xiaomi's [cyberdog_motor_sdk](https://github.com/MiRoboticsLab/cyberdog_motor_sdk) for the USB connection, firmware check and cross-build environment. The addresses below are the documented USB defaults. Use your robot's credentials and verify SSH host keys.

1. Connect the PC to the middle USB Type-C **download** port with a data cable. Wait for `L4T-README`. On the Linux PC, check that the USB interface has an address (typically `192.168.55.100`) and test the NX.

   ```bash
   ip -br addr
   ping -c 3 192.168.55.1
   ssh mi@192.168.55.1
   ```

2. On the NX, check the firmware and connect to the locomotion board. Xiaomi specifies version `1.0.0.94` or later for its SDK.

   ```bash
   athena_version -v
   ping -c 3 192.168.55.233
   ssh root@192.168.55.233
   ```

3. On the board, run `uname -m` to check the architecture. Run `exit` to return to the NX and `exit` again to return to the PC.

**Stop here for a connection check.** The [hardware adapter](sim2real/src/cyberdog_loco_hardware.cpp) accesses motor SPI and the serial IMU directly. It does not link Xiaomi's Motor SDK or LCM. The SDK's developer initialization and user motor mode settings apply to its own controller workflow. They change persistent robot state and do not establish safe, exclusive SPI access for this controller.

### Build and transfer

The ARM64 target is the CyberDog locomotion board. In the vendor cross-build environment, run `bash sim2real/cross-build.sh /absolute/target-prefix build-arm64`. The prefix must contain target yaml-cpp and TBB headers, libraries and TBB CMake files. Set `ORT_ROOT` for an external target ONNX Runtime prefix. The script defaults to the vendor OpenWrt toolchain and accepts a `TOOLCHAIN_FILE` override. It only builds the binary.

In the original two-step deployment, the PC stages the ARM64 executable, target libraries, YAML files and ONNX policies on the NX. The NX forwards them to the locomotion board, which runs inference and controls the motors. The NX is a transfer host in this workflow.

This repository omits the transfer scripts. For the same layout, transfer the new `cyberdog` executable, its target libraries and the entire `policies/cyberdog/` tree together. On the board, set `RL_SAR_POLICY_DIR` to the parent directory of `cyberdog/`. The original scripts expect different executable names and paths.

**Hardware mode is untested in this extraction.** It requires the explicit `--hardware` flag, a profile and an interactive terminal. It can command motors. No hardware or service is started by the examples above. Check the specific robot's calibration, joint directions, controller ownership, fault handling and independent emergency stop before considering powered tests. The program does not stop competing services. Never treat an offline check as approval for a live run.
