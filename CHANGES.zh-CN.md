# CyberDog 盲爬开发记录

本仓库保留平地与崎岖两种任务，训练、仿真和部署共用关节定义及策略接口。运行命令见 [README](README.md)，各项目原址、确切版本及许可证见 [NOTICE](NOTICE.md)。

## 如何区分上游与本地改动

比对起点为各本地仓库的 Git HEAD。训练框架从该版本提取，再合入本地环境、任务及算法改动。MuJoCo 和控制端从对应版本衍生的本地实现裁剪，并重新编写最小入口。原仓库中尚未跟踪的文件也按用途筛选。下表中的数量是提取前相对 HEAD 的已跟踪文件变化数，包含删除，不含新文件，不能用来估算个人贡献量。

|原项目|跟踪文件变化|保留的改动及代码入口|
|---|---:|---|
|legged_gym|9|[任务注册](training/legged_gym/envs/__init__.py)、[平地与基础参数](training/legged_gym/envs/cyberdog/cyberdog_config.py)、[崎岖 V8](training/legged_gym/envs/cyberdog/cyberdog_rough_v8_config.py)、[环境](training/legged_gym/envs/base/legged_robot.py)及[地形课程](training/legged_gym/utils/terrain.py)|
|rsl_rl|2|[动作分布](training/rsl_rl/modules/actor_critic.py)增加标准差上下限，[PPO](training/rsl_rl/algorithms/ppo.py)更新后约束探索噪声。另有本地[对称 PPO](training/legged_gym/algorithms/symmetric_ppo.py)与[镜像映射](training/legged_gym/utils/symmetry.py)|
|unitree_rl_gym|3|从 deploy/deploy_mujoco/deploy_mujoco.py 提取重力投影、关节地址与电机顺序映射、PD 控制，改为[单一 ONNX 入口](sim2sim/deploy_mujoco.py)。原项目另两处实机脚本改动不进入此链路|
|rl_sar|144|其中 130 个为删除。保留 core 中的推理、历史观测、控制循环和 RL SDK，以及新增的 [CyberDog FSM](sim2real/include/fsm_cyberdog.hpp)、[SPI 与 IMU 适配](sim2real/src/cyberdog_loco_hardware.cpp)和[控制入口](sim2real/src/rl_real_cyberdog_loco.cpp)|

## 两份策略的来历

- **崎岖**沿用原运控配置中的 V8 第 17,500 轮 ONNX，已核对原 checkpoint 和 ONNX 的 SHA-256。训练用高度采样可供 critic 使用，部署 actor 只接收本体观测和速度指令。
- **平地**原有 cyberdog_flat.yaml 指向的 TorchScript 文件未在原位置找到。仓库附带的平地示例由整理期间在 Isaac Gym 中重新训练得到。从崎岖策略 V8 提取 actor，重建 critic，以 1,024 个平地环境微调 100 轮，保留 model_50.pt 导出的 ONNX。原有从零训练入口仍可使用。两个模型均只随附推理权重。
- **选型依据**为同一初始姿态的短时 MuJoCo 对照。前进指令 0.4 m/s，10 秒后第 50 轮的平面位置约为 (4.03, −0.14) m，第 100 轮约为 (3.52, 0.80) m。从零训练第 750 轮约为 (0.14, −0.01) m，第 1,000 轮约为 (4.58, −0.59) m。这些数据只用于挑选演示模型，未作独立成功率评估。

## 本次精简做了什么

- 只登记两项 CyberDog 任务。去掉外部感知、教师蒸馏、其他机器人入口、循环网络、TorchScript 导出和批量实验工具。URDF 保留实际安装支架与载荷的惯性、碰撞和外观，策略不读取传感器图像或点云。
- 对两种地形各保留一个 MuJoCo 场景。沿用本地 unitree_rl_gym 的终端键盘布局和原生 MuJoCo 查看器，在终端按一次方向键后持续运动，按 k 停止。两个部署端读取相同 YAML 和 ONNX。
- 保留被动、起身、运动、趴下及跌倒阻尼状态、输入尺寸和模型指纹检查、策略超时保护。取消自动终止其他进程、远程控制、里程计转发、相机与高程图接收、数据采集及上传脚本。
- [导出工具](training/export.py)、平地迁移选项、离线检查、交叉编译脚本和[验收测试](verify.py)是本次整理新增的内容。原始训练日志、电脑用户名、个人网络配置、校准文件、第三方 SDK、编译产物与其他版本的权重不随仓库分发。

## 电脑连接 CyberDog 1

参照小米官方 [cyberdog_motor_sdk](https://github.com/MiRoboticsLab/cyberdog_motor_sdk)。使用支持数据传输的 USB 线连接机身中间的 Type-C download 接口，等待出现 `L4T-README`。以下是官方 USB 默认地址，登录时核对主机指纹并使用设备自己的凭据。

**第一步，在 Linux 电脑上登录 NX。** 用 `ip -br addr` 查看 USB 网卡，电脑通常获得 `192.168.55.100`。测试 NX 连通性时应 ping `192.168.55.1`，ping 电脑自己的地址无法验证 NX 是否可达。

```bash
ip -br addr
ping -c 3 192.168.55.1
ssh mi@192.168.55.1
```

**第二步，在 NX 上检查版本并登录运控板。** 小米 Motor SDK 要求固件版本至少为 `1.0.0.94`。满足这个版本条件仍需单独验证本项目的硬件兼容性。

```bash
athena_version -v
ping -c 3 192.168.55.233
ssh root@192.168.55.233
```

**第三步，在运控板上执行 `uname -m` 查看架构。** 执行一次 `exit` 返回 NX，再执行一次返回电脑。到这里已完成连接检查。

### 与官方电机控制模式的关系

本项目的[硬件接口](sim2real/src/cyberdog_loco_hardware.cpp)直接通过 SPI 与电机通信，通过串口读取 IMU，无需链接 Motor SDK 或 LCM。官方 SDK 的本地示例、Docker 交叉编译环境和电机控制模式详见上方官方文档。

仅检查连接时无需执行 `/robot/initialize.sh`、修改 `user_code_ctrl_mode.txt` 或重启。官方 SDK 的这些步骤会改变机器人配置，无法据此确认本控制器已独占 SPI。未确认控制权前不要启动硬件模式或并行运行其他电机控制程序。

## 实机文件传输

原工程由电脑把 ARM64 程序、目标库、YAML 和 ONNX 传至 NX，默认还需在 NX 上执行第二步传输。运控板运行策略推理和电机控制。精简版只提供编译脚本与控制程序，未保留传输脚本。程序名已改为 `cyberdog`，两套策略共用 `policies/cyberdog/base.yaml`，需保留完整的策略目录结构。

## 验证边界

已在 GPU 上执行平地训练与崎岖训练单轮检查。C++ 控制端在 Linux x86-64 本机编译并离线推理，使用小米 OpenWrt GCC 6.4.1 工具链交叉编译至 ARM64。离线测试检查同一组合成输入的连续六帧动作。未在机器狗上运行精简版。实机部署前需另行检查运控板专用依赖、关节标定、控制权、时序与保护机制。

[裸机 URDF](assets/urdf/cyberdog_bare.urdf) 仅供参考，来自当前模型去掉安装板和雷达后的版本。平地和崎岖任务均使用带载荷模型。
