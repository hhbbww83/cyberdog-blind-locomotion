# Sources and attribution

This repository combines selected upstream files, local CyberDog adaptations and new integration code. Each link below pins the Git revision used as the comparison baseline. See [the change map](CHANGES.zh-CN.md) for the scope of edits.

| Source | Revision | Included components | Terms |
|---|---|---|---|
| [leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym) | [8fa29ac](https://github.com/leggedrobotics/legged_gym/commit/8fa29acc6fd1910c3d9659eef6310bdd301cde0a) | Training framework, modified robot environment and terrain | [BSD 3-Clause](training/LICENSE) |
| [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl) | [v1.0.2, 2ad79cf](https://github.com/leggedrobotics/rsl_rl/commit/2ad79cf0caa85b91721abfe358105f869a784121) | PPO runner, storage, modified actor and optimizer update | [BSD 3-Clause](training/LICENSE.rsl_rl) |
| [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | [276801e](https://github.com/unitreerobotics/unitree_rl_gym/commit/276801e46c5d433564f24658bac64f254b7d2d4b) | MuJoCo deployment adapted for CyberDog | [BSD 3-Clause](sim2sim/LICENSE) |
| [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar) | [1107ea8](https://github.com/fan-ziqi/rl_sar/commit/1107ea86c89d586928b35d75c968323639aede9a) | C++ controller core, FSM, observation buffer and inference framework | [Apache 2.0](sim2real/LICENSE) |

The C++ adaptation adds a CyberDog hardware interface, state machine, policy contracts and offline checks. The original authors retain their copyrights. Changes in this distribution do not imply endorsement by the original projects.

Related hardware and model references include [MiRoboticsLab/cyberdog_locomotion](https://github.com/MiRoboticsLab/cyberdog_locomotion) and [MiRoboticsLab/cyberdog_simulator](https://github.com/MiRoboticsLab/cyberdog_simulator). The URDF, MJCF, terrain and converted meshes here come from local CyberDog project directories. Exact upstream correspondence and redistribution terms for the converted assets have not been established. The code licenses above do not establish rights to those assets or the policy weights. No blanket license is granted for those files. NVIDIA Isaac Gym is distributed separately.
