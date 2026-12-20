[![Ubuntu 22.04](https://img.shields.io/badge/Ubuntu-22.04-E95420.svg)](https://ubuntu.com/)
[![Windows 11](https://img.shields.io/badge/Windows-11-blue.svg)](https://www.microsoft.com/zh-cn/windows/windows-11)
[![Isaac Sim 6.2.0](https://img.shields.io/badge/Isaac_Sim-6.2.0-brightgreen.svg)](https://developer.nvidia.com/isaac-sim)
[![Isaac Lab 3.1.0](https://img.shields.io/badge/Isaac_Lab-3.1.0-orange.svg)](https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/isaaclab/installation.html)
[![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-blue.svg)](https://docs.ros.org/en/humble/)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-blue.svg)](https://docs.ros.org/en/jazzy/)

# RflyArm

RflyArm 是面向空中换灯任务的六旋翼飞行机械臂室内仿真平台。Ubuntu 22.04 和 Windows 11 共用同一套仿真平台、机器人模型和章节实验代码。

## 安装

[Isaac Lab 3.1.0 官方安装教程](https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/isaaclab/installation.html) · [Isaac Sim 6.2.0](https://developer.nvidia.com/isaac-sim) · [ROS 2 配置指南](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_ros.html)

## 运行

在 `RflyArm` 根目录执行命令。Windows 使用 [run.cmd](run.cmd)，Ubuntu 使用 [run.py](run.py)。两端默认从同级目录 `IsaacLab` 加载 Python 3.12 虚拟环境。若 Isaac Lab 位于其他位置，可用 `ISAACLAB_PATH` 指定其根目录。

### 启动仿真

先检查环境，再启动[标准场景](simulation/run_simulation.py)。标准场景默认开启双 RGB-D 相机和激光雷达。平台初始锁定在地面，收到起飞指令后接受飞行控制。

```powershell
# Windows PowerShell
.\run.cmd doctor
.\run.cmd sim
```

```bash
# Ubuntu Bash
python3 run.py doctor
python3 run.py sim
```

按 **Ctrl+C** 退出当前仿真后，可选择以下任一场景。通过 SSH 运行仿真时加 `--viz none`，例如 `.\run.cmd sim --viz none` 或 `python3 run.py sim --viz none`。

```powershell
# Windows PowerShell
# 平台固定在天花板下
.\run.cmd sim --scenario fixed

# 空中悬停，保留双 RGB-D 相机，关闭雷达
.\run.cmd sim --scenario hover

# 无界面运行，保留飞控与 ROS 2，关闭相机和雷达
.\run.cmd sim --viz none --no-cameras --no-lidar
```

```bash
# Ubuntu Bash
python3 run.py sim --scenario fixed
python3 run.py sim --scenario hover
python3 run.py sim --viz none --no-cameras --no-lidar
```

标准和固定场景可通过 `--config` 指定[配置文件](config/simulation/default.yaml)，例如 Windows 使用 `--config .\config\simulation\default.yaml`，Ubuntu 使用 `--config ./config/simulation/default.yaml`。悬停位置和机械臂限速见[场景选项](docs/windows.md)。

### 拆灯演示

[拆灯演示](tasks/bulb_removal/remove_bulb.py)会自行启动仿真。先退出同一 ROS 域内的其他仿真和控制程序，每次选择一条命令。无界面运行时在命令末尾加 `--viz none`。

```powershell
# Windows PowerShell
# 起飞、接触天花板、锁定平台、旋拧五次，确认灯泡解锁后返回 1 米高度
.\run.cmd task remove-bulb

# 固定平台待机
.\run.cmd task remove-bulb --fixed

# 固定平台旋拧五次
.\run.cmd task remove-bulb --fixed-remove

# 固定平台旋拧一次
.\run.cmd task remove-bulb --fixed-remove-once
```

```bash
# Ubuntu Bash
python3 run.py task remove-bulb
python3 run.py task remove-bulb --fixed
python3 run.py task remove-bulb --fixed-remove
python3 run.py task remove-bulb --fixed-remove-once
```

### 自动测试

先退出当前仿真。回归测试需要 Isaac Lab 环境中的 pytest。`check-flight` 会在本机 ROS 域 168 启动独立仿真，验证起飞、速度控制、超时制动和位置保持。详见[测试与验收](tests/README.md)。

| 检查项 | Windows PowerShell | Ubuntu Bash |
|---|---|---|
| 回归测试 | `.\run.cmd test -q` | `python3 run.py test -q` |
| 飞行控制 | `.\run.cmd check-flight` | `python3 run.py check-flight` |

## 章节实验

[第 1 至 16 章](experiments)共 33 项实验，包括 23 项仿真实验和 10 项离线实验。使用 `experiment --list` 查询编号。以下以[第 6 章](experiments/ch06/README.md)为例，实验 1 分析已有样本，实验 2 启动仿真并记录接触和滑移。

```powershell
# Windows PowerShell
.\run.cmd experiment --list
.\run.cmd experiment ch06 exp01 --headless
.\run.cmd experiment ch06 exp02 --headless
```

```bash
# Ubuntu Bash
python3 run.py experiment --list
python3 run.py experiment ch06 exp01 --headless
python3 run.py experiment ch06 exp02 --headless
```

两端均可使用 `python run.py`。若 Ubuntu 仅提供 `python3`，请将下列命令中的 `python` 替换为 `python3`。

```sh
python run.py doctor
python run.py experiment --list
python run.py experiment ch06 exp01 --headless
python run.py experiment ch06 exp02 --headless
```

- 33 项实验均支持 `--headless`。原有脚本入口仍可使用，例如 `python experiments/ch06/exp02_contact_slip/run.py --headless`。
- [第 7 章](experiments/ch07/README.md)实验 3 读取实验 1 和 2 的实测数据。先完成 7.1 和 7.2，再执行 `python run.py experiment ch07 exp03 --headless`。跨章节的数据依赖见[章节实验复现](tests/README.md#章节实验复现)。
- 每项实验的报告和数据保存在对应的 `outputs/` 目录中。重复运行会更新同名文件，请提前保存需要保留的结果。

## ROS 2 控制

平台自动加载 Isaac Sim 内置的 ROS 2。Ubuntu 22.04 使用 [Humble](https://docs.ros.org/en/humble/)，Windows 11 使用 [Jazzy](https://docs.ros.org/en/jazzy/)。

标准场景发布 26 个话题，订阅 10 个话题。悬停场景保留双路相机，关闭激光雷达。话题、消息类型、坐标系及通信参数见 [ROS 2 接口](docs/ros2.md)。分步操作见[手动拆灯时序](docs/manual-sequence.md)。

### 检查通信

启动标准场景，等待日志出现 `Rflyarm ROS ready`。在仓库根目录另开一个终端，保持相同的 `ROS_DOMAIN_ID`。严格比对前先关闭其他订阅者和控制程序。

```powershell
# Windows PowerShell
# 比对话题名称
.\run.cmd probe --timeout 30 --baseline tests\regression\standard_graph.json --topics-only

# 检查类型、QoS、坐标系以及时钟、状态、图像和点云
.\run.cmd probe --seconds 5 --timeout 60 --baseline tests\regression\standard_graph.json
```

```bash
# Ubuntu Bash
python3 run.py probe --timeout 30 --baseline tests/regression/standard_graph.json --topics-only
python3 run.py probe --seconds 5 --timeout 60 --baseline tests/regression/standard_graph.json
```

第二条命令的输出应包含 `/lidar/points` 的采样间隔。悬停场景可用 `.\run.cmd probe --seconds 5` 或 `python3 run.py probe --seconds 5` 查看数据。

### 手动控制

在独立 ROS 域中启动标准仿真，另开已配置 [ROS 2 命令行](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_ros.html) 的终端，使用相同的 `ROS_DOMAIN_ID`。请逐条执行以下命令。

```sh
# 查看飞行、关节和任务反馈，每条命令按 Ctrl+C 结束
ros2 topic echo /drone/pose
ros2 topic echo /drone/velocity
ros2 topic echo /joint_states
ros2 topic echo /task/states

# 打开夹爪
ros2 topic pub --once --qos-depth 1 /gripper/cmd_position std_msgs/msg/Float64 '{data: 1.0}'

# 设置机械臂五个主动关节的目标角度
ros2 topic pub --once --qos-depth 1 /joint_command sensor_msgs/msg/JointState '{name: [arm_joint1, arm_joint2, arm_joint3, arm_joint5, arm_joint6], position: [0.0, 0.0, 0.0, 0.0, 0.0]}'
```

**起飞**　根据当前终端选择一条命令，等待平台在约 1 米高度稳定。

```powershell
# Windows PowerShell
ros2 --% topic pub --once --qos-depth 10 /task/command std_msgs/msg/String "{data: '{\"action\":\"takeoff\"}'}"
```

```bash
# Ubuntu Bash
ros2 topic pub --once --qos-depth 10 /task/command std_msgs/msg/String "{data: '{\"action\":\"takeoff\"}'}"
```

**速度控制**　两端使用相同命令。

```sh
# 以 20 Hz 沿 map 的 +X 方向发送 0.2 m/s 的速度指令
ros2 topic pub -r 20 --qos-depth 1 /drone/cmd_vel geometry_msgs/msg/TwistStamped '{header: {frame_id: map}, twist: {linear: {x: 0.2}}}'
```

按 **Ctrl+C** 停止持续发布。仿真端超过 0.5 秒未收到有效速度指令时会减速，停稳后保持当前位置。切换位姿与速度控制前应停止上一条指令流。

## 项目架构

| 目录 | 职责 |
|---|---|
| [rflyarm/core](rflyarm/core)、[rflyarm/config](rflyarm/config) | 资产定位、机器人规格、物理时钟、坐标变换与配置校验 |
| [rflyarm/launch](rflyarm/launch) | 命令分发、Isaac Lab 与 ROS 2 环境、进程管理 |
| [simulation/engine](simulation/engine) | 场景装配、物理主循环和资源清理 |
| [simulation/hover](simulation/hover) | 悬停入口、飞控增益、机械臂限速与双相机配置 |
| [simulation/robot](simulation/robot) | 飞控、旋翼动力学、机械臂与夹爪控制 |
| [simulation/ros](simulation/ros) | 话题定义、控制指令、状态反馈和任务客户端 |
| [simulation/world](simulation/world)、[sensors](simulation/sensors)、[visualization](simulation/visualization) | 场景、物理机构、相机、雷达和显示 |
| [experiments](experiments) | 第 1 至 16 章共 33 个实验，包括离线分析和 ROS 2 仿真。第 17 章预留 |
| [tasks/bulb_removal](tasks/bulb_removal) | 拆灯流程、到位判据与旋转指标 |

详见[仿真架构](docs/architecture.md)和[测试与验收](tests/README.md)。
