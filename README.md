[![Windows 11](https://img.shields.io/badge/Windows-11-blue.svg)](https://www.microsoft.com/zh-cn/windows/windows-11)
[![Isaac Sim 6.2.0](https://img.shields.io/badge/Isaac_Sim-6.2.0-brightgreen.svg)](https://developer.nvidia.com/isaac-sim)
[![Isaac Lab 3.1.0](https://img.shields.io/badge/Isaac_Lab-3.1.0-orange.svg)](https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/isaaclab/installation.html)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-blue.svg)](https://docs.ros.org/en/jazzy/)

# RflyArm

RflyArm 是基于 Isaac Sim 6.2.0 和 Isaac Lab 3.1.0 的六旋翼飞行机械臂室内仿真平台。Windows 版使用 Isaac Sim 内置的 ROS 2 Jazzy 和 Fast DDS，沿用 Ubuntu 版的话题名称。

## 安装

按 [Isaac Lab 3.1.0 官方安装教程](https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/isaaclab/installation.html) 准备 `uv`。将本项目的 `feature/windows-support` 分支放在 `C:\dev\RflyArm`，在 PowerShell 中将 Isaac Lab 安装到同级目录。已有对应环境可直接进入[运行](#运行)。

```powershell
Set-Location C:\dev
git clone -c core.longpaths=true -b release/3.1.0 https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout --detach f3d97ac395a80cede8267996b44c72df63ff5739
Set-Location .\IsaacLab
uv sync --frozen --python 3.12 --extra isaacsim --no-dev
uv pip install --python .\.venv\Scripts\python.exe numpy==2.3.1 pytest==9.2.0
```

NumPy 2.3.1 同时满足 Isaac Sim 和 Numba 的要求。重新执行 `uv sync` 后需再执行最后一行。首次启动时请按提示阅读并确认 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。

## 运行

在 `C:\dev\RflyArm` 打开 PowerShell，运行以下命令启动[标准仿真](simulation/run_simulation.py)。

```powershell
.\run.cmd sim
```

[run.cmd](run.cmd) 自动使用同级 `IsaacLab` 虚拟环境中的 Python 调用 [run.py](run.py)，无需激活环境或修改 `Path`。可用 `.\run.cmd doctor` 检查环境，`.\run.cmd test -q` 运行测试。

标准场景默认开启双 RGB-D 相机和激光雷达。平台从地面锁定状态开始，收到起飞指令后接受飞行控制。按 **Ctrl+C** 退出后，可选择其他场景。

```powershell
# 平台固定在天花板下
.\run.cmd sim --scenario fixed

# 空中悬停，保留双 RGB-D 相机，关闭雷达
.\run.cmd sim --scenario hover

# 无界面运行，保留飞控与 ROS 2，关闭相机和雷达
.\run.cmd sim --viz none --no-cameras --no-lidar
```

标准和固定场景支持 `--config .\config\simulation\default.yaml`，参见[默认配置](config/simulation/default.yaml)。悬停场景的位置偏移和机械臂限速见[场景选项](docs/windows.md)。通过 SSH 运行仿真或拆灯任务时加 `--viz none`。

[拆灯演示](tasks/bulb_removal/remove_bulb.py)会自行启动仿真。运行前请关闭同一 ROS 域内的其他仿真和控制程序。

```powershell
# 起飞、接触天花板、锁定平台、旋拧五次，确认灯泡解锁后返回 1 米高度
.\run.cmd task remove-bulb

# 固定平台待机
.\run.cmd task remove-bulb --fixed

# 固定平台旋拧五次
.\run.cmd task remove-bulb --fixed-remove

# 固定平台旋拧一次
.\run.cmd task remove-bulb --fixed-remove-once
```

## ROS 2 控制

标准场景发布 26 个话题，订阅 10 个话题。方向以仿真器为准。相机话题的 `<prefix>` 分别为 `/hand_camera` 和 `/head_camera`。悬停场景省略点云、`/tf` 和 `/tf_static`。

| 模块 | 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|---|
| 飞行平台 | 输入 | `/drone/cmd_pose` | `geometry_msgs/msg/PoseStamped` | `map` 下的目标位姿 |
| 飞行平台 | 输入 | `/drone/cmd_vel` | `geometry_msgs/msg/TwistStamped` | `map` 下的线速度和偏航角速度 |
| 飞行平台 | 输出 | `/drone/pose` | `geometry_msgs/msg/PoseStamped` | 实际位姿 |
| 飞行平台 | 输出 | `/drone/velocity` | `geometry_msgs/msg/TwistStamped` | 实际线速度与角速度 |
| 夹爪 | 输入 | `/gripper/cmd_position` | `std_msgs/msg/Float64` | 归一化开度，−1 关闭，+1 打开 |
| 机械臂与夹爪 | 输入 | `/joint_command` | `sensor_msgs/msg/JointState` | 关节角（rad）及夹爪开度 |
| 机械臂与夹爪 | 输出 | `/joint_states` | `sensor_msgs/msg/JointState` | 关节与夹爪反馈 |
| 机械臂 | 输入 | `/arm/cmd_ee_pos` | `std_msgs/msg/Float64MultiArray` | 末端目标 `[x, y, z, pitch, roll]` |
| 机械臂 | 输入 | `/arm/cmd_joint_vel` | `sensor_msgs/msg/JointState` | 五个主动关节的速度（rad/s） |
| 机械臂 | 输出 | `/arm/ee_pos`、`/arm/ee_pos_world` | `std_msgs/msg/Float64MultiArray` | 机体系、世界系末端位姿 |
| 机械臂 | 输出 | `/arm/joint_velocity` | `sensor_msgs/msg/JointState` | 实测关节速度 |
| 任务 | 输入 | `/task/command` | `std_msgs/msg/String` | JSON 指令 `takeoff` 和 `platform_lock` |
| 任务 | 输出 | `/task/states` | `std_msgs/msg/String` | 飞行、锁定和灯泡状态 |
| 仿真时钟 | 输出 | `/clock` | `rosgraph_msgs/msg/Clock` | 仿真时间 |
| 仿真 | 输入 | `/sim/command` | `std_msgs/msg/String` | 暂停、恢复、重置、步进 |
| 仿真 | 输入 | `/sim/config` | `std_msgs/msg/String` | 局部更新本轮参数或指定下轮初始条件 |
| 仿真 | 输出 | `/sim/status` | `std_msgs/msg/String` | 运行状态、轮次、步数、配置和执行结果 |
| 飞行平台 | 输入 | `/drone/cmd_wrench` | `geometry_msgs/msg/WrenchStamped` | 机体系总推力与三轴力矩 |
| 飞行平台 | 输出 | `/drone/rotor_states` | `std_msgs/msg/String` | 六旋翼推力、转速和饱和状态 |
| 夹爪 | 输出 | `/gripper/wrench` | `geometry_msgs/msg/WrenchStamped` | 腕关节六维反力，含重力和惯性负载 |
| 传感器 | 输出 | `/imu/data` | `sensor_msgs/msg/Imu` | 机体系角速度、比力和姿态 |
| 传感器 | 输出 | `/gnss/fix` | `sensor_msgs/msg/NavSatFix` | 模拟 WGS84 定位 |
| 物体 | 输出 | `/ground_truth/objects` | `std_msgs/msg/String` | 灯泡和灯座的位姿与速度真值 |
| 接触 | 输出 | `/contact/states` | `std_msgs/msg/String` | 物理接触点、法向力和相对滑移速度 |
| 激光雷达 | 输出 | `/lidar/points` | `sensor_msgs/msg/PointCloud2` | `lidar_link` 下的点云 |
| 坐标变换 | 输出 | `/tf`、`/tf_static` | `tf2_msgs/msg/TFMessage` | `map → flight_base → lidar_link` |
| RGB-D 相机 | 输出 | `<prefix>/color/image_raw`、`<prefix>/depth/image_raw` | `sensor_msgs/msg/Image` | 彩色图和深度图 |
| RGB-D 相机 | 输出 | `<prefix>/color/camera_info`、`<prefix>/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | 相机内参 |

默认连续运行。需要逐步调试、重置环境、设置传感器噪声或直接控制推力时，参见[仿真管理与上层实验](docs/ros2.md#仿真管理与上层实验)。

### 检查通信

在标准场景运行时，等待日志出现 `Rflyarm ROS ready`。在仓库根目录另开一个 PowerShell，使用相同的 `ROS_DOMAIN_ID`。以下命令使用内置 ROS 2。

```powershell
# 比对话题名称
.\run.cmd probe --timeout 30 --baseline tests\regression\standard_graph.json --topics-only

# 检查类型、QoS、坐标系以及时钟、状态、图像和点云
.\run.cmd probe --seconds 5 --timeout 60 --baseline tests\regression\standard_graph.json
```

第二条命令的结果中应有 `/lidar/points` 的采样间隔。严格比对前关闭其他订阅者和控制程序。悬停场景用 `.\run.cmd probe --seconds 5` 查看数据。若要自动验证起飞、速度控制、超时刹停和位置保持，先退出当前仿真，运行 `.\run.cmd check-flight`。该命令会在本机 ROS 域 168 启动独立仿真。

### 手动控制

在单独的仿真域中运行 `.\run.cmd sim`。以下示例在已配置 [ROS 2 命令行](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_ros.html) 的 Windows PowerShell 中逐条执行。控制端与仿真端使用相同的 `ROS_DOMAIN_ID`。

```powershell
# 查看飞行、关节和任务反馈，每条命令按 Ctrl+C 结束
ros2 topic echo /drone/pose
ros2 topic echo /drone/velocity
ros2 topic echo /joint_states
ros2 topic echo /task/states

# 打开夹爪
ros2 topic pub --once --qos-depth 1 /gripper/cmd_position std_msgs/msg/Float64 '{data: 1.0}'

# 设置机械臂五个主动关节的目标角度
ros2 topic pub --once --qos-depth 1 /joint_command sensor_msgs/msg/JointState '{name: [arm_joint1, arm_joint2, arm_joint3, arm_joint5, arm_joint6], position: [0.0, 0.0, 0.0, 0.0, 0.0]}'

# 起飞，等待平台在约 1 米高度稳定
ros2 --% topic pub --once --qos-depth 10 /task/command std_msgs/msg/String "{data: '{\"action\":\"takeoff\"}'}"

# 以 20 Hz 沿 map 的 +X 方向发送 0.2 m/s 的速度指令
ros2 topic pub -r 20 --qos-depth 1 /drone/cmd_vel geometry_msgs/msg/TwistStamped '{header: {frame_id: map}, twist: {linear: {x: 0.2}}}'
```

按 **Ctrl+C** 停止持续发布。仿真端超过 0.5 秒未收到有效速度指令时会减速，停稳后保持当前位置。位姿与速度控制共用飞行平台，切换前应停止上一条指令流。消息字段、坐标系与 QoS 见 [ROS 2 接口](docs/ros2.md)，完整操作见[手动拆灯时序](docs/manual-sequence.md)。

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
| [experiments](experiments) | 第 01 至 17 章的独立实验目录，通过 ROS 2 接入仿真 |
| [tasks/bulb_removal](tasks/bulb_removal) | 拆灯流程、到位判据与旋转指标 |

详见[仿真架构](docs/architecture.md)和[测试与验收](tests/README.md)。
