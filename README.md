[![Ubuntu 22.04](https://img.shields.io/badge/Ubuntu-22.04_LTS-brightgreen.svg)](https://releases.ubuntu.com/22.04/)
[![Isaac Sim 6.0.1](https://img.shields.io/badge/Isaac_Sim-6.0.1-brightgreen.svg)](https://developer.nvidia.com/isaac-sim)
[![Isaac Lab 3.0.0 Beta 2](https://img.shields.io/badge/Isaac_Lab-3.0.0_Beta_2-orange.svg)](https://isaac-sim.github.io/IsaacLab/release/3.0.0-beta2/)
[![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-blue.svg)](https://docs.ros.org/en/humble/)

# RflyArm

RflyArm 是基于 Isaac Sim 6.0.1 和 Isaac Lab 3.0.0 Beta 2 的六旋翼飞行机械臂室内仿真平台。

## 安装

按 [Isaac Lab 3.0.0 Beta 2 官方二进制安装教程](https://isaac-sim.github.io/IsaacLab/release/3.0.0-beta2/source/setup/installation/binaries_installation.html) 安装 Isaac Sim 6.0.1 和 Isaac Lab，然后克隆本项目：

```bash
git clone https://github.com/robotswang/RflyArm.git
```

## 运行

```bash
# 启动仿真
cd ~/RflyArm
./run_simulation.py

# 查看仿真时钟、无人机状态、关节状态等
ros2 topic echo /clock
ros2 topic echo /drone/pose
ros2 topic echo /joint_states
ros2 topic echo /arm/ee_pos
ros2 topic echo /task/states

# 查看 RGB-D 图像
ros2 run rqt_image_view rqt_image_view

# 控制夹爪，归一化到 [-1, 1]，-1 为关闭，+1 为打开
ros2 topic pub --once /joint_command sensor_msgs/msg/JointState \
  "{name: [gripper], position: [1.0]}"

# 发送机械臂五个关节的角度目标
ros2 topic pub --once /joint_command sensor_msgs/msg/JointState \
  "{name: [arm_joint1, arm_joint2, arm_joint3, arm_joint5, arm_joint6], position: [0.0, 0.0, 0.0, 0.0, 0.0]}"

# 发送机械臂末端位姿目标，[x, y, z, pitch, roll]，笛卡尔空间平滑
ros2 topic pub --once /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray \
  "{data: [0.0, 0.46, 0.42, 0.06, 0.0]}"

# 平台起飞指令
ros2 topic pub --once /task/command std_msgs/msg/String \
  "{data: '{\"action\":\"takeoff\"}'}"

# 发送 map 坐标系下的飞行平台位姿目标
ros2 topic pub --once /drone/cmd_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: map}, pose: {position: {x: 0.0, y: 0.0, z: 1.0}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

# 锁定飞行平台指令
ros2 topic pub --once /task/command std_msgs/msg/String \
  "{data: '{\"action\":\"platform_lock\",\"enabled\":true}'}"
```

以下为拆灯演示脚本，运行后会自行启动仿真、执行旋拧拆灯任务：

```bash
# 完整流程：起飞、接触天花板、锁定、拆灯、解锁并降落
./remove_bulb.py

# 固定待机：平台直接锁定于天花板，不发送机械臂/夹爪控制指令
./remove_bulb.py --fixed

# 固定平台拆灯：平台直接锁定于天花板，执行五次预设旋拧
./remove_bulb.py --fixed-remove

# 固定平台单次旋拧：使用相同固定初态，但只执行一次预设旋拧
./remove_bulb.py --fixed-remove-once
```

## ROS 2 控制

| 模块 | 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|---|
| 飞行平台 | 输入 | `/drone/cmd_pose` | `geometry_msgs/msg/PoseStamped` | 已起飞后接受；`map` 下的飞行目标位姿 |
| 飞行平台 | 输出 | `/drone/pose` | `geometry_msgs/msg/PoseStamped` | `map` 下的位置与四元数姿态（50 Hz） |
| 机械臂与夹爪 | 输入 | `/joint_command` | `sensor_msgs/msg/JointState` | 可发送任意子集：主动关节 `arm_joint1`、`arm_joint2`、`arm_joint3`、`arm_joint5`、`arm_joint6` 的位置目标（rad），及 `gripper.position` 归一化目标（`[-1,+1]`；`-1` 关闭、`+1` 打开、中间值均可命令）；仿真内部映射到主关节 `[-π/6,+π/6]` rad；`arm_joint4` 为被动腱索关节，不可命令 |
| 机械臂与夹爪 | 输出 | `/joint_states` | `sensor_msgs/msg/JointState` | 五个主动关节的位置（rad），以及 `gripper.position` 归一化反馈（`[-1,+1]`，50 Hz）；夹爪 `velocity` 仍为 rad/s，`effort` 仍为 N·m |
| 机械臂与夹爪 | 输入 | `/arm/cmd_ee_pos` | `std_msgs/msg/Float64MultiArray` | `flight_base`/FLU 下的夹爪 TCP 目标：`[x_m, y_m, z_m, pitch_rad, roll_rad]`；TCP 为 `arm_link6` 局部 +Z 方向固定偏移 0.16 m，夹爪不包含在此命令中 |
| 机械臂与夹爪 | 输出 | `/arm/ee_pos` | `std_msgs/msg/Float64MultiArray` | PhysX 实测夹爪 TCP 反馈：`[x_m, y_m, z_m, pitch_rad, roll_rad]`（50 Hz）；运行时持续与模型 FK 交叉校验 |
| 拆灯任务 | 输入 | `/task/command` | `std_msgs/msg/String` | JSON 命令；仅支持 `takeoff` 和 `platform_lock` |
| 拆灯任务 | 输出 | `/task/states` | `std_msgs/msg/String` | 聚合 JSON 状态：`takeoff_enabled`、`platform_locked`、`bulb_state`、`progress_deg`（50 Hz） |
| 仿真时钟 | 输出 | `/clock` | `rosgraph_msgs/msg/Clock` | 由物理步长推进的 ROS 仿真时间，每个物理步发布一次（250 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/color/image_raw` | `sensor_msgs/msg/Image` | RGB 图像，`rgb8`、640×480（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/color/camera_info` | `sensor_msgs/msg/CameraInfo` | RGB 相机内参与光学坐标系信息（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/depth/image_raw` | `sensor_msgs/msg/Image` | 到成像平面的深度图，`32FC1`、640×480（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | 深度相机内参与光学坐标系信息（50 Hz） |

仿真提供两路 RGB-D 相机，上表中的 `<prefix>` 取以下两个值之一：

| 相机 | 话题前缀 | `frame_id` | 安装 |
|---|---|---|---|
| 手部相机 | `/hand_camera` | `hand_camera_optical_frame` | 随 `arm_link6` 运动，俯视夹爪 TCP 方向 |
| 头部相机 | `/head_camera` | `head_camera_optical_frame` | 固定于飞行平台，光轴朝平台中心 |

相机话题按需发布：没有订阅者时跳过 GPU→CPU 图像传输。`/joint_states` 与 `/drone/pose` 使用 `KEEP_LAST(10)` 队列以便按精确时间戳配对，其余状态话题为 `KEEP_LAST(1)`。

## 项目架构

仓库由共享仿真内核、场景/模型资产，以及固定平台和自由悬停两类拆灯学习任务组成。各 RL/IL 子项目的详细安装、训练与部署方法见其各自的 `README.md`。

```text
RflyArm/
├── run_simulation.py                  # 基础仿真启动入口与 Isaac Lab/Isaac Sim 环境自举
├── remove_bulb.py                     # 基于 ROS 2 的规则拆灯任务时序与演示入口
├── Collected_World/                   # World0.usd 场景入口与已收集的 USD 资产
├── model/                             # 机器人 URDF 与网格源资产
├── simulation/
│   ├── config.py                      # 基础仿真时钟、视角与默认目标配置
│   ├── runtime.py                     # 场景装配、物理主循环与各领域组合入口
│   ├── robot/
│   │   ├── spec.py                    # 机器人关节、限位、TCP 与驱动规格
│   │   ├── flight_controller.py       # 几何飞行控制律
│   │   ├── multirotor_dynamics.py     # 六旋翼分配、推力与力矩施加
│   │   ├── arm_controller.py          # 五个主动关节的位置控制
│   │   ├── arm_motion.py              # 笛卡尔轨迹、连续 IK 与 FK/PhysX 诊断
│   │   ├── arm_kinematics.py          # URDF 一致的 FK 与数值 IK
│   │   ├── arm_trajectory.py          # 同步五次多项式笛卡尔轨迹
│   │   └── gripper_controller.py      # 单主关节、五 mimic 关节的夹爪控制
│   ├── world/
│   │   ├── scene_config.py            # Isaac Lab 场景、机器人和相机配置
│   │   ├── stage_setup.py             # USD 场景组合与 PhysX 参数设置
│   │   ├── platform_lock.py           # 飞行平台固定关节生命周期
│   │   ├── bulb_state.py              # 纯灯泡角度数学与状态机
│   │   ├── ceiling_bulb.py            # 灯泡 USD/PhysX 机构
│   │   └── camera_mount.py            # 深度相机安装位姿同步
│   ├── ros/
│   │   ├── bridge.py                  # ROS 消息与控制/状态对象之间的桥接
│   │   ├── task_interface.py          # 任务 JSON、物理线程队列与聚合状态
│   │   ├── task_client.py             # remove_bulb.py 使用的 ROS 2 客户端
│   │   ├── contract.py                # 话题、坐标系和发布配置
│   │   ├── bootstrap.py               # Isaac Sim ROS Python 环境引导
│   │   └── depth_camera_publisher.py  # RGB-D 与 CameraInfo 发布
│   ├── visualization/
│   │   ├── markers.py                 # TCP、灯泡角度与抓取环标记
│   │   └── rotors.py                  # 旋翼视觉旋转同步
│   └── __init__.py
├── bulb_removal_rl/                   # 固定平台拆灯 RL（Isaac Lab/RSL-RL）
├── bulb_removal_hover_rl/             # 自由悬停拆灯 RL（含内部飞控）
├── bulb_removal_il/                   # 固定平台拆灯 IL（LeRobot/ACT）
├── bulb_removal_hover_il/             # 自由悬停拆灯 IL（LeRobot/ACT）
└── README.md
```
