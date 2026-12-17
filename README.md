[![Ubuntu 22.04](https://img.shields.io/badge/Ubuntu-22.04_LTS-brightgreen.svg)](https://releases.ubuntu.com/22.04/)
[![Isaac Sim 6.2.0](https://img.shields.io/badge/Isaac_Sim-6.2.0-brightgreen.svg)](https://developer.nvidia.com/isaac-sim)
[![Isaac Lab 3.1.0](https://img.shields.io/badge/Isaac_Lab-3.1.0-orange.svg)](https://isaac-sim.github.io/IsaacLab/release/3.1.0/)
[![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-blue.svg)](https://docs.ros.org/en/humble/)

# RflyArm

RflyArm 是基于 Isaac Sim 6.2.0 和 Isaac Lab 3.1.0 的六旋翼飞行机械臂室内仿真平台。

## 安装

按 [Isaac Lab 3.1.0 官方安装教程](https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/isaaclab/installation.html) 准备 `uv`，在同一目录安装 Isaac Lab、Isaac Sim 6.2.0 和本项目。

```bash
git clone -b release/3.1.0 https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout --detach f3d97ac395a80cede8267996b44c72df63ff5739
(cd IsaacLab && uv sync --frozen --python 3.12 --extra isaacsim --extra rsl-rl --extra video --extra wandb --no-dev)
uv pip install --python IsaacLab/.venv/bin/python numpy==2.3.1  # 同时满足 Isaac Sim 和 Numba
git clone https://github.com/robotswang/RflyArm.git
```

## 运行

**大模型模式**　在仓库根目录执行 `python run.py agent`，浏览器会打开 DeepSeek Flash 实验控制台。左侧显示实时仿真、状态、日志和测量结果，右侧可选「纯对话」或「实验助手」。直接控制时在对话中确认执行。点击「新建实验」可从空白项目开始，通过「项目对话」生成并审核多文件代码，开发视觉识别、激光 SLAM 和导航实验。发送项目对话会将已保存的项目源码和配置交给付费模型。仿真默认启用全部传感器。项目代码经确认后可访问网络和仿真控制接口，只运行可信项目。只想聊天时可用 `python run.py agent --no-sim`。配置、依赖和使用示例见 [实验控制台说明](docs/agent.md)。

仓库根目录使用 `python run.py` 统一启动。仿真和拆灯任务的脚本分别位于 [simulation](simulation/run_simulation.py) 和 [tasks/bulb_removal](tasks/bulb_removal/remove_bulb.py)。各命令在对应的 Python 环境中执行。

```bash
python run.py doctor
python run.py test -q
python run.py sim --viz none --no-cameras --no-lidar
python run.py sim --scenario fixed
python run.py sim --scenario hover
python run.py task remove-bulb --fixed-remove-once
```

学习任务通过 `--mode fixed` 或 `--mode hover` 选择平台。以下命令为独立示例，运行部署和回放前请替换模型路径。RL 命令在对应子项目目录下运行，沿用原日志目录和检查点查找方式。

```bash
python run.py il collect --mode fixed --episodes 10 --viz none
python run.py il deploy --mode hover --checkpoint /path/to/checkpoints/100000
python run.py rl train --mode fixed --num_envs 128 --viz none
python run.py rl play --mode hover --num_envs 1 --viz kit --checkpoint /path/to/model_300.pt
```

在没有可用图形会话的主机上，使用 `env -u DISPLAY -u WAYLAND_DISPLAY python run.py sim --viz none`。
普通和固定场景可使用 `--config /path/to/profile.yaml`，配置示例见 [默认配置](config/simulation/default.yaml)。命令行关闭选项优先于环境变量，环境变量优先于配置文件。悬停采集固定启用双相机，保持独立的传感器调度。


```bash
# 启动仿真
cd ~/RflyArm
python run.py sim

# 较轻的图形速度检验：保留房间、飞控与 ROS 2，关闭 RGB-D 相机
python run.py sim --viz kit --no-cameras

# 查看仿真时钟、无人机状态、关节状态等
ros2 topic echo /clock
ros2 topic echo /drone/pose
# 查看飞行平台实际线速度与角速度
ros2 topic echo /drone/velocity
ros2 topic echo /joint_states
ros2 topic echo /arm/ee_pos
ros2 topic echo /task/states

# 查看 RGB-D 图像
ros2 run rqt_image_view rqt_image_view

# 单独控制夹爪，归一化到 [-1, 1]，-1 为关闭，+1 为打开
ros2 topic pub --once --qos-depth 1 /gripper/cmd_position std_msgs/msg/Float64 \
  "{data: 1.0}"

# 发送机械臂五个关节的角度目标
ros2 topic pub --once --qos-depth 1 /joint_command sensor_msgs/msg/JointState \
  "{name: [arm_joint1, arm_joint2, arm_joint3, arm_joint5, arm_joint6], position: [0.0, 0.0, 0.0, 0.0, 0.0]}"

# 也可在同一帧发送机械臂和夹爪的完整目标（ACT 联合控制）
ros2 topic pub --once --qos-depth 1 /joint_command sensor_msgs/msg/JointState \
  "{name: [arm_joint1, arm_joint2, arm_joint3, arm_joint5, arm_joint6, gripper], position: [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}"

# 发送机械臂末端位姿目标，[x, y, z, pitch, roll]，笛卡尔空间平滑
ros2 topic pub --once --qos-depth 1 /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray \
  "{data: [0.0, 0.46, 0.42, 0.06, 0.0]}"

# 平台起飞指令
ros2 topic pub --once --qos-depth 10 /task/command std_msgs/msg/String \
  "{data: '{\"action\":\"takeoff\"}'}"

# 发送 map 坐标系下的飞行平台位姿目标
ros2 topic pub --once --qos-depth 1 /drone/cmd_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: map}, pose: {position: {x: 0.0, y: 0.0, z: 1.0}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

# 持续发送速度指令：沿 map 的 +X 方向以 0.5 m/s 飞行（先起飞并解除锁定）
ros2 topic pub -r 20 --qos-depth 1 /drone/cmd_vel geometry_msgs/msg/TwistStamped \
  "{header: {frame_id: map}, twist: {linear: {x: 0.5, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}}"

# 先 Ctrl+C 停止上述持续发布，再发送零速度，减速后保持停止位置
ros2 topic pub --once --qos-depth 1 /drone/cmd_vel geometry_msgs/msg/TwistStamped \
  "{header: {frame_id: map}, twist: {linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}}"

# 锁定飞行平台指令
ros2 topic pub --once --qos-depth 10 /task/command std_msgs/msg/String \
  "{data: '{\"action\":\"platform_lock\",\"enabled\":true}'}"
```

以下为拆灯演示脚本，运行后会自行启动仿真、执行旋拧拆灯任务：

```bash
# 完整流程：起飞、接触天花板、锁定、拆灯、解锁并降落
python run.py task remove-bulb

# 固定待机：平台直接锁定于天花板，不发送机械臂/夹爪控制指令
python run.py task remove-bulb --fixed

# 固定平台拆灯：平台直接锁定于天花板，执行五次预设旋拧
python run.py task remove-bulb --fixed-remove

# 固定平台单次旋拧：使用相同固定初态，但只执行一次预设旋拧
python run.py task remove-bulb --fixed-remove-once
```

### 通过 Tailscale 远程访问（可选）

服务器和客户端加入同一 Tailscale 网络后，在服务器运行 `tailscale ip -4` 查询虚拟 IP。在客户端运行 `ssh 用户名@虚拟IP`，用原有密钥或密码登录。无需映射公网端口，局域网原地址仍可用。

如需使用实验控制台，登录时一并转发本地端口。

```bash
ssh -L 127.0.0.1:8765:127.0.0.1:8765 用户名@虚拟IP
```

在该 SSH 会话中进入项目根目录，运行 `python run.py agent --no-browser`，再用客户端浏览器打开终端打印的完整链接。链接含会话令牌，请勿分享。

## ROS 2 控制

| 模块 | 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|---|
| 飞行平台 | 输入 | `/drone/cmd_pose` | `geometry_msgs/msg/PoseStamped` | 已起飞后接受；`map` 下的飞行目标位姿 |
| 飞行平台 | 输入 | `/drone/cmd_vel` | `geometry_msgs/msg/TwistStamped` | 已起飞且平台未锁定时接受；`header.frame_id` 必须为 `map`；`linear.xyz` 为世界系期望线速度（m/s），`angular.z` 为期望偏航角速度（rad/s），默认 `auto` 模式按 `angular.x/y` 选择控制优先级 |
| 飞行平台 | 输出 | `/drone/pose` | `geometry_msgs/msg/PoseStamped` | `map` 下的位置与四元数姿态（50 Hz） |
| 飞行平台 | 输出 | `/drone/velocity` | `geometry_msgs/msg/TwistStamped` | PhysX 实测线速度（m/s）与角速度（rad/s），与位姿反馈使用相同仿真时间戳（50 Hz）；坐标系说明见下 |
| 夹爪 | 输入 | `/gripper/cmd_position` | `std_msgs/msg/Float64` | `data` 为归一化开度 `[-1, 1]`，`-1` 关闭、`+1` 打开，也可指定中间值 |
| 机械臂与夹爪 | 输入 | `/joint_command` | `sensor_msgs/msg/JointState` | `name` 可指定 `arm_joint1`、`arm_joint2`、`arm_joint3`、`arm_joint5`、`arm_joint6` 和 `gripper` 的任意非空子集。`position` 按相同顺序给出关节角（rad）或夹爪归一化开度 `[-1, 1]`，开度在仿真内部映射到主关节 `[-π/6, +π/6]` rad。`arm_joint4` 为被动腱索关节，不可命令 |
| 机械臂与夹爪 | 输出 | `/joint_states` | `sensor_msgs/msg/JointState` | 五个主动关节的位置（rad），以及 `gripper.position` 归一化反馈（`[-1,+1]`，50 Hz）；夹爪 `velocity` 仍为 rad/s，`effort` 仍为 N·m |
| 机械臂与夹爪 | 输入 | `/arm/cmd_ee_pos` | `std_msgs/msg/Float64MultiArray` | `flight_base`/FLU 下的夹爪 TCP 目标：`[x_m, y_m, z_m, pitch_rad, roll_rad]`；TCP 为 `arm_link6` 局部 +Z 方向固定偏移 0.16 m，夹爪不包含在此命令中 |
| 机械臂与夹爪 | 输出 | `/arm/ee_pos` | `std_msgs/msg/Float64MultiArray` | PhysX 实测夹爪 TCP 反馈：`[x_m, y_m, z_m, pitch_rad, roll_rad]`（50 Hz）；运行时持续与模型 FK 交叉校验 |
| 机械臂 | 输入 | `/arm/cmd_joint_vel` | `sensor_msgs/msg/JointState` | 五个主动关节名称与速度（rad/s），position 与 effort 留空 |
| 机械臂 | 输出 | `/arm/joint_velocity` | `sensor_msgs/msg/JointState` | 实测关节速度，与关节状态同时间戳 |
| 机械臂 | 输出 | `/arm/ee_pos_world` | `std_msgs/msg/Float64MultiArray` | 世界系 TCP 位姿 |
| 激光雷达 | 输出 | `/lidar/points` | `sensor_msgs/msg/PointCloud2` | `lidar_link`，10 Hz |
| 坐标变换 | 输出 | `/tf`、`/tf_static` | `tf2_msgs/msg/TFMessage` | `map → flight_base → lidar_link`，随雷达启用 |
| 拆灯任务 | 输入 | `/task/command` | `std_msgs/msg/String` | JSON 命令；仅支持 `takeoff` 和 `platform_lock` |
| 拆灯任务 | 输出 | `/task/states` | `std_msgs/msg/String` | 聚合 JSON 状态：`takeoff_enabled`、`platform_locked`、`bulb_state`、`progress_deg`、`flight_control_mode`、`velocity_control_mode`、`angular_limit_latched`、`angular_limit_reason`（50 Hz） |
| 仿真时钟 | 输出 | `/clock` | `rosgraph_msgs/msg/Clock` | 由物理步长推进的 ROS 仿真时间，每个物理步发布一次（250 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/color/image_raw` | `sensor_msgs/msg/Image` | RGB 图像，`rgb8`、640×480（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/color/camera_info` | `sensor_msgs/msg/CameraInfo` | RGB 相机内参与光学坐标系信息（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/depth/image_raw` | `sensor_msgs/msg/Image` | 到成像平面的深度图，`32FC1`、640×480（50 Hz） |
| RGB-D 相机 | 输出 | `<prefix>/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | 深度相机内参与光学坐标系信息（50 Hz） |

`/drone/velocity` 的 `header.frame_id` 为 `map`，`twist.linear` 和 `twist.angular` 均在 `map` 世界坐标系下表达：前者为 `flight_base` 刚体质心的实测线速度，后者为实测角速度。控制器内部仍使用机体系角速度；悬停 IL 观测会根据同时间戳的姿态将 ROS 世界系角速度转回机体系，保持原有学习状态定义，也兼容旧版 `flight_base` 标记的混合坐标系反馈。

速度控制通过现有飞控的速度环和旋翼动力学执行，不会持续强制写入物理速度。建议以 20–50 Hz 发布 `/drone/cmd_vel`；接收端超过 **0.5 秒**未收到有效速度指令时，会减速，并在停稳后锁定停止位置与朝向。超时按接收端的单调墙钟计时，与仿真速度、消息时间戳无关；`header.stamp` 可以为零。零速度指令采用同样的停止行为，持续发送零速度不会反复移动悬停目标。

输入的水平速度目标按向量范数限幅到 **2.5 m/s**，竖直速度目标限幅到 **±1.5 m/s**，偏航角速度目标限幅到 **±1.0 rad/s**。速度参考的水平变化率限制为 **2.2 m/s²**，竖直上升／下降变化率分别为 **4.5／3.5 m/s²**，偏航角速度变化率为 **1.5 rad/s²**；实际运动仍由物理动力学决定。NaN/Inf 和非 `map` 坐标系的指令会被拒绝，也不会刷新超时计时。

`velocity_control_mode` 默认为 `auto`。当 `angular.x` 或 `angular.y` 的绝对值超过 1e-6 时进入角速度优先模式，否则使用线速度优先模式。显式选择 `linear` 时拒绝超出该阈值的横滚和俯仰角速度。选择 `angular` 时优先跟踪三轴角速度和竖直速度，水平运动受姿态耦合影响。

最后被处理的有效位姿或速度指令决定控制模式：`/drone/cmd_pose` 切回位置控制，`/drone/cmd_vel` 切入速度控制。切换前应停止原有发布程序，避免两个指令流反复切换模式。平台锁定会清除速度控制状态，解锁后保持当前位置，不会恢复锁定前的速度指令。

仿真提供两路 RGB-D 相机，上表中的 `<prefix>` 取以下两个值之一：

| 相机 | 话题前缀 | `frame_id` | 安装 |
|---|---|---|---|
| 手部相机 | `/hand_camera` | `hand_camera_optical_frame` | 随 `arm_link6` 运动，俯视夹爪 TCP 方向 |
| 头部相机 | `/head_camera` | `head_camera_optical_frame` | 固定于飞行平台，光轴朝平台中心 |

相机话题按需发布，无订阅者时跳过 GPU 到 CPU 的图像传输。普通仿真、固定平台、悬停采集和悬停推理均使用 `KEEP_LAST(1)` 收发状态和传感器数据，包含时钟、TF、激光点云、双路 RGB-D 图像和相机内参。普通和固定平台相机使用 BEST_EFFORT，悬停相机使用 RELIABLE。悬停采集要求五路消息时间戳一致，连续帧的仿真时间间隔为 20 ms。

控制指令均使用 `RELIABLE + VOLATILE + KEEP_LAST`。六个实时运动话题 `/drone/cmd_pose`、`/drone/cmd_vel`、`/arm/cmd_ee_pos`、`/arm/cmd_joint_vel`、`/joint_command`、`/gripper/cmd_position` 的队列深度各为 1。起飞与平台锁定属于任务事件，`/task/command` 深度为 10。

机械臂和夹爪可同时独立控制。通过 `/gripper/cmd_position` 控制夹爪时，`/joint_command` 中请只发送机械臂关节。原有 `/joint_command` 仍可单独指定 `gripper`，也支持 ACT 将机械臂和夹爪目标合并为一帧。请勿从两个接口同时发送夹爪目标。

同一话题只保留最新的未读运动目标。连续向 `/joint_command` 发送不同关节的局部目标时，后一条可能覆盖前一条。同一控制周期的关节目标应合并发送，分步动作应等待 `/joint_states` 反馈到位后再发送下一条。

速度控制的实资产 ROS 2 闭环测试与复现命令见 [tests/README.md](tests/README.md)。

### 手动速度控制：单次命令环境

`export` 只影响当前 shell 及其后续子进程，关闭终端后不会保留；写入 `.bashrc`、`.profile` 等启动文件才会持久生效。以下操作无需修改这些文件：仿真使用 `env` 为一次启动指定变量，ROS 命令使用 `( ... )` 子 shell，环境清理和 ROS setup 均不会改变原终端的环境。所有命令均在运行仿真的主机上执行。

**终端一：启动图形仿真（默认开启 RGB-D 相机）。** 将两个绝对路径替换为主机实际路径。`RFLYARM_DIR` 无需设置，入口会根据自身位置定位资产。无需添加 `--cameras` 参数；下方命令默认启用相机。资源有限时，支持该选项的版本可额外添加 `--no-cameras`。

```bash
env ISAACLAB_PATH="/实际路径/IsaacLab" \
    ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1 \
    /usr/bin/python3 "/实际路径/RflyArm/run.py" sim --viz kit
```

等待房间和平台出现，并确认日志输出 `Rflyarm ROS ready`。ROS 2 会自动发现同域内的话题，不需要手动连接 Action Graph。平台初始锁定，尚未起飞。

**终端二：检查连接并持续接收速度反馈。** 完整复制括号内外的命令；此终端保持显示反馈。

```bash
(
    unset PYTHONPATH LD_LIBRARY_PATH
    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    ros2 topic info /drone/cmd_vel --no-daemon
    ros2 topic info /drone/velocity --no-daemon
    ros2 topic echo /drone/velocity
)
```

`/drone/cmd_vel` 应有一个仿真订阅者，`/drone/velocity` 应有一个仿真发布者。未起飞时反馈接近零是正常的。反馈的 `linear.xyz` 为世界系线速度（m/s），`angular.xyz` 为世界系角速度（rad/s），`frame_id` 为 `map`。如果仅验证反馈，到此即可，不必执行下列运动命令。

**终端三：发送起飞指令。** 等待平台升至约 1 m 并稳定后，再执行下一条速度指令。

```bash
(
    unset PYTHONPATH LD_LIBRARY_PATH
    source /opt/ros/humble/setup.bash
    ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
        ros2 topic pub --once --qos-depth 10 /task/command std_msgs/msg/String \
        "{data: '{\"action\":\"takeoff\"}'}"
)
```

**终端三：持续发布速度指令。** 下面以 20 Hz 命令平台沿 `map` 的 +X 方向以 0.2 m/s 飞行，反馈终端的 `linear.x` 应逐渐接近 0.2。调整 `linear.x/y/z` 可控制三轴线速度；`angular.z` 可控制偏航角速度，`angular.x/y` 保持零。

```bash
(
    unset PYTHONPATH LD_LIBRARY_PATH
    source /opt/ros/humble/setup.bash
    ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
        ros2 topic pub -r 20 --qos-depth 1 /drone/cmd_vel geometry_msgs/msg/TwistStamped \
        "{header: {frame_id: map}, twist: {linear: {x: 0.2, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}}"
)
```

**停止移动。** 在速度发布终端按 Ctrl+C，停止发布超过 0.5 秒后会开始减速，停稳后悬停。也可先停止持续发布，再发送一次零速度：

```bash
(
    unset PYTHONPATH LD_LIBRARY_PATH
    source /opt/ros/humble/setup.bash
    ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
        ros2 topic pub --once --qos-depth 1 /drone/cmd_vel geometry_msgs/msg/TwistStamped \
        "{header: {frame_id: map}, twist: {linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}}"
)
```

结束检验时，在反馈终端按 Ctrl+C，在仿真启动终端按 Ctrl+C 或关闭图形窗口。不要并行启动多个仿真实例，也不要从多个来源持续控制同一执行器。

## 项目架构

| 目录 | 职责 |
|---|---|
| [rflyarm/core](rflyarm/core)、[config](rflyarm/config) | 资产定位、机器人规格、物理时钟、坐标变换与配置校验 |
| [rflyarm/launch](rflyarm/launch) | 命令分发、环境隔离、Kit 与子进程生命周期 |
| [simulation/engine](simulation/engine) | 场景初始化、控制器装配、物理主循环和资源清理 |
| [simulation/robot](simulation/robot) | 飞控、旋翼动力学、机械臂关节与笛卡尔控制、夹爪 |
| [simulation/ros](simulation/ros) | 话题契约、指令适配、状态发布、TF 和任务客户端 |
| [simulation/world](simulation/world)、[sensors](simulation/sensors)、[visualization](simulation/visualization) | 场景、物理机构、相机、雷达和显示 |
| [tasks/bulb_removal](tasks/bulb_removal) | 拆灯流程、到位判据与旋转指标 |
| [learning/il_common](learning/il_common) | 帧同步、进程通信、模型校验和 ACT 推理 |
| [learning/rl_common](learning/rl_common/README.md) | 并行训练入口、资产、奖励函数和轨迹检查 |

[固定 IL](bulb_removal_il/README.md)、[悬停 IL](bulb_removal_hover_il/README.md)、[固定 RL](bulb_removal_rl/README.md)、[悬停 RL](bulb_removal_hover_rl/README.md) 保留各自的数据、模型路径和启动脚本。详见 [架构与兼容约定](docs/architecture.md)、[验证流程](tests/README.md)、[重构验证结果](docs/validation.md) 和 [手动拆灯时序](docs/manual-sequence.md)。
