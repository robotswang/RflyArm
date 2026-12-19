# ROS 2 控制与反馈

话题方向以仿真器为准。标准场景的 [ROS 图基线](../tests/regression/standard_graph.json) 包含 19 个发布话题和 7 个订阅话题。悬停场景保留同名的 16 个发布话题和全部 7 个订阅话题，省略雷达点云及其两个 TF 话题。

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

## 相机与雷达

| 相机 | 话题前缀 | `frame_id` | 安装 |
|---|---|---|---|
| 手部相机 | `/hand_camera` | `hand_camera_optical_frame` | 随 `arm_link6` 运动，俯视夹爪 TCP 方向 |
| 头部相机 | `/head_camera` | `head_camera_optical_frame` | 固定于飞行平台，光轴朝平台中心 |

相机仅在有订阅者时传输图像。普通和固定场景使用 `BEST_EFFORT`，悬停使用 `RELIABLE`，图像队列深度为 1。关闭相机后仍可使用雷达。点云与最近一帧 TF 的时间戳可能有约 8 ms 偏差，按扫描时刻使用变换时请插值。

## 飞行平台

`/drone/velocity` 的线速度和角速度均在 `map` 下表达。线速度取自 `flight_base` 刚体质心，控制器内部使用机体系角速度。

速度控制通过现有飞控的速度环和旋翼动力学执行，不会持续强制写入物理速度。建议以 20–50 Hz 发布 `/drone/cmd_vel`；接收端超过 **0.5 秒**未收到有效速度指令时，会减速，并在停稳后锁定停止位置与朝向。超时按接收端的单调墙钟计时，与仿真速度、消息时间戳无关；`header.stamp` 可以为零。零速度指令采用同样的停止行为，持续发送零速度不会反复移动悬停目标。

输入的水平速度目标按向量范数限幅到 **2.5 m/s**，竖直速度目标限幅到 **±1.5 m/s**，偏航角速度目标限幅到 **±1.0 rad/s**。速度参考的水平变化率限制为 **2.2 m/s²**，竖直上升／下降变化率分别为 **4.5／3.5 m/s²**，偏航角速度变化率为 **1.5 rad/s²**；实际运动仍由物理动力学决定。NaN/Inf 和非 `map` 坐标系的指令会被拒绝，也不会刷新超时计时。

`velocity_control_mode` 默认为 `auto`。当 `angular.x` 或 `angular.y` 的绝对值超过 1e-6 时进入角速度优先模式，否则使用线速度优先模式。显式选择 `linear` 时拒绝超出该阈值的横滚和俯仰角速度。选择 `angular` 时优先跟踪三轴角速度和竖直速度，水平运动受姿态耦合影响。

最后被处理的有效位姿或速度指令决定控制模式：`/drone/cmd_pose` 切回位置控制，`/drone/cmd_vel` 切入速度控制。切换前应停止原有发布程序，避免两个指令流反复切换模式。平台锁定会清除速度控制状态，解锁后保持当前位置，不会恢复锁定前的速度指令。

## 指令队列与夹爪

控制指令均使用 `RELIABLE + VOLATILE + KEEP_LAST`。六个实时运动话题 `/drone/cmd_pose`、`/drone/cmd_vel`、`/arm/cmd_ee_pos`、`/arm/cmd_joint_vel`、`/joint_command`、`/gripper/cmd_position` 的队列深度各为 1。起飞与平台锁定属于任务事件，`/task/command` 深度为 10。

机械臂和夹爪可同时独立控制。通过 `/gripper/cmd_position` 控制夹爪时，`/joint_command` 中请只发送机械臂关节。原有 `/joint_command` 仍可单独指定 `gripper`，也可将机械臂和夹爪目标合并为一帧。请勿从两个接口同时发送夹爪目标。

同一话题只保留最新的未读运动目标。连续向 `/joint_command` 发送不同关节的局部目标时，后一条可能覆盖前一条。同一控制周期的关节目标应合并发送，分步动作应等待 `/joint_states` 反馈到位后再发送下一条。

完整控制示例见[手动拆灯时序](manual-sequence.md)。在独立 ROS 域运行[飞行检查](../tests/README.md)可以验证接收端超时后的刹停和位置保持。
