# 手动 ROS 2 拆灯时序

自动演示见 [拆灯流程](../tasks/bulb_removal/demo.py)，到位判定见 [状态检查](../tasks/bulb_removal/conditions.py)。

在 Windows PowerShell 中执行 `.\run.cmd sim`。以下控制命令使用 Bash 引号，需在已配置 `ros2` 命令及 `jq` 的外部终端执行。确保两个终端使用相同的独立 ROS 域，仅连接目标仿真器。满足当前步骤的条件后再继续。

```text
ArmReady 的四项条件如下，必须同时连续满足 0.20 s：
  1. TCP 三维位置误差模 < 0.010 m；
  2. pitch、roll 最大包角误差 < 0.03 rad；
  3. TCP 三维线速度模 < 0.002 m/s；
  4. pitch、roll 姿态速度模 < 0.02 rad/s。
连续计时使用 /clock；任意一帧不满足全部条件即清零重计。

控制指令采用 RELIABLE + VOLATILE + KEEP_LAST。
实时运动话题的队列深度为 1，任务事件 /task/command 的深度为 10。

独立控制夹爪使用 /gripper/cmd_position（std_msgs/msg/Float64）。
data、/joint_command 和 /joint_states 中的夹爪位置统一使用归一化值 [-1, +1]。
-1 为关闭，+1 为打开，0 及其他中间值均可直接命令。
仿真内部仍将其映射为物理主关节角度 [-pi/6, +pi/6] rad。
夹爪 velocity 和 effort 仍分别使用 rad/s 和 N*m。

机械臂与夹爪可通过各自话题同时控制。若使用 /joint_command 发送 gripper，
请勿同时向 /gripper/cmd_position 发布。连续发送到 /joint_command 的局部目标
可能相互覆盖，同一周期请合并发送，分步执行请等待反馈到位。

1. 起飞；/task/states 中 takeoff_enabled=true，且 /drone/pose 中 z >= 0.90 m 后继续：
  ros2 topic pub --once --qos-depth 10 /task/command std_msgs/msg/String "{data: '{\"action\":\"takeoff\"}'}"

2. 飞行平台预接触；三维位置误差模 < 0.01 m，三维速度模 < 0.01 m/s 后继续：
  ros2 topic pub --once --qos-depth 1 /drone/cmd_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 0.06, y: -0.2, z: 7.74}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

3. 飞行平台接触天花板；三维速度模 < 0.01 m/s，且 z >= 7.751 m，全部连续保持 0.20 s 后继续：
  ros2 topic pub --once --qos-depth 1 /drone/cmd_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 0.06, y: -0.2, z: 7.8}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

4. 锁定飞行平台；/task/states 中 platform_locked=true 后继续：
  ros2 topic pub --once --qos-depth 10 /task/command std_msgs/msg/String "{data: '{\"action\":\"platform_lock\",\"enabled\":true}'}"

5. 机械臂预抓取位置；ArmReady 后继续：
  ros2 topic pub --once --qos-depth 1 /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.55, 1.57, 1.57]}"

6. 机械臂抓取过渡位置；ArmReady 后继续：
  ros2 topic pub --once --qos-depth 1 /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.563, 1.57, 1.57]}"

7. 以下四条命令按顺序循环 5 次：

  7.1 打开夹爪；gripper.position 接近 +1（物理角度误差 < 0.05 rad），且角速度绝对值 < 0.01 rad/s，全部连续满足 0.20 s 后继续：
  ros2 topic pub --once --qos-depth 1 /gripper/cmd_position std_msgs/msg/Float64 "{data: 1.0}"

  7.2 旋转起点；ArmReady 后继续：
  ros2 topic pub --once --qos-depth 1 /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.563, 0.95, 1.57]}"

  7.3 关闭夹爪；gripper.position <= -0.763944（对应物理角度 <= -0.40 rad）或力矩绝对值 >= 3.6 N*m，且角速度绝对值 < 0.02 rad/s，全部连续满足 0.30 s 后继续：
  ros2 topic pub --once --qos-depth 1 /gripper/cmd_position std_msgs/msg/Float64 "{data: -1.0}"

  7.4 旋转终点；ArmReady 后继续：
  ros2 topic pub --once --qos-depth 1 /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.563, 1.57, 1.57]}"

8. 五次循环完成后监控灯泡的物理状态：
  ros2 topic echo /task/states --field data | jq -Rr 'fromjson? | .bulb_state'
  等待 JSON 中的 bulb_state 变为 "UNLOCKED"。

9. 解锁飞行平台；/task/states 中 platform_locked=false 后继续：
  ros2 topic pub --once --qos-depth 10 /task/command std_msgs/msg/String "{data: '{\"action\":\"platform_lock\",\"enabled\":false}'}"

10. 降落至 (0, 0, 1.0) m：
  ros2 topic pub --once --qos-depth 1 /drone/cmd_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 0.0, y: 0.0, z: 1.0}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"
```
