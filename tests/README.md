# 分阶段验证

在仓库根目录运行。测试和诊断命令均无需训练新模型。Python 测试需要系统 Python、Pytest、NumPy、PyYAML、PyTorch 和 ROS 2 Humble。涉及 Kit 的检查还需要可用的 NVIDIA GPU。

## P0 至 P2　基线、规格和启动

```bash
source /opt/ros/humble/setup.bash
python run.py doctor
python run.py test -q
python run.py test -q tests/unit tests/regression
node --test tests/agent/*.mjs
```

若用户安装的 NumPy 与系统 OpenCV 版本不兼容，激光建图测试可能跳过。可单独使用项目运行器的系统 Python 环境复测这两项，关闭用户包。

```bash
/usr/bin/python3 -Bs -m pytest -q tests/agent/test_laser_slam.py
```

系统 Python 不加载 Isaac Lab，会跳过需要它的场景和动力学测试。使用 Isaac Lab 3.1.0 的 Python 3.12 和 Isaac Sim 6.2.0 内置的 Humble 库运行全部测试，测试依赖装入临时目录。

```bash
(
    lab="${ISAACLAB_PATH:-$(dirname "$PWD")/IsaacLab}"
    sim="$lab/.venv/lib/python3.12/site-packages/isaacsim"
    ros="$sim/exts/isaacsim.ros2.core/humble"
    deps=$(mktemp -d)
    uv pip install --python "$lab/.venv/bin/python" --target "$deps" pytest==9.2.0
    export ISAACSIM_PATH="$sim" ROS_DISTRO=humble RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export PYTHONPATH="$deps:$ros/rclpy" LD_LIBRARY_PATH="$ros/lib" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    "$lab/.venv/bin/python" -m pytest -q
)
```

[接口快照](regression/ros_contract.json) 保存当前 rclpy 桥创建的消息类型、队列深度、可靠性、持久性、话题、坐标系和发布周期。测试借助真实消息类型和模拟的节点检查，测试过程不向外部图发布。

## P3 至 P4　场景和真实 ROS 2 控制

```bash
python run.py test -q tests/engine tests/regression
env -u DISPLAY -u WAYLAND_DISPLAY python3 tools/check_flight.py
```

飞行测试在仅限本机的 ROS 域 168 中自行启动无显示器、无雷达、无相机的模拟器。若此域已占用则退出。检查初始锁定、起飞、速度模式、指令超时制动与位置保持，并在退出时关闭自己的仿真进程。

使用两个终端检查普通场景。两个终端都在仓库根目录运行，使用独立的本地域，确保只有待测模拟器和探针。

```bash
# 终端一
export ROS_DOMAIN_ID=154 ROS_LOCALHOST_ONLY=1
env -u DISPLAY -u WAYLAND_DISPLAY python run.py sim --viz none
```

```bash
# 终端二
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=154 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 tools/probe_ros.py --seconds 16 --baseline tests/regression/standard_graph.json
```

[实测图快照](regression/standard_graph.json) 包含默认应用的 19 个发布端点和 7 个订阅端点，含原生 RTX 点云与 TF，不含 ROS 内建的日志和参数事件。探针检查真实端点及收到的帧名，列出仿真时间戳步长、同步数、点云到最近 TF 的偏差和实时率。相机或雷达关闭时、悬停采集场景下，省略 `--baseline` 使用对应配置测量。

## P5　任务与 IL

```bash
python run.py test -q tests/il bulb_removal_il/tests bulb_removal_hover_il/tests
```

以下两条命令分别在新仿真中做一次固定和悬停示教。先停止其他仿真，使用空闲的本地域。完成标记写入临时目录，不启动数据集写入服务。

```bash
export ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1
work=$(mktemp -d)
env -u DISPLAY -u WAYLAND_DISPLAY RFLYARM_ENABLE_CAMERAS=0 RFLYARM_ENABLE_LIDAR=0 \
  RFLYARM_IL_COMPLETION_MARKER="$work/fixed.json" \
  python3 bulb_removal_il/scripts/run_fixed_remove_once.py --viz none
env -u DISPLAY -u WAYLAND_DISPLAY RFLYARM_IL_COMPLETION_MARKER="$work/hover.json" \
  python3 bulb_removal_hover_il/scripts/run_hover_remove_once.py --viz none
```

核对 `success`、`final_rotation_deg` 和 `final_rotation_rad`。悬停入口在仿真就绪后有原有的 50 秒等待。已有数据集验证和模型部署参数见 [固定 IL](../bulb_removal_il/README.md) 和 [悬停 IL](../bulb_removal_hover_il/README.md)。

## P6 至 P7　RL 与性能

参照 [RL 验证](../learning/rl_common/README.md) 用相同种子、任务和步数运行两个版本的 `--trace`。对比动作、观测、总奖励、分项奖励、终止和截断标志，包含部分环境重置。该检查与长期 PPO 吞吐量测试分开。

同机比较 RTF 时保持相同场景、订阅者、渲染选项、GPU 负载和预热条件。RTF 为观测到的仿真时间跨度除以墙钟时间，不能用 ROS 消息条数直接代替。若下降超过 5%，重复采样并检查着色器编译、渲染耗时和订阅负载。
