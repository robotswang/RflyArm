# Windows 环境与场景选项

## 已有环境

在项目根目录的 PowerShell 中运行以下命令。

```powershell
.\run.cmd sim
```

[run.cmd](../run.cmd) 直接用 `..\IsaacLab\.venv\Scripts\python.exe` 启动 [run.py](../run.py)。仿真进程自动加载 Isaac Sim 内置的 ROS 2 Jazzy 和 Fast DDS。无需激活虚拟环境、修改 `Path` 或加载系统 ROS 2。首次启动前请阅读并接受 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。

## 选择场景

- `sim` 从地面锁定状态开始。收到 `/task/command` 的 `takeoff` 动作后接受飞行控制。
- `sim --scenario fixed` 在天花板下固定平台。标准与固定场景支持 `--no-cameras`、`--no-lidar` 和 `--config`，示例见[默认配置](../config/simulation/default.yaml)。
- `sim --scenario hover` 以机载控制器保持悬停，默认位置为 `(0.06, -0.2, 7.701665)` 米。始终使用两台 RGB-D 相机，关闭雷达。`--platform-offset-m DX DY` 支持 X 偏移 ±0.005 米、Y 偏移 −0.010 至 0 米。`--arm-speed-rad-s` 支持 1、0.5 和 0.3。
- `--no-ros` 可用于上述场景的离线检查，会关闭 ROS 桥和依赖该桥的雷达。此时标准与固定场景保持锁定，悬停场景继续内部控制。
- `--viz none` 用于 SSH 无界面会话。默认显示 Kit 窗口。第一次运行可能需要额外时间编译着色器和内核。

## 脚本拆灯

任务会启动自己的仿真器。请在无其他控制器的独立 ROS 域运行，每次只选择一种模式。

| 命令 | 行为 |
|---|---|
| `.\run.cmd task remove-bulb` | 起飞、锁定平台、旋拧五次、确认灯泡解锁，解除平台锁定并回到 1 米高度 |
| `.\run.cmd task remove-bulb --fixed` | 仅在固定位置待机 |
| `.\run.cmd task remove-bulb --fixed-remove` | 固定平台旋拧五次 |
| `.\run.cmd task remove-bulb --fixed-remove-once` | 固定平台旋拧一次 |

任务也接受 `--viz none`。要在启动任务时关闭双相机与雷达，可在专用 PowerShell 窗口执行以下命令。关闭窗口后环境变量不再生效。

```powershell
$env:RFLYARM_ENABLE_CAMERAS = "0"
$env:RFLYARM_ENABLE_LIDAR = "0"
.\run.cmd task remove-bulb --viz none
```

## ROS 2 联调

同一 ROS 域内使用相同的 `ROS_DOMAIN_ID`。跨机时应允许 DDS 发现和数据传输，并核对双方消息类型和 QoS。运行命令和验收基线见[测试说明](../tests/README.md)。

默认雷达未模拟运动畸变。需要考虑扫描期间的运动时，可在启动前设置 `$env:RFLYARM_LIDAR_MOTION_BVH="1"`，这会增加渲染开销。

## 在新机器准备环境

先安装 Git、uv、[Microsoft Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)和适用的 NVIDIA 驱动。建议使用较短的目录，例如将 RflyArm 与 IsaacLab 并排放在 `C:\dev`。在该父目录下执行下列命令。已配置好的环境无需重复同步。

```powershell
git clone -b release/3.1.0 https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout --detach f3d97ac395a80cede8267996b44c72df63ff5739
Set-Location IsaacLab
uv sync --frozen --python 3.12 --extra isaacsim --no-dev
uv pip install --python .venv\Scripts\python.exe numpy==2.3.1 pytest
Set-Location ..\RflyArm
.\run.cmd doctor
```

若目录不同，请将 `$env:ISAACLAB_PATH` 指向包含 `.venv`、`apps` 和 `source` 的 IsaacLab 根目录。仅当 Sim 安装在其他目录时设置 `$env:ISAACSIM_PATH`，其下应有 `exts\isaacsim.ros2.core\jazzy`。无须设置系统级 PYTHONPATH。

Isaac Lab 的 `pyproject.toml` 对 Isaac Sim 的部分版本约束有显式覆盖，因此 `uv pip check` 会报告版本差异。此环境没有额外安装 Open3D 的 ipywidgets 或 isaacsim-robot 声明的 onnxruntime-gpu。仿真验收未覆盖这两个组件。再次执行 `uv sync` 后需重新安装上面指定的 NumPy 和 pytest。
