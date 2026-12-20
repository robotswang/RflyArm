# 第 9 章　人类示教数据的采集与解析

在 Windows 或 Ubuntu 终端进入 RflyArm 根目录。Ubuntu 上如只有 python3，请将 python 替换为 python3。两条命令自动选择 Isaac Lab 的 Python 环境。实验 1 默认打开 Isaac Sim 三维窗口，通过 ROS 2 控制机械臂和夹爪，实验 2 直接分析仿真记录。两者都会生成独立的 `outputs/report.html` 并打开。使用 SSH 时在对应命令末尾添加 `--headless`。

## 实验 1　示教数据的采集与阶段解析

```sh
python experiments/ch09/exp01_demonstrations/run.py
```

默认用脚本执行两条停顿节奏不同的锚定示范，记录来源为 `isaac_script`。脚本示范用于验证采集与解析流程，不能据此评价人的操作能力。若希望使用已在运行的专用标准场景，可在命令末尾添加 `--attach`，这会重置该场景。

- 通过 `/arm/cmd_ee_pos`、`/gripper/cmd_position` 控制靠近、夹持和旋拧。根据 `/arm/ee_pos` 判断对准与工作高度，读取 `/contact/states` 中夹爪与灯泡间的法向力。末三帧均不低于 15 N 才允许旋拧，超过 250 N 则释放并停止。
- 标准场景中的灯泡初始已锁紧。先旋松，再回拧。以 `/task/states` 的旋合角减去此前最小旋合角，得到回拧角。回拧达到 25° 且仍满足接触条件时，标记教学中的“旋紧”节点。最终是否锁紧还需看 `summary.csv` 中的 `final_state` 是否为 `LOCKED`。本实验只演示这段操作。
- 若要真人示教，在命令末尾追加 `--record 2`，在 Windows 或 Ubuntu 的前台交互式终端中按提示分段遥控。按键无需回车，等待输入时不回显。A 对准，W 靠近并预转腕，C 夹持，L 旋松，T 回拧。空格使当前操作延时 0.3 秒仿真时间，Esc 取消。等待按键时不推进物理时间，记录不能用于估算人的反应时长。该模式需图形桌面，不能重定向标准输入或与 `--headless` 同用。真人数据的来源为 `isaac_keyboard`，独立保存在 `outputs/human_时间戳/`。

在 `raw.csv` 中核对仿真轮次、步号、指令、实测 TCP 位置、接触力及旋合角。`entities.csv` 说明实体及坐标系。`phases.csv` 根据实际状态进行阶段划分。`keyframes.csv` 仅保留起点、持续对准开始、首次有效接触、旋紧达标和结束。对照 `summary.csv` 与 `stages.png`，观察关键帧插值对停顿与短时力峰的影响。

## 实验 2　示教数据的对齐与质量筛选

```sh
python experiments/ch09/exp02_alignment/run.py
```

优先读取本章实验 1 的 `outputs/raw.csv`。若没有两条合格来源的脚本示范，则读取 `common/demonstrations.csv` 中随附的两条实测示范。该样本取自实验 1 的默认运行，保留分析需要的前 13 列。默认仅在内存副本中轮流注入像素跳变、时间偏移或角速度越界，便于检查过滤逻辑。两条轨迹分别演示前两种故障。

如需分析无故障注入的原始示范，在命令末尾追加 `--input experiments/ch09/exp01_demonstrations/outputs/raw.csv`，或指定真人批次的 `raw.csv`。至少需要两条完整轨迹。自定义时请保持两个 `config.yaml` 的坐标含义、相机参数及判定门限一致。

- `x_mm` 为机体系 TCP 的 Y 向位置相对目标的横向偏差，`gap_mm` 为目标高度减去 TCP 高度。`vx_mm_s`、`vz_mm_s`、`omega_deg_s` 是横向位置、高度和旋合角的差分速率。力为接触法向力之和。相机列来自基于实测偏差的有噪声侧视投影和模拟时钟，不含相机原图。
- `samples.csv` 逐帧检查重投影残差、时钟偏差、速度、角速度和接触力。`segments.csv` 记录连续合格段和拒绝原因。`accepted.csv` 只保留合格段。后续切窗不得跨越 `demo` 或 `segment` 的边界。
- `aligned.csv` 将起点、对准、接触和旋紧映射到相位 0、1、2、3。插值端点若含拒绝帧，则标注 `valid=0`。只在两种方法的共同有效网格点上比较角度离散程度。
- `summary.csv` 按整条示范划分训练与留出集合，每隔 3 条留出 1 条，默认两条时留出最后一条。这能避免相邻窗口跨集合泄漏。对准、接触是执行约束，停顿与操作节奏可变。

每个实验的 `outputs/` 均由本实验的 `.gitignore` 忽略。脚本示范和实验 2 会更新当前输出，需比较不同批次时请先另存。
