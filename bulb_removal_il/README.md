# RflyArm Bulb Removal IL

> 环境准备：请先按照 [LeRobot v0.6.1 官方安装文档](https://huggingface.co/docs/lerobot/v0.6.1/installation)
> 完成 LeRobot 的安装与环境配置，再执行本文中的数据采集、校验、可视化、训练和部署流程。

## 简介

本目录用于采集 RflyArm 单次灯泡拆卸的 LeRobot v3 模仿学习数据，并提供数据校验、可视化和使用本地数据训练 ACT 策略的命令。

- 采集默认启用位置泛化：每个全局 episode 确定性采样平台偏移 `dx=[-5,+5] mm`、`dy=[-10,0] mm`。
- 平台移动后，机械臂 TCP 目标进行反向补偿，使灯泡在世界坐标系中的接近和旋转轨迹保持不变。
- 每帧按相同仿真时间戳记录五个机械臂关节、夹爪状态和动作，以及头部、手部两路 RGB 图像。
- 只有动作完整结束且灯泡旋转超过 `30°` 的 episode 才会写入数据集。

## 采集

```bash
# 打开 Kit 窗口
python3 bulb_removal_il/scripts/record_fixed_dataset.py --episodes 10

# 无窗口采集
python3 bulb_removal_il/scripts/record_fixed_dataset.py --episodes 10 --viz none

# 指定数据集名
python3 bulb_removal_il/scripts/record_fixed_dataset.py \
  --episodes 10 --dataset-name rflyarm_bulb_remove_once

# 只运行一次动作，不写数据集
python3 bulb_removal_il/scripts/run_fixed_remove_once.py
```

`--dataset-name` 默认 `rflyarm_bulb_remove_once`。
续采按目标总数计算：`--episodes 10` 表示"该数据集共要 10 条"，已提交的条数从 `meta/info.json` 读取，只补齐差额。

## 校验和可视化

```bash
conda run -n lerobot python3 bulb_removal_il/scripts/validate_dataset.py \
  --root "$HOME/RflyArm/bulb_removal_il/data/lerobot/rflyarm_bulb_remove_once" \
  --repo-id local/rflyarm_bulb_remove_once

conda run -n lerobot lerobot-dataset-viz \
  --repo-id local/rflyarm_bulb_remove_once \
  --root "$HOME/RflyArm/bulb_removal_il/data/lerobot/rflyarm_bulb_remove_once" \
  --episode-index 0
```

## 使用本地数据训练 ACT

```bash
conda run -n lerobot lerobot-train \
  --dataset.repo_id=local/rflyarm_bulb_remove_once \
  --dataset.root="$HOME/RflyArm/bulb_removal_il/data/lerobot/rflyarm_bulb_remove_once" \
  --policy.type=act \
  --policy.push_to_hub=false \
  --output_dir="$HOME/RflyArm/bulb_removal_il/outputs/train/act_bulb_remove_once" \
  --wandb.enable=true \
  --wandb.project=bulb-removal-once \
  --wandb.mode=online \
  --save_checkpoint_to_hub=false \
  --wandb.disable_artifact=true
```

训练步数使用 LeRobot 默认的 100k。该命令只将训练指标上传到 Weights & Biases。

本项目数据采集/控制频率为 50 Hz。ACT 会从 LeRobot 元数据自动读取两路图像、6 维 state/action；默认 `chunk_size=100`、`n_action_steps=100`，所以在本项目的 50 Hz 时间尺度下，一个动作 chunk 覆盖约 2 秒。

## 在固定平台仿真中部署 ACT

部署使用两个终端。终端 1 由现有入口启动固定平台仿真；终端 2 的启动器内部管理两个子进程：Conda/Python 3.12 的 ACT 推理服务，以及 ROS Humble/Python 3.10 的观测与动作节点。必须分成两个子进程，因为当前 ROS Humble 的 `rclpy` ABI 是 Python 3.10，而 `lerobot` 环境是 Python 3.12。

终端 1：

```bash
cd ~/RflyArm
python run.py task remove-bulb --fixed
```

终端 2：

```bash
cd ~/RflyArm
python3 bulb_removal_il/scripts/run_act_deployment.py \
  --checkpoint="$HOME/RflyArm/bulb_removal_il/outputs/train/act_bulb_remove_once/checkpoints/100000"
```

`--checkpoint` 指向 `checkpoints/100000` 或其下的 `pretrained_model` 均可。其余参数保持默认。

打印 `[DEPLOY] rotation threshold reached` 表示成功；灯泡累计松开 30°（`--stop-after-rotation-deg`）即停止。该行同时打印 `control_steps`（达标检测前已发布的策略动作数）和 `elapsed_sim_s`（从 rollout 首观测到达标观测的仿真时间）。

注意事项：

- `--episode-seconds` 是仿真时间上限，默认 `20`。下表十次实验的达标仿真时间最长 15.50 s，因此默认值足够；若策略卡住需要更长观察窗口再显式加大。
- 发布前会裁剪关节限位、将夹爪二值化为 `-1/+1`，并限制单周期关节变化 `0.02 rad`（`--max-joint-step-rad`）。

## 固定平台 ACT 十次实验结果

以下十次均使用 `checkpoints/100000`。控制步数和仿真时间采用部署终端达标行中的 `control_steps` 与 `elapsed_sim_s`。

| 实验次数 | 成功/失败 | 松开角度（°） | 达标控制步数 | 达标仿真时间（s） |
| ---: | :---: | ---: | ---: | ---: |
| 1 | 成功 | 30.74 | 381 | 10.30 |
| 2 | 成功 | 32.21 | 390 | 9.72 |
| 3 | 成功 | 35.95 | 386 | 8.04 |
| 4 | 成功 | 31.74 | 392 | 8.66 |
| 5 | 成功 | 30.41 | 389 | 8.66 |
| 6 | 成功 | 36.18 | 765 | 15.50 |
| 7 | 成功 | 35.78 | 577 | 11.66 |
| 8 | 成功 | 30.84 | 388 | 7.84 |
| 9 | 成功 | 30.31 | 385 | 7.78 |
| 10 | 成功 | 34.35 | 575 | 11.86 |

## 项目架构

```text
bulb_removal_il/
├── scripts/
│   ├── record_fixed_dataset.py         # 采集启动器：派生数据集路径、采样平台偏移、编排三个子进程
│   ├── record_dataset_node.py          # 采集后端：按仿真时间戳配对关节状态与两路 RGB，送入 writer
│   ├── run_fixed_remove_once.py        # 单次旋拧专家动作，兼作采集时的仿真子进程
│   ├── run_act_deployment.py           # 部署启动器：拉起 ACT 服务与 ROS 控制节点，等待 socket 就绪
│   ├── act_control_node.py             # 部署后端：订阅观测、请求动作、发布 /joint_command
│   └── validate_dataset.py             # 重新打开并校验已完成的 LeRobot v3 数据集
├── src/bulb_removal_il/
│   ├── schema.py                       # 数据集契约：特征定义、DATASET_FPS、状态/动作校验
│   ├── ipc.py                          # 共享 Unix socket 帧协议的兼容入口
│   ├── ros_observation.py              # 时间戳配对、图像解码与状态转换，采集与部署共用
│   ├── dataset/
│   │   ├── writer.py                   # LeRobot v3 写入服务，经 Unix socket 接收帧
│   │   └── validate.py                 # 最终数据集的校验规则
│   └── inference/
│       ├── server.py                   # 在 lerobot 环境中加载 ACT checkpoint 并提供推理
│       └── client.py                   # 推理服务的同步客户端
├── data/lerobot/<name>/                # 采集产物（LeRobot v3 数据集）
├── outputs/train/<name>/               # 训练产物（checkpoints）
├── cache/                              # Unix socket、重定向的 HF 缓存与 episode 完成标记
└── README.md
```

共享模块位于仓库根目录的 `learning/il_common/`，负责 Unix socket 通信、精确时间戳配对、RGB 解码、ACT 推理及进程管理。关节顺序和角度范围来自 `rflyarm/core/robot_spec.py`。使用原脚本时保留整个代码仓库，数据和模型路径不变。

### 可选的模型元数据

固定平台模型继续支持原来的四个策略文件。要让另一台机器也能校验训练数据的关节字段顺序，在训练机的仓库根目录执行以下命令。它需要原训练集与 `train_config.json`，只在模型目录新增 `rflyarm_contract.json`，不会覆盖已有文件。

```bash
python3 -m learning.il_common.checkpoints \
  bulb_removal_il/outputs/train/act_bulb_remove_once/checkpoints/100000
```

将完整的 `pretrained_model/` 目录复制到部署机。推理服务发现上述元数据时会核对训练配置摘要、机器人类型、采样频率和状态/动作字段顺序。
