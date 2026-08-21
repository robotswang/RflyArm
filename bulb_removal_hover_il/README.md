# RflyArm Bulb Removal Hover IL

> 环境准备：请先按照 [LeRobot v0.6.1 官方安装文档](https://huggingface.co/docs/lerobot/v0.6.1/installation)
> 完成 LeRobot 的安装与环境配置，再执行本文中的数据采集、可视化、训练和部署流程。

## 简介

本目录用于采集自由悬停拆灯数据、训练 ACT，并在自由悬停仿真中部署策略。

- 飞行平台初始时已起飞并悬停于 `(0.06, -0.20, 7.701665) m`，不锁定到世界坐标系。
- 飞行平台由底层控制器保持悬停；ACT 读取平台状态，只控制机械臂和夹爪。
- 数据频率为 50 Hz，包括两路 `640x480` RGB 图像、18 维状态和 6 维动作。
- 6 维动作为五个主动关节绝对目标角和一个二值夹爪命令。
- 只有完整执行示教且灯泡累计旋转超过 `30°` 的 episode 才会写入数据集。

## 采集

```bash
# 打开 Kit 窗口采集 10 条成功 episode
python3 bulb_removal_hover_il/scripts/record_hover_dataset.py \
  --episodes 10 --viz kit

# 无窗口采集 10 条成功 episode
python3 bulb_removal_hover_il/scripts/record_hover_dataset.py \
  --episodes 10 --viz none

# 指定数据集名
python3 bulb_removal_hover_il/scripts/record_hover_dataset.py \
  --episodes 10 \
  --dataset-name rflyarm_bulb_remove_hover_v2 \
  --viz none

# 只运行一次悬停示教，不写数据集
python3 bulb_removal_hover_il/scripts/run_hover_remove_once.py --viz none
```

`--dataset-name` 默认值为 `rflyarm_bulb_remove_hover_v2`。
`--episodes 10` 表示数据集最终需要 10 条成功 episode；如果数据集已经存在，只补齐缺少的数量。

## 数据可视化

完成采集后可以查看任意 episode：

```bash
conda run -n lerobot lerobot-dataset-viz \
  --repo-id local/rflyarm_bulb_remove_hover_v2 \
  --root "$HOME/RflyArm/bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v2" \
  --episode-index 0
```

通过 `--episode-index` 选择需要查看的 episode。

## 使用本地数据训练 ACT

```bash
conda run -n lerobot lerobot-train \
  --dataset.repo_id=local/rflyarm_bulb_remove_hover_v2 \
  --dataset.root="$HOME/RflyArm/bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v2" \
  --policy.type=act \
  --policy.chunk_size=100 \
  --policy.push_to_hub=false \
  --output_dir="$HOME/RflyArm/bulb_removal_hover_il/outputs/train/act_bulb_remove_hover_v2" \
  --wandb.enable=true \
  --wandb.project=bulb-removal-hover-once \
  --wandb.mode=online \
  --save_checkpoint_to_hub=false \
  --wandb.disable_artifact=true
```

训练步数使用 LeRobot 默认的 100k，训练结果写入
`bulb_removal_hover_il/outputs/train/act_bulb_remove_hover_v2`。
训练和部署必须使用当前 18 维状态、6 维动作的 v2 数据及 checkpoint；旧数据和旧 checkpoint 不兼容。

## 在自由悬停仿真中部署 ACT

部署使用两个终端。终端 1 启动已起飞的自由悬停仿真：

```bash
cd ~/RflyArm
python3 bulb_removal_hover_il/scripts/run_hover_only.py
```

终端 2 加载 checkpoint 并运行 ACT：

```bash
cd ~/RflyArm
python3 bulb_removal_hover_il/scripts/run_hover_act_deployment.py \
  --checkpoint="$HOME/RflyArm/bulb_removal_hover_il/outputs/train/act_bulb_remove_hover_v2/checkpoints/100000" \
  --execute-steps=20
```

`--checkpoint` 可以指向 `checkpoints/100000`，也可以指向其下的 `pretrained_model`。
当前推荐每次执行动作块前 20 步，然后使用最新观测重新推理。

其余部署参数使用默认值：控制频率 50 Hz，最长运行 50 s，单周期关节变化不超过
`0.02 rad`，首次动作前等待连续 `0.20 s` 的稳定悬停。部署不会在灯泡旋转达到 `30°` 时
自动停止，只会在运行超时或手动中断时停止。

需要查看或临时覆盖其他参数时运行：

```bash
python3 bulb_removal_hover_il/scripts/run_hover_act_deployment.py --help
```
