# RflyArm Bulb Removal Hover IL

> 环境准备：先按照 [LeRobot v0.6.1 官方安装文档](https://huggingface.co/docs/lerobot/v0.6.1/installation)
> 完成 `lerobot` 环境安装。本目录中的 Isaac/ROS 采集进程使用系统 Python，数据写入、校验、训练和 ACT
> 推理服务使用 `lerobot` conda 环境。

本目录用于采集自由悬停拆灯示教、训练 ACT，并在自由悬停仿真中部署策略。当前正式数据集为
`rflyarm_bulb_remove_hover_v3`：v3 表示更严格的采集流程；张量语义仍是兼容的
`hover_act_v2` 契约，即两路 `640x480` RGB、18 维状态和 6 维动作。

- 18 维状态：平台位置/姿态误差、世界系线速度、机体系角速度、五个主动关节实测角和夹爪实测角。
- 6 维动作：同一帧五个主动关节实测绝对角，以及精确为 `-1/+1` 的夹爪命令。
- 频率固定为 50 Hz；源仿真时间戳必须逐帧相差 `20,000,000 ns`，出现丢帧则整条 episode 失败。
- 采集先等待稳定悬停并完成 recorder 握手，再同时开始记录和示教，不再保存可变长度的等待前缀。
- 只有完整示教且灯泡累计旋转不少于 `30°` 的 episode 才会提交。
- v2 目录只读，采集器不会向旧数据追加。

## 1. 先采 pilot 并选择限速

直接运行 `scripts/run_hover_remove_once.py` 时，默认机械臂指令速度为 `1.0 rad/s`，
物理速度上限为 `5.0 rad/s`，与固定平台版的机械臂配置对齐。悬停位置/速度增益采用共享
飞行控制器的默认值，以允许更明显的机械臂反作用晃动；平台仍自由悬停。下述 `0.5/0.3 rad/s`
pilot 的默认物理速度上限仍为指令速度的 1.2 倍。控制参数调整后的晃动幅度需重新实测。

分别用 `0.5 rad/s` 和 `0.3 rad/s` 采 3 条独立 pilot。Pilot 禁用初态随机化，不会写入正式 v3：

```bash
cd ~/RflyArm

python3 bulb_removal_hover_il/scripts/record_hover_dataset.py \
  --dataset-name rflyarm_bulb_remove_hover_v3_pilot_05 \
  --episodes 3 \
  --arm-speed-rad-s 0.5 \
  --no-randomize \
  --viz none

python3 bulb_removal_hover_il/scripts/record_hover_dataset.py \
  --dataset-name rflyarm_bulb_remove_hover_v3_pilot_03 \
  --episodes 3 \
  --arm-speed-rad-s 0.3 \
  --no-randomize \
  --viz none
```

`--episodes` 表示该数据集最终应有的成功 episode 总数，不是本次额外增加的数量。中断后用完全相同的
数据集名、总数、限速、随机化和 seed 参数重跑，采集器只补齐缺少的数据；manifest 会拒绝混用不同配置。
物理关节速度上限默认是命令限速的 1.2 倍，也可通过 `--arm-physics-speed-rad-s` 显式设置并记录。

分别校验两个 pilot：

```bash
conda run -n lerobot python \
  bulb_removal_hover_il/scripts/validate_hover_dataset.py \
  --root "$HOME/RflyArm/bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v3_pilot_05" \
  --expected-episodes 3 \
  --require-manifest

conda run -n lerobot python \
  bulb_removal_hover_il/scripts/validate_hover_dataset.py \
  --root "$HOME/RflyArm/bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v3_pilot_03" \
  --expected-episodes 3 \
  --require-manifest
```

校验器会检查完整 metadata、全部数值行、state/action 同帧精确语义、episode 边界与 50 Hz 时间轴，
并从每条 episode 解码代表性双路图像。默认还要求每条 episode：

- 时长至少 1 s 且严格小于 40 s；
- 位置误差 p99 不超过 `0.015 m`；
- 平台线速度 p99 不超过 `0.025 m/s`；
- 平台角速度 p99 不超过 `0.050 rad/s`；
- manifest 中旋转不少于 `30°`、源时间戳间隔严格为 20 ms、丢帧数为 0；
- manifest 的帧数、时长和扰动统计与落盘数值重新计算结果一致。

只有报告末尾为 `"ok": true` 才算通过。选择通过校验的最高限速：优先 `0.5 rad/s`；若只有
`0.3 rad/s` 通过则选择 `0.3 rad/s`；两者都不通过时停止，不采正式 50 条。

## 2. 采集正式 v3 的 50 条数据

以下示例假定 pilot 选出 `0.5 rad/s`；如果选出 `0.3`，只替换命令中的限速值。正式计划固定为前
10 条标称初态、后 40 条确定性分层 XY 偏移，seed 为 `20260827`：

```bash
cd ~/RflyArm
python3 bulb_removal_hover_il/scripts/record_hover_dataset.py \
  --dataset-name rflyarm_bulb_remove_hover_v3 \
  --episodes 50 \
  --nominal-episodes 10 \
  --seed 20260827 \
  --arm-speed-rad-s 0.5 \
  --viz none
```

数据写入：

```text
bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v3
```

根目录的 `collection_manifest.json` 保存 Git commit、解析后的命令/物理限速、随机偏移 schedule、每条
episode 的源时间戳和扰动统计。每条恢复 sidecar 位于
`collection/episodes/episode-XXXXXX.json`，用于在提交后意外中断时重建 manifest。

采满后必须先做最终校验：

```bash
conda run -n lerobot python \
  bulb_removal_hover_il/scripts/validate_hover_dataset.py \
  --root "$HOME/RflyArm/bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v3" \
  --expected-episodes 50 \
  --require-manifest
```

在最终校验返回 `"ok": true` 前不要开始训练。若只想排查数值/metadata，可临时使用
`--image-samples-per-episode 0` 跳过视频解码，但它不能替代最终完整校验。

## 3. 数据可视化

```bash
conda run -n lerobot lerobot-dataset-viz \
  --repo-id local/rflyarm_bulb_remove_hover_v3 \
  --root "$HOME/RflyArm/bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v3" \
  --episode-index 0
```

通过 `--episode-index` 抽查标称和随机偏移 episode 的两路视频及动作曲线。

## 4. 训练 ACT

正式训练固定输出到 `act_bulb_remove_hover_v3`，使用 100-step chunk、100k steps，并留出 10% episode
计算离线验证损失。每 10k steps 验证并保存 checkpoint：

```bash
conda run -n lerobot lerobot-train \
  --dataset.repo_id=local/rflyarm_bulb_remove_hover_v3 \
  --dataset.root="$HOME/RflyArm/bulb_removal_hover_il/data/lerobot/rflyarm_bulb_remove_hover_v3" \
  --dataset.eval_split=0.1 \
  --eval_steps=10000 \
  --steps=100000 \
  --save_freq=10000 \
  --seed=1000 \
  --policy.type=act \
  --policy.chunk_size=100 \
  --policy.push_to_hub=false \
  --output_dir="$HOME/RflyArm/bulb_removal_hover_il/outputs/train/act_bulb_remove_hover_v3" \
  --wandb.enable=true \
  --wandb.project=bulb-removal-hover-v3 \
  --wandb.mode=online \
  --save_checkpoint_to_hub=false \
  --wandb.disable_artifact=true
```

不要默认把 100k 当作最佳模型。结合每 10k 的验证损失，从 `010000` 到 `100000` 选择候选，并用闭环
成功率最终决定 checkpoint。

## 5. 部署

按以下顺序在两个终端启动。该配置是当前验证效果最好的配置。

终端 1：启动自由悬停仿真。

```bash
cd ~/RflyArm
python3 bulb_removal_hover_il/scripts/run_hover_only.py \
  --arm-speed-rad-s 0.5 \
```

终端 2：启动 ACT 部署。

```bash
cd ~/RflyArm
python3 bulb_removal_hover_il/scripts/run_hover_act_deployment.py \
  --checkpoint="$HOME/RflyArm/bulb_removal_hover_il/outputs/train/act_bulb_remove_hover_v3/checkpoints/100000" \
  --arm-speed-rad-s 0.5 \
  --max-joint-step-rad 0.005 \
  --action-repeat 2 \
  --closed-action-repeat 4 \
  --execute-steps=100
```

终端 1 保持运行，再执行终端 2。需要使用随机初态时，在两个终端同时添加相同的
`--platform-offset-m DX DY` 参数。

## 6. 迁移模型和维护代码

悬停 v2 与 v3 共用 18 维状态和 6 维动作。采集规则版本与模型张量版本分别管理，旧的 12 维模型仍不兼容。未迁移的模型继续从 `train_config.json` 指向的训练集读取 `meta/info.json`。

若部署机没有原训练数据，可在训练机的仓库根目录执行以下命令，将校验信息与模型放在一起。

```bash
python3 -m learning.il_common.checkpoints \
  bulb_removal_hover_il/outputs/train/act_bulb_remove_hover_v3/checkpoints/100000
```

该命令在模型目录新增 `rflyarm_contract.json`，不覆盖已有文件。将完整的 `pretrained_model/` 目录复制到部署机，保留 `train_config.json` 原文。推理服务优先校验元数据和训练配置摘要，字段顺序或维度不符时拒绝启动。

| 维护内容 | 代码位置 |
|---|---|
| 采集计划、清单恢复、采样时钟、指标 | `src/bulb_removal_hover_il/dataset/collection.py`、`capture.py` |
| 清单校验 | `src/bulb_removal_hover_il/dataset/validate_manifest.py` |
| 悬停门控、关节限幅、ROS 订阅 | `src/bulb_removal_hover_il/inference/control.py`、`ros_node.py` |
| 与固定平台共享的时间戳配对、进程管理、ACT 推理 | 仓库根目录下的 `learning/il_common/` |

采集与部署沿用各自的偏移范围。单独启动悬停并部署时，X 偏移范围为 ±5 mm，Y 偏移范围为 −10 至 0 mm。两端需传入相同偏移。部署时 ROS 侧将 `map` 角速度转换为机体系，再交给模型。
