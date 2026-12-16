# RFlyArm 强化学习公共模块

两个 Gym 环境共享训练流程、机械规格、USD 查找、关节初始化与部分张量奖励公式。环境选择、重置、坐标变换、抓取条件、终止条件和 PPO 超参数仍由各自扩展管理。

| 任务 | Gym ID | 策略输入 / 输出 | 训练时随机化初始回合长度 |
| --- | --- | --- | --- |
| [固定平台](../../bulb_removal_rl/README.md) | `Isaac-RFlyArm-BulbRemoval-v0` | 23 / 6 | 开 |
| [自由悬停](../../bulb_removal_hover_rl/README.md) | `Isaac-RFlyArm-BulbRemoval-Hover-v0` | 38 / 6 | 关 |

两个任务保留原来的 `scripts/rsl_rl/train.py` 与 `play.py`。直接使用这些脚本时，在对应项目目录运行，日志仍写入该目录下的 `logs/rsl_rl/<experiment_name>`。悬停任务内置飞控不占用 PPO 输出维度。两套策略输入不同，加载检查点时应使用对应的任务。

## 验证

在仓库根目录执行。CPU 测试覆盖旧命令行参数、规格、奖励公式和轨迹记录。张量测试需要 PyTorch。

```bash
python -m pytest -q tests/rl
```

在装有 Isaac Lab 的主机上，以下命令分别运行两个并行环境。每次先用零动作步进，中途仅重置第一个环境，再执行固定种子的随机动作。脚本检查观测形状、奖励与局部重置，不启动训练或导出策略。

```bash
~/IsaacLab/.venv/bin/python -m learning.rl_common.smoke \
  --task Isaac-RFlyArm-BulbRemoval-v0 --num_envs 2 --steps 12 --viz none
~/IsaacLab/.venv/bin/python -m learning.rl_common.smoke \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 --num_envs 2 --steps 12 --viz none
```

加上 `--trace /tmp/rl-check.npz` 可记录动作、观测、奖励、终止和截断标志。分项奖励 `reward_terms` 与 `reward_names` 顺序一致，已经计入每步时间长度。不同任务和版本请使用不同输出路径。

加上 `--benchmark --num_envs 128 --steps 192`，检查完成后另做 32 步预热，再以相同种子测量随机动作下的并行环境吞吐量和 PyTorch 峰值分配。该指标不包含 PPO 参数更新，显存统计也不包含 PhysX 或渲染器自行分配的内存。

## Isaac Lab 3.1.0 迁移验证

使用 Python 3.12、Isaac Sim 6.2.0 及 `uv.lock` 指定的 `rsl-rl-lib-extras`。旧版 `rsl-rl-lib` 与新版共用 Python 包名，请将两者放在独立环境中。环境配置指定 `isaaclab_isaacsim.physics.PhysxCfg`，保持 Kit PhysX 后端和原有采样周期。启动器与 Hydra 配置解析遵循新版本的 `isaaclab.app` 和 `resolve_task_config` 接口。

先在仓库根目录验证两份任务配置。提供旧检查点路径时还会严格加载 actor 和 critic，并在 CPU 上比较八组输入的动作与旧模型权重直接计算的输出。

```bash
~/IsaacLab/.venv/bin/python tests/rl/check_policy.py \
  --fixed /absolute/path/to/fixed/model_9000.pt --hover /absolute/path/to/hover/model_300.pt
```

在仓库根目录运行以下命令，使用同一硬件、设备和并行数比较两个环境版本。检查点验证严格加载 actor 与 critic，运行有限步数，不恢复优化器，不导出策略。性能计时采用单独的随机动作回合，预热 32 步后才开始计时。

```bash
~/IsaacLab/.venv/bin/python -m learning.rl_common.smoke \
  --task Isaac-RFlyArm-BulbRemoval-v0 --viz none --num_envs 1 --steps 12 \
  --checkpoint /absolute/path/to/fixed/model_9000.pt
~/IsaacLab/.venv/bin/python -m learning.rl_common.smoke \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 --viz none --num_envs 1 --steps 12 \
  --checkpoint /absolute/path/to/hover/model_300.pt
~/IsaacLab/.venv/bin/python -m learning.rl_common.smoke \
  --task Isaac-RFlyArm-BulbRemoval-Hover-v0 --viz none --num_envs 16 --steps 100 --benchmark
```

以下短训示例将日志和新检查点写入临时工作目录。固定与悬停训练都显式选择 TensorBoard，避免向外部服务上传。

```bash
repo="$PWD"
work=$(mktemp -d)
for task in Isaac-RFlyArm-BulbRemoval-v0 Isaac-RFlyArm-BulbRemoval-Hover-v0; do
  project=bulb_removal_rl
  if [[ "$task" == *Hover* ]]; then project=bulb_removal_hover_rl; fi
  (cd "$work" && ~/IsaacLab/.venv/bin/python "$repo/$project/scripts/rsl_rl/train.py" \
    --task "$task" --viz none --num_envs 4 --max_iterations 1 --logger tensorboard)
done
```
