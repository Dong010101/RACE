# RACE 仿真复现

RACE 的仿真入口使用 CPU MuJoCo 和仓库内的 `assets/sim/race7.xml`。这个资产固定为 7 个旋转关节、一个自由物体和 7 个位置执行器，MuJoCo 步长为 2 ms。仿真入口会调用同一个 `RACEPlanner`、MuJoCo 逆动力学、TOPP-RA 和 Best-of-N 候选评分逻辑。

论文协议参数保存在 `configs/simulation.json`。其中包含 Lift、Can、Square、Tool Hang 四个 RoboMimic 任务，20、40、80 Hz 三个评估频率，动作块长度 16，预测长度 32，以及每个点的 rollout 数量。当前配置默认每个点运行 3 次，便于 CPU 上快速复核。论文统计需要把 `rollouts_per_point` 改为 200。

## 安装

```bash
cd /home/noe_tmp123/shidong_workspace/policy/RACE
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[simulation,dev]'
```

`race-sim` 直接依赖 MuJoCo。需要使用官方 robosuite 环境进行后续策略训练时，再安装 `.[robomimic]`。当前可复现入口使用仓库内的 MuJoCo 资产，不要求启动 Isaac Sim 或 Flexiv 插件。

## 准备资产和数据

先检查 XML 资产和本地数据是否完整。

```bash
.venv/bin/python scripts/setup_sim.py --validate-robomimic
```

新环境下载四个官方 RoboMimic v1.5 PH low-dimensional 文件。

```bash
.venv/bin/python scripts/setup_sim.py \
  --download-robomimic \
  --tasks lift can square tool_hang
```

下载地址、文件大小和 SHA256 保存在 `assets/robomimic/manifest.json`。HDF5 文件被 `.gitignore` 忽略，避免把约 300 MB 的二进制数据提交到仓库。`setup_sim.py --validate-robomimic` 会检查每个任务是否有 200 条演示、`data/demo_*` 结构、观测键和 7 维动作。

## 运行协议级仿真

```bash
.venv/bin/python -m race.sim \
  --config configs/simulation.json \
  --output artifacts/simulation_protocol \
  --rollouts 3
```

输出包括 `episodes.json` 和 `summary.json`。每个 episode 记录目标、最终状态、成功标记、执行时长、物理步数、延迟步数、规划耗时和关节轨迹。`summary.json` 额外保存相对于示范动作块时长的 speedup。

只运行单个任务或单个方法时可以缩小范围。

```bash
.venv/bin/python -m race.sim --task lift --method race --frequency 40 \
  --rollouts 1 --output artifacts/simulation_lift_race
```

三种方法的含义与论文协议一致。`action_fast_forward` 直接执行动作候选，`state_fast_forward` 直接执行到达状态候选，`race` 先用候选搜索选择轨迹，再进行时间最优重定时和 MuJoCo 约束检查。

## 当前策略适配范围

仿真中的 `GoalPolicy` 是确定性 reached-state fixture policy。它用于验证规划器、执行器、逆动力学、候选评分、延迟记账和成功率统计，尚未替代论文要求训练的到达状态扩散策略。RoboMimic 数据已经下载并通过结构校验，但尚未在本仓库内完成策略训练和任务特定的视觉闭环适配。

替换策略时，在 `src/race/sim.py` 中将 `GoalPolicy.candidates` 替换为读取训练 checkpoint 的适配器，并保留候选张量形状 `[N, H, 7]`。真实策略输出必须已经反归一化为绝对关节到达状态，`H` 对应策略预测长度。动作标签可以先使用现有转换工具生成。

```bash
.venv/bin/python -m race.data original.hdf5 reached_states.hdf5 \
  --joint-key robot0_joint_pos --gripper-key robot0_gripper_qpos
```

本地验证结果见 `docs/simulation_validation.json`、`docs/robomimic_validation.json` 和本地生成的 `artifacts/simulation_protocol_20261202/summary.json`。这些结果用于确认仿真链路可执行，不能作为论文成功率或加速倍数。
