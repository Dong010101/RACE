# RACE：动作块策略的时间最优执行复现

基于 [ICLR 2026 正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/fab80bb9d97e9b9ff5c19f91f72838c6-Paper-Conference.pdf) 实现 **Reachability-aware Accelerated Chunk Execution**。提供独立算法核心、离线预测处理、训练标签转换、异步策略接口，以及复用本地 PTS/FreeSpeed/ForceBench 框架的 flip、polish 部署入口。

截至 2026-12-01，[项目页](https://clvrai.github.io/RACE/)仍显示 Code Coming Soon，但会议网站提供了包含 **7 个核心 Python 文件**的[补充材料](https://proceedings.iclr.cc/paper_files/paper/2026/file/fab80bb9d97e9b9ff5c19f91f72838c6-Supplemental-Conference.zip)。原始 PDF、ZIP 和参考代码保存在 `docs/sources/`。补充材料缺少完整训练工程，以及支持 `sd_end_min` 参数的 TOPPRA 修改版；本项目使用公开的 `toppra==0.6.3` 实现末端区间支持，没有直接运行补充材料里的机器人脚本。

## 当前实现

| 部分 | 实现 |
| --- | --- |
| 到达状态作为动作 | `race.data`：将 `obs[t] → next_obs[t]` 转成关节到达状态监督；保留原动作和数据划分 |
| 三次样条 | `race.path`：以实测关节位置为起点，令 `q'(0)=qd_current`，右端采用自然边界 |
| TOPP-RA | `race.planner`：速度、逆动力学力矩、可选加速度约束；初始路径速度为 1，末端速度区间为 `[0,1]` |
| Test-time search | Best-of-N，按论文公式的平均二阶导平方积分选择候选，默认 N=16、评分前 8 步 |
| 异步接续 | `race.runtime`：单个在途推理、观测快照、时间戳和请求编号；按实际完成 waypoint 数丢弃过期前缀 |
| 重规划与回退 | 每到下一 waypoint 从实测状态重规划；不可控时执行一个原频率 PD 目标，再尝试求解 |
| 动力学接口 | 可注入 `inverse_dynamics(q, qd, qdd)`；提供 MuJoCo 刚体模型适配和合成对角惯量模型 |
| 记录与指标 | NPZ 轨迹、约束检查、候选评分；成功率及两种互为倒数的时间比值 |
| Flip / Polish 部署 | `race.run`：ForceBench 双相机观测、设备准备、WebSocket、视频/HDF5、`trial-v1` 评分；`race.server` 提供多候选 |

这部分实现面向**反归一化后的绝对关节到达状态**，单位为 rad 和 rad/s；夹爪单独传递。论文需要用到达状态重新训练或微调策略。现有预测动作指令的 OpenPI checkpoint，即使输出为绝对位姿，也不能直接宣称满足 RACE 的训练目标。

新增部署模式明确标为 **`race_tcp`**：复用现有 15 Hz、50×7 的 TCP 模型契约，在局部 SO(3) 坐标中规划，并使用 TCP 速度/加速度限制。它不是论文关节力矩约束版本。默认独立采样 N=4，支持修改；服务端暂为顺序采样。flip、polish 的 mock 生命周期已经跑通，操作说明见 [DEPLOYMENT.md](docs/DEPLOYMENT.md)。

尚未完成：RoboMimic 图像策略训练和完整任务 rollout、DROID 到达状态微调、Flexiv/Franka 真机验证、论文成功率与任务加速结果。`configs/paper_protocol.json` 保存这些实验的论文参数和缺失信息，**它是实验协议记录，不是训练配置文件**。

## CPU 仿真复现

仿真入口使用仓库内的 MuJoCo 7 关节资产，复用 RACE 规划器、TOPP-RA、MuJoCo 逆动力学和候选评分。RoboMimic 四个任务的 PH low-dimensional 数据由脚本下载并校验，具体步骤见 [SIMULATION.md](docs/SIMULATION.md)。

```bash
uv pip install --python .venv/bin/python -e '.[simulation,dev]'
.venv/bin/python scripts/setup_sim.py --validate-robomimic
.venv/bin/python -m race.sim \
  --config configs/simulation.json \
  --output artifacts/simulation_protocol \
  --rollouts 3
```

默认配置包含 Lift、Can、Square、Tool Hang，评估频率为 20、40、80 Hz。`GoalPolicy` 是用于验证仿真链路的 reached-state fixture policy，替换为训练 checkpoint 的接口和数据准备方式见 [SIMULATION.md](docs/SIMULATION.md)。仿真结果不会被表述为论文任务成功率。

## Flip / Polish 框架入口

```bash
uv pip install --python .venv/bin/python -e '.[dev,deploy]'
scripts/python.sh -m race.run --task flip --mode inspect
scripts/python.sh -m race.run --task flip --mode mock --duration 5
scripts/python.sh -m race.run --task polish --mode mock --duration 5
```

默认自动查找本地 `ForceBenchWeb`；可用 `RACE_FORCEBENCH_ROOT` 指定。`--mode dry-run` 使用真实模型服务和模拟设备，`--mode real` 使用既有机器人设备。启动服务、真实 checkpoint 路径、参数与公平评分流程见 [部署说明](docs/DEPLOYMENT.md)。现有 PTS/FreeSpeed checkpoint 的默认路径在本机不存在，本次没有启动真实模型或机器人。

## 运行

本目录已经创建独立 `.venv`，不依赖修改同级 PTS、FreeSpeed 或 OpenPI：

```bash
cd /home/noe_tmp123/shidong_workspace/policy/RACE
.venv/bin/python -m pytest -q
.venv/bin/python -m race.demo --output artifacts/my_demo
```

示例输出目录必须不存在。它会保存输入候选、重定时轨迹、约束统计、100 ms 延迟接续记录和 `trajectory.png`。合成数据与理想跟踪回放只用于验证算法，不作为操作任务成功率或闭环加速证据。

重新安装：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
```

`requirements-lock.txt` 记录本次验证所用依赖版本；可用 `uv pip sync --python .venv/bin/python requirements-lock.txt` 后再 `uv pip install --python .venv/bin/python --no-deps -e .` 重建相同数值环境。

## 离线处理已有预测

NPZ 必须包含 `candidates[B,H,D]`、当前 `q[D]`、`qd[D]`、字符串 `target_semantics="reached_joint_state"`，可带 `gripper[B,H,G]`。输入候选已经过策略反归一化和延迟前缀丢弃。

```bash
.venv/bin/python -m race.offline \
  artifacts/my_demo/input.npz artifacts/my_demo/offline.npz \
  --config configs/synthetic.json
```

`synthetic.json` 的惯量和限制只属于合成示例。真实机器人模型通过 `--mujoco-model robot.xml --joint-names joint1,joint2,...` 传入，并使用关节顺序、自由度和负载相匹配的限值配置。输出包含位置、速度、加速度、waypoint 时刻、路径速度和力矩；如果求解失败，会明确标注 `nominal_fallback`，输出仅承诺下一原频率目标。

## 转换训练目标

```bash
.venv/bin/python -m race.data original.hdf5 reached_states.hdf5 \
  --joint-key robot0_joint_pos --gripper-key robot0_gripper_qpos
```

输入需要真实 `next_obs`。若只有当前观测，先回放示范提取下一状态；工具不会伪造末帧。也可显式使用 `--command-gripper-index -1` 保留原夹爪指令，或 `--arm-only` 只导出手臂。输出是新的 RoboMimic 格式文件：`actions` 为新监督目标，`actions_command` 保留原指令，图像、掩码和属性保持对齐。转换后须重新计算动作归一化统计，并训练相应的状态预测策略。

接入代码、调度顺序与限制见 [INTEGRATION.md](docs/INTEGRATION.md)。公式映射、补充代码差异和未确定项见 [REPRODUCTION.md](docs/REPRODUCTION.md)。本次验证结果见 [VALIDATION.md](VALIDATION.md)。
