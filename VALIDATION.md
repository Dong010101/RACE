# 本地验证记录

验证日期：2026-12-02（Asia/Shanghai）。环境为本目录 `.venv`，Python 3.11.17；数值依赖 NumPy 1.26.4、SciPy 1.17.1、TOPPRA 0.6.3，MuJoCo 3.17.0。完整版本见 `requirements-lock.txt`。

## 已执行

```bash
.venv/bin/python -m pytest -q
# 54 passed（包含下述部署和仿真测试）

.venv/bin/python -m race.demo --output artifacts/demo_20261201
.venv/bin/python -m race.offline \
  artifacts/demo_20261201/input.npz artifacts/demo_20261201/offline.npz \
  --config configs/synthetic.json

.venv/bin/python -m compileall -q src
```

测试验证了：

- 一维直线路径与独立 bang-bang 最短时间解析解一致，且末端区间规划比强制停稳更快。
- 初始物理速度保留、不对不可控初始条件偷偷降速；非对称力矩约束和重力项；密集采样的速度/力矩限制。
- 样条二阶导积分与独立数值积分一致；平滑候选选择和稳定平分规则；夹爪不影响评分。
- waypoint 的精确路径到时间映射、终点采样不外推、静止路径保持名义 dwell、无解后一 waypoint 回退。
- 延迟期间以实际 waypoint 进度裁剪所有候选和夹爪；过期/旧请求处理；冻结观测；推理异常传播；后台推理期间继续执行。
- 纯异步与 lookahead 调度、回退重试和用实测位置/速度重规划。
- MuJoCo 刚体逆动力学与无接触 `mj_inverse` 一致。
- 标签的 `t → t+1` 对齐、末帧有效性、回合边界、HDF5 原文件/原指令/数据划分保留，以及失败时删除未完成输出。
- 成功率保留失败回合，时长比只统计成功回合；两种 SOD 口径均明确输出。

## 示例结果

结果保存在 [artifacts/demo_20261201](artifacts/demo_20261201/)，详情为 [summary.json](artifacts/demo_20261201/summary.json) 和 [trajectory.png](artifacts/demo_20261201/trajectory.png)。

| 项目 | 结果 |
| --- | --- |
| 合成自由度 / 候选数量 | 3 / 16 |
| 随机种子 | 7 |
| 选中候选索引（从 0 开始） | 13 |
| 名义整块时长 | 0.8 s |
| TOPP 规划时长 | 0.4078775467 s |
| 仅轨迹规划时长比 | 1.96137298× |
| 本次单次规划耗时 | 8.89 ms，非稳定性能基准 |
| 约束检查采样数量 | 1601 |
| 最大速度 / 规划限值 | 0.391079 |
| 最大力矩 / 规划限值 | 1.0000405，在 0.5% 数值容差内 |
| 网格细化次数 | 0 |

力矩规划限值已经乘以 0.9 裕量。100 ms 理想跟踪接续回放实际推进 3 个 waypoint；共执行 5 次规划，其中 1 次明确回退。回放并未隐去回退结果，也没有把新 chunk 接受等同于任务成功。

离线 CLI 与直接规划保存的 NPZ 已逐字段比较，结果完全一致。

这些结果只证明本地算法和接口通过所列检查。没有运行训练模型、RoboMimic 操作任务、接触动力学闭环或真机试验，不能据此声称达到论文的成功率或任务加速倍数。

## CPU MuJoCo 仿真验证

仿真资产通过 `scripts/setup_sim.py --validate-robomimic` 检查，XML 模型为 `nq=14`、`nv=13`、`nu=7`，包含 `task_target` 和 `eef` 两个 site。四个 RoboMimic v1.5 PH low-dimensional 文件均为 200 条演示，数据结构和 SHA256 记录在 `docs/robomimic_validation.json` 与 `assets/robomimic/manifest.json`。

完整协议运行命令如下。

```bash
.venv/bin/python -m race.sim \
  --config configs/simulation.json \
  --output artifacts/simulation_protocol_20261202 \
  --rollouts 3
```

本次运行覆盖 4 个任务、3 种方法、3 个频率和每点 3 次 rollout，共 108 个 episode、36 个统计点，完成 68 个 episode。`race` 方法的平均规划耗时约为 4.10 到 6.87 ms。当前 fixture policy 的成功率和 speedup 只用于确认执行链路和统计逻辑，不能解释为论文结果。汇总记录见 `docs/simulation_validation.json`，原始结果见 `artifacts/simulation_protocol_20261202/summary.json`。

RACE 仿真没有把 Isaac Sim 和 Flexiv 插件设为前置条件。尝试直接使用本机 `robosuite==1.5.1` 和 `mujoco==3.17.0` 的环境时，官方环境初始化在 qpos 索引断言处不兼容，因此本次采用独立 MuJoCo XML 资产完成 CPU 仿真。RoboMimic 数据仍按官方 v1.5 下载并完成结构校验，后续训练适配可以单独使用兼容的 robosuite 环境。

## PTS / FreeSpeed 框架复用验证

新增 23 项测试，合计 **51 passed**。覆盖原样复用的 `trial-v1` 协议、多候选独立策略调用和输出变换保留、错误任务/模型/解码契约拒绝、跨 ±π 旋转分支、TCP 初始速度与终点、SO(3) 角速度的独立有限差分比较、非法实测状态拒绝、观测时刻进度查询和在途推理取消后的设备清理。

网络测试实际运行本地 OpenPI `WebsocketPolicyServer`，通过 ForceBench `OpenPIWebSocketPolicyClient` 发送 NumPy 观测，确认四份不同候选经 msgpack/WebSocket 往返后完整保留。使用的是合成策略，不包含真实 GPU 模型。另已在本机既有 OpenPI Python 环境运行 `race.server --help`，并通过独立进程阻断 TOPPRA 导入的测试，确认模型服务不依赖规划器安装。

已运行两个任务的 `--mode inspect`，均正确解析为 15 Hz 策略、100 Hz 控制和各自训练配置。最后一轮完整 mock 录制命令：

```bash
scripts/python.sh -m race.run --task flip --mode mock \
  --duration 5 --session flip_forcebench_final
scripts/python.sh -m race.run --task polish --mode mock \
  --duration 5 --session polish_forcebench_final
scripts/python.sh -m race.trial export \
  artifacts/flip_forcebench_final artifacts/polish_forcebench_final \
  --output artifacts/forcebench_final_trials.csv
```

| 记录 | flip | polish |
| --- | --- | --- |
| 候选数 / horizon / 维度 | 4 / 50 / 7 | 4 / 50 / 7 |
| 任务时长 | 5.008 s | 5.003 s |
| 控制指令 / 完成的指令 waypoint | 414 / 60 | 414 / 59 |
| 重规划 / TOPP 成功 / 回退 | 61 / 4 / 57 | 60 / 0 / 60 |
| 收到推理回复数 | 31 | 30 |
| 单次规划均值 / 最大耗时 | 6.53 / 22.85 ms | 7.04 / 22.87 ms |
| 结束状态 | timeout，success=false | timeout，success=false |
| 清理错误 | 0 | 0 |

两次验证并发运行于同一 CPU，不是独立性能基准。合成 mock 使用瞬时位姿更新、零实测 TCP 速度；丢弃过期前缀后，从零速度起步追赶更远首目标可能违反固定初始路径速度下的加速度约束，因而频繁回退。这里如实保留所有回退，**没有据此报告加速效果**。

每个任务的 global/wrist（及配置中的 front）MP4 均可解码，视频帧数非零。`lowdim.h5` 保存 TCP 位姿/速度、关节位置/速度、夹爪、力矩与时间戳；`control.h5` 保存实际目标、原候选、推理时延和夹爪发送状态。两种 HDF5 的单调时间戳、所有候选 NPZ 的有限性和 `[4,50,7]` 形状均已检查；CSV 保留两个失败/超时记录。

可审查统计见 [forcebench_validation.json](docs/forcebench_validation.json)。本地原始记录为 [flip](artifacts/flip_forcebench_final/) 和 [polish](artifacts/polish_forcebench_final/)，较大的录像/HDF5 保留在被 Git 忽略的 `artifacts/` 中。

默认 checkpoint 路径在本机不存在，因此模型权重加载、真实模型 dry-run、Flexiv 实机和操作质量尚未验证。TCP 迁移模式的约束范围、规划保持间隙与模型语义见 [DEPLOYMENT.md](docs/DEPLOYMENT.md)。
