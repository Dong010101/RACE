# Flip / Polish：复用 PTS、FreeSpeed 部署框架

这里提供可以在 ForceBench 上运行的 **`race_tcp` 迁移实验入口**。既有 flip/polish checkpoint 输出 15 Hz、50 步的绝对 TCP `xyz + axis-angle + gripper`。它与论文要求的关节到达状态策略不同；此入口的约束是 TCP 运动学速度/加速度，不能把结果报告成论文中的关节力矩约束 RACE。

## 复用范围

| 本地来源 | RACE 中的用途 |
| --- | --- |
| `policy/pts/src/pts/run.py`、`forcebench.py` | warmup → ready → execute → stop → finalize 生命周期；状态/相机对时、记录 hooks、取消时等待 SDK 调用退出 |
| PTS、FreeSpeed 的 `trial.py` | 原样复用 `trial-v1` 计时、人工判定、评分、导出协议 |
| PTS `model_contract.py`、FreeSpeed `model.py` | 原样复用模型配置/归一化资产/绝对 TCP 变换检查；采用原始随机 10-step 解码 |
| FreeSpeed `configs/flip.json`、`polish.json` | 任务、训练配置、checkpoint 默认位置与动作步长限制 |
| `ForceBenchWeb` | 原有 Flexiv SDK 驱动、ready pose、力传感器归零、夹爪、相机、WebSocket、视频/HDF5 与记录完整性检查 |

源码出处、版本及哈希见 [REUSE_SOURCES.json](REUSE_SOURCES.json)。运行时不需要导入 PTS/FreeSpeed；需要本地 ForceBench，服务端还需要 OpenPI。共享框架和任务 YAML 无需修改。

RACE 新增 `server.py` 多候选协议、`tcp.py` 路径转换、`forcebench.py` 调度器和 `run.py` 入口。PTS 的速率选择算法、FreeSpeed 的时间映射算法不参与 RACE 执行。

## 环境和任务检查

在 RACE 仓库目录运行：

```bash
uv pip install --python .venv/bin/python -e '.[dev,deploy]'
scripts/python.sh -m race.run --task flip --mode inspect
scripts/python.sh -m race.run --task polish --mode inspect
```

默认从 RACE 同级和上一级搜索 `ForceBenchWeb`；本工作区定位为 `/home/noe_tmp123/shidong_workspace/ForceBenchWeb`。可以用 `RACE_FORCEBENCH_ROOT` 或 `--forcebench-root` 指定。服务端用 `RACE_OPENPI_ROOT` 定位 OpenPI，默认 `policy/openpi`。`RACE_PYTHON` 可切换已有模型/机器人环境，脚本会加入 RACE 的 `src`，不会安装或修改共享环境。

模型服务按需加载 OpenPI，不导入 TOPPRA；既有模型环境无需安装规划器。客户端规划/控制环境需要 `toppra==0.6.3` 及 RACE 的数值依赖。

`configs/flip.json`、`configs/polish.json` 保存各自模型配置。当前保留 FreeSpeed 的机器人机器上的 checkpoint 路径；**这些默认路径在本工作区不存在**。启动模型服务时必须用 `--checkpoint` 指向真实的任务模型，目录应包含 `params/` 和 `assets/<task-repo>/norm_stats.json`。

## 无硬件验证

```bash
scripts/python.sh -m race.run --task flip --mode mock --duration 5
scripts/python.sh -m race.run --task polish --mode mock --duration 5
scripts/python.sh -m pytest -q
```

mock 使用合成候选、瞬时位姿跟踪的 MockRobotDriver 和模拟相机，不加载模型。mock 的 TCP 速度保持原始 mock 驱动的零值，无法模拟真实惯性和跟踪误差，可能频繁触发不可控回退。输入时效/相机同步/控制迟到容限仅在 mock 中放宽，生效值保存到 `race_config.json`。

超时结果会如实记为 `outcome=timeout, task_success=false`。mock 用于接口、录像、记录、接续和清理验证，不用于任务成功率、约束满足率或加速指标。

## 模型服务和 dry-run

在有 OpenPI 模型依赖的环境中先检查，再启动服务。下面两个命令使用同一个真实 checkpoint 目录：

```bash
RACE_PYTHON=/path/to/openpi/python scripts/python.sh -m race.server \
  --task flip --checkpoint /path/to/flip/49999 --candidates 4 --inspect
RACE_PYTHON=/path/to/openpi/python scripts/python.sh -m race.server \
  --task flip --checkpoint /path/to/flip/49999 --candidates 4 --port 8027
```

另一个终端使用模型服务和模拟机器人/相机：

```bash
scripts/python.sh -m race.run --task flip --mode dry-run \
  --endpoint ws://127.0.0.1:8027 --candidates 4 --duration 20
```

polish 使用 `--task polish` 和 polish checkpoint，其他流程相同。客户端和服务端候选数必须相同。

模型服务保持训练输入/输出变换、归一化资产和 10-step 随机解码，每次请求在同一观测上独立调用原策略 N 次。当前采用 **顺序采样**，没有实现论文的 GPU 批量 Best-of-N 优化；`race_timing.all_candidates_ms` 计入全部候选耗时。协议返回 `race_candidates[N,50,7]`，并保留等于首个候选的 `actions[50,7]` 兼容 ForceBench。默认 N=4 是部署初始设置，论文默认 N=16，可通过两端 `--candidates 16` 设置。客户端记录的是完整往返延迟。

旧 PTS/FreeSpeed 服务缺少 RACE 候选和解码声明，会在 ready 之前被拒绝。服务任务、训练配置、动作语义、15 Hz、50×7 输出和候选数都必须吻合。warmup 使用黑图/零位姿，其输出不会发给机器人。

## 真机入口

```bash
RACE_PYTHON=/path/to/robot/python scripts/python.sh -m race.run \
  --task flip --mode real --endpoint ws://MODEL_HOST:8027 \
  --candidates 4 --setup-id 0 --repeat-id 0 --duration 60
```

机器人 Python 需要 RACE 数值依赖、ForceBench 依赖及既有 `easyrobot`、`flexivrdk`、`pyrealsense2`。该命令会实际执行 ForceBench ready pose、相机启动、归零及 TCP 控制。本次实现只验证了 mock 和回环网络协议，尚未运行真机。

使用现有任务的坐标系、ready pose、工作空间、负载、控制模式和速度/加速度限制。驱动的 `tcp_velocity` 必须是基坐标系下的线速度和角速度 `[m/s,rad/s]`；物理机器人需核对 SDK 对此字段的定义。polish 中沿用的是原框架的笛卡尔刚度/阻尼和最大接触力配置，RACE 入口不增加力控动作或接触动力学模型。

## 执行语义与限制

1. 全程最多一个在途推理。图片拍摄时间用于查找对应状态和已经完成的指令 waypoint 数；回复到达后按该计数差丢弃候选前缀。这里的“完成”表示终点指令已经发出，不表示外部传感器确认实物到达。
2. 每个 waypoint 结束后读取实测 TCP 状态，再对剩余目标重规划。末端局部旋转坐标为 `Log(R_target R_current^-1)`，重建为 `Exp(r) R_current`，跨绝对轴角 ±π 分支不会生成接近 2π 的绕转。
3. 旋转按 `rotation_length_m=0.1` 转换为用于曲率评分的长度；这是一项明确的 TCP 迁移参数。约束在局部坐标求解，再采样检查实际平移/角速度和加速度范数。验证仍是有限采样检查，不能保证采样间的所有状态，也不包含关节力矩、IK 可达性或接触力约束。
4. 每次仅执行求解路径的第一段，精确发送该 waypoint 终点后增加计数。CPU 规划在线程运行，主事件循环继续采样与通信；规划期间驱动保持上一目标，规划耗时计入任务时间。默认控制频率来自 ForceBench（当前 100 Hz），此适配器不声称满足论文的 500 Hz 实时规划。
5. 不可控、数值验证失败或关闭 TOPP 时，执行下一个原频率 TCP 目标的线性平移/短弧旋转插值。必要时按速度上限延长一段时间；它不提供加速度或力矩可行性证书，驱动自身限制继续生效。所有回退原因单独记录。
6. 规划超时、规划起点漂移、观测过旧、非法候选、动作越界或 SDK 异常会结束 trial 并执行原有停止/清理。真实执行的这些限制不会按推理变慢自动放宽。`max_observation_age_s` 默认 2 秒，N 增大时应先测量延迟再选择实验配置。

`--no-tts` 固定选择首个候选；`--no-topp` 关闭重定时。两者写入方法名称和配置。它们是此 TCP 迁移版的消融，不自动等同于其他方法的官方 reference；对比时仍使用 PTS/FreeSpeed 自身基线入口。

## 记录、评分和对比

每次 trial 写入独立目录，已有非空目录不能覆盖：

- ForceBench：`run_manifest.json`、`runtime_metadata.json`、`execution_audit.jsonl`、相机视频和时间戳、`lowdim.h5`、`control.h5`。
- RACE：`race_config.json`、`race_warmup.json`、`race_events.jsonl`、每次实际推理的 `candidates_*.npz`。事件含请求编号、观测/进度、丢弃步数、候选评分、规划时间、起点状态、回退原因和清理错误。HDF5 的 `raw_action` 保存选择后的原始 50×7 候选，`tcp_target` 保存实际发送的控制目标。
- 评分：`trial_result.json`、可选 `trial_control.json` 和 `trial_score.json`，兼容 PTS/FreeSpeed 的 `trial-v1`。

任务计时从第一份真实任务观测之前开始，包含首次及后续推理、CPU 规划、等待和运动，排除 warmup、ready pose 和收尾编码时间。成功必须由操作员或独立 evaluator 明确确认；退出码 0、路径变快、超时都不是成功证据。

继承的 ForceBench `runtime_metadata.json.environment_mode` 描述配置中的平台类型，mock 仍可能显示 `realworld`；判断实际运行模式应以 `trial_result.json.mode`、`race_config.json.mode` 和 CSV 的 `mode` 列为准。

在 trial 运行期间给出明确判定，或停止后审核未评分结果：

```bash
scripts/python.sh -m race.trial signal artifacts/TRIAL \
  --outcome success --reason 'target face stable; criterion flip-v1' --evaluator operator-A
scripts/python.sh -m race.trial signal artifacts/POLISH_TRIAL \
  --outcome unscored --reason 'motion complete; surface review pending' --evaluator operator-A
scripts/python.sh -m race.trial score artifacts/POLISH_TRIAL \
  --success 0 --reason 'surface quality below criterion polish-v1' --evaluator reviewer-A
scripts/python.sh -m race.trial export artifacts/TRIAL artifacts/POLISH_TRIAL \
  --output artifacts/comparison.csv
```

`export` 也接受 PTS/FreeSpeed 的 trial 目录。需使用相同任务、模型、setup/repeat、成功/表面质量标准和计时协议，且分析时按 `mode` 区分 mock/dry-run/real。失败/超时保留在数据中，未评分 trial 拒绝导出，失败或超时不能事后改为成功。
