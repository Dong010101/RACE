# 接入策略与执行器

`RACEPlanner` 不依赖 PyTorch/JAX，只依赖策略返回反归一化的到达状态候选。模型本身可以在已有的训练/推理环境运行。

已实现的 flip/polish ForceBench 入口见 [DEPLOYMENT.md](DEPLOYMENT.md)。它是复用现有 TCP 模型和控制器的独立 `race_tcp` 迁移模式；下述关节空间接口保持原本的到达状态/力矩语义。

## 一次规划

```python
import numpy as np
from race import JointLimits, RACEConfig, RACEPlanner, RobotState

# inverse_dynamics 和以下实测/限值/预测数组由平台适配层提供。
planner = RACEPlanner(
    JointLimits(velocity=velocity_limits, torque=torque_limits),
    inverse_dynamics=inverse_dynamics,
    config=RACEConfig(policy_hz=20, planning_horizon=16),
)
plan = planner.plan(
    RobotState(measured_q, measured_qd),
    desired_joint_candidates,       # [B, H, D]
    gripper_candidates,             # [B, H, G]，可为 None
)
command = plan.sample(0.0)
```

`command` 给出 `q/qd/qdd/gripper`；平台可以用已有高增益关节跟踪器跟踪，或结合逆动力学前馈。不得把这里的关节数组送入笛卡尔位置接口。每次调用 `plan` 都使用接续时的实测状态。

## 异步策略循环

```python
from race.runtime import PolicyRunner

def sample_candidates(observation, num_candidates):
    # 通过模型原生 batch/噪声接口生成独立候选，并完成反归一化。
    # 单次噪声复制 N 份不会形成有效的 Best-of-N 搜索。
    prediction = reached_state_policy.sample(observation, num_candidates)
    return {"q": prediction.joints, "gripper": prediction.gripper}

with PolicyRunner(
    planner,
    sample_candidates,
    target_semantics="reached_joint_state",
    schedule="continuous",   # 仿真纯异步；lookahead 参考补充真机调度
) as runner:
    while task_is_running():
        # capture_snapshot 应同时返回同一时刻的观测、q、qd、单调时钟。
        observation, measured_state, timestamp = capture_snapshot()
        command = runner.step(timestamp, measured_state, observation)
        submit_reference_to_controller(command)
```

这是设备适配示意代码，不含相机或机器人连接。采样在后台线程运行；TOPP 计算在 `step()` 调用线程同步运行，因此本循环适合规划层，不能直接充当硬实时 servo。硬件系统还需要把规划计算期间的状态变化和轨迹切换时间接入自己的执行层。模型/网络适配器应设置自身超时，`close()` 会等待已启动推理退出。

`runner.events` 记录请求、返回、丢弃步数和接受状态；`runner.executor.plan` 保存当前规划，`completed` 为计划时序上的已完成 waypoint 数。低层误差可能使实际位置尚未精确到点，所以该计数不能作为任务成功标记。

如果平台已有自己的线程/进程调度，可以分别使用 `AsyncSampler`、`align_chunk` 和 `RecedingExecutor`。先调用 `advance()` 更新进度，再对新预测做 `poll()/install()`；不要用固定频率估算变速后的执行步数。

## 训练接入

1. 从原始示范中提取真实下一关节位置；需要保留每回合边界、相机时间和夹爪语义。
2. 使用 `race.data` 生成新的状态监督文件，重新计算目标统计，按新的 action dimension 配置策略。
3. 同时保留原指令模型作为 action-fast-forward 对照。状态模型用于 state-fast-forward、RACE 和消融。
4. 仿真协议为 Tp=32、Ta=16、训练 1000 epochs，每 50 epochs 用 50 次 rollout 做模型选择，最终每点 200 次 rollout；细节见 `paper_protocol.json`。缺失的架构/优化器参数需要在选定训练框架后明确记录。
5. RoboMimic 默认控制器动作空间不一定等于绝对关节空间。使用转换后的训练文件时，也需要匹配的关节状态执行/评估适配；不能把新标签原样送给原笛卡尔控制器。

本版提供训练数据转换和策略接口，没有安装 Diffusion Policy 训练仓库、训练模型或启动 GPU 作业。
