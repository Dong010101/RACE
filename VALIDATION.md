# 本地验证记录

验证日期：2026-12-01（Asia/Shanghai）。环境为本目录 `.venv`，Python 3.11.17；数值依赖 NumPy 1.26.4、SciPy 1.17.1、TOPPRA 0.6.3，MuJoCo 3.17.0。完整版本见 `requirements-lock.txt`。

## 已执行

```bash
.venv/bin/python -m pytest -q
# 28 passed in 0.59s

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
