# RACE MuJoCo 资产

`race7.xml` 是 RACE CPU 仿真 harness 使用的最小 7 关节资产。它包含一个固定桌面、一个可视化目标、一个自由物体和 `joint1` 到 `joint7` 七个旋转关节。七个位置执行器接收绝对关节位置目标，`MujocoDynamics` 使用同一个模型计算逆动力学力矩。

这个资产服务于规划器和执行时序复现。RoboMimic 的四个任务数据保存在 `assets/robomimic/`，数据下载和校验由 `scripts/setup_sim.py` 完成。
