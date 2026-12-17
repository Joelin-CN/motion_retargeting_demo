# 六/七自由度机械臂运动学与控制系统

一个可复用的串联机械臂运动学与控制库，当前实现面向 6 轴和 7 轴转动关节、固定基座机械臂。核心代码只依赖 NumPy；MuJoCo 用于独立建模校验和闭环被控对象，SciPy 只用于单元测试的独立参照。

项目原有一份 C++17 正运动学教学示例，现已完整保留为 legacy；新的运动学、规划和控制实现位于独立 Python 包 `armcontrol` 中。

## 功能清单

- [x] 旋转矩阵、四元数、欧拉角互转（四元数 `[w,x,y,z]`，支持 24 种 Euler 序列约定）
- [x] 齐次变换 `SE3`、复合、求逆、点和点集变换
- [x] 正运动学 FK：通用 n 转动关节串联链，输出末端位姿和全部连杆位姿
- [x] 数值逆运动学 IK：自适应阻尼最小二乘、线搜索、限位、7 轴零空间和多初值重启
- [x] 几何 Jacobian：世界坐标系 `[线速度; 角速度]`，与中心有限差分交叉验证
- [x] 奇异点处理：奇异值、可操作度、条件数；IK 在奇异附近自动增加阻尼
- [x] 关节空间插值：三次、五次和 minimum-jerk 时间律，输出位置、速度、加速度
- [x] 笛卡尔空间轨迹规划：直线和圆弧、四元数 SLERP 姿态、线速度和角速度
- [x] 重力补偿：基于各连杆质心 Jacobian 的静止保持力矩
- [x] 笛卡尔阻抗控制：平移/旋转刚度阻尼、重力补偿、力矩限位和 7 轴零空间姿态项
- [x] MuJoCo 仿真验证：配置驱动生成 MJCF，FK、重力、闭环跟踪分别校核
- [x] 单元测试与性能测试：固定种子验收门槛、10,000 组随机构型、性能预算

## 验收结果

固定种子验收全部通过，详细数据见 [docs/validation_report.md](docs/validation_report.md)，规则见 [docs/validation_protocol.md](docs/validation_protocol.md)。以下为报告摘要：

| 指标 | arm6 | arm7 | 目标 |
|---|---|---|---|
| FK 最大位置误差（每个模型 10,000 组） | 4.8e-13 mm | 5.2e-13 mm | < 0.1 mm |
| Jacobian 有限差分最大误差（1,000 组） | 2.7e-10 | 2.8e-10 | < 1e-5 |
| IK 成功率（300 个可达目标） | 300/300 | 300/300 | > 95% |
| IK 成功解最大位置误差 | 0.148 mm | 0.100 mm | ≤ 1 mm |
| IK 成功解最大姿态误差 | 5.96e-4 rad | 7.07e-4 rad | ≤ 0.01 rad |
| 重力补偿最大误差（1,000 组） | 2.1e-14 N·m | 2.1e-14 N·m | < 1e-5 N·m |
| 轨迹跟踪位置 RMSE（2 s，1 ms 周期） | 0.364 mm | 0.198 mm | < 5 mm |
| 10,000 次本库 FK 耗时 | 1.908 s | 1.412 s | < 10 s |

IK 的严格收敛数（位置 ≤ 0.1 mm、姿态 ≤ 0.001 rad）为 arm6 299/300、arm7 300/300；表中的成功率按验收口径（位置 ≤ 1 mm、姿态 ≤ 0.01 rad、满足限位）计算。两个模型的闭环跟踪均为 0 个饱和步。

## 环境与安装

验收环境为 conda 环境 `RL`，实测版本：Python 3.11.15、NumPy 2.4.6、SciPy 1.17.1、MuJoCo 3.11.0、pytest 9.1.1。

```powershell
conda activate RL
python -m pip install -e . --no-deps
```

`--no-deps` 表示复用已经装好的依赖，不升级环境中的 NumPy、SciPy、MuJoCo 等包。全新环境可以用 `python -m pip install -e ".[dev]"` 安装所需依赖；仓库本身不需要 `.venv`。

## 快速使用

```python
from armcontrol import SerialArm, fk, geometric_jacobian, singularity_report

arm = SerialArm.from_json("configs/robots/arm7.json")
pose = fk(arm, arm.home)
jacobian = geometric_jacobian(arm, arm.home)
info = singularity_report(arm, arm.home)
```

数值 IK：

```python
from armcontrol import fk, solve_ik

target = fk(arm, arm.tracking_goal_q)
result = solve_ik(arm, target, q0=arm.home, restarts=31, seed=3003)
print(result.success, result.position_error, result.orientation_error)
```

阻抗控制与 MuJoCo 闭环验证：

```python
from armcontrol.control import load_impedance_configs
from armcontrol.validation import simulate_tracking

configs = load_impedance_configs("configs/control/impedance.json")
result = simulate_tracking(arm, configs["arm7"])
print(result.rmse_position, result.max_position_error, result.saturated_steps)
```

关节空间和笛卡尔空间轨迹：

```python
from armcontrol import (
    fk,
    plan_cartesian_arc,
    plan_cartesian_line,
    plan_joint_trajectory,
)

joint_trajectory = plan_joint_trajectory(
    arm.home, arm.tracking_goal_q, duration=2.0, dt=0.01
)
linear = plan_cartesian_line(fk(arm, arm.home), fk(arm, arm.tracking_goal_q), 2.0, 0.001)
```

## 运行测试

```powershell
# 全量：单元、验收和性能测试
python -m pytest -q

# 只跑快速单元测试
python -m pytest -q -m "not acceptance and not performance"

# 运行固定验收并生成 JSON/Markdown 报告
python scripts/validate.py --docs-report docs/validation_report.md

# 从机器人配置重新生成 MJCF 资产
python scripts/export_mujoco.py
```

当前全量测试为 249 项全部通过。验收测试带 `acceptance` 标记，性能测试带 `performance` 标记；快速单元测试不依赖 MuJoCo 的数值验收结果。

## 项目结构

```text
src/armcontrol/
  math3d.py          旋转矩阵、四元数、Euler、SO(3) 指数/对数、SE3
  model.py           机器人配置加载、校验、关节和连杆描述
  kinematics.py      FK、几何 Jacobian、奇异指标
  ik.py              数值 IK
  trajectories.py    关节/笛卡尔轨迹与时间律
  dynamics.py        重力补偿
  control.py         笛卡尔阻抗控制
  mujoco_backend.py  MJCF 生成和 MuJoCo 适配器
  validation.py      验收采样、基准测试、闭环仿真
configs/robots/      arm6.json、arm7.json，运动学、惯量、home 和跟踪目标
configs/control/     impedance.json，各机械臂的阻抗参数
assets/robots/       由配置生成的 arm6.xml、arm7.xml
tests/               单元、验收和性能测试
scripts/             export_mujoco.py、validate.py
docs/                架构、验收规范和验收报告
experiments/         validate.py 生成的验收数据
```

`arm6` 是三自由度定位臂加球形腕；`arm7` 是带冗余肩臂和球形腕的 7 轴臂。两者都由 JSON 描述，运动学、重力计算和 MJCF 来自同一份配置，测试会检查生成文件与配置的一致性。

## 约定与边界

- SI 单位；接口角度使用弧度；世界系 z 向上，重力为 `[0, 0, -9.81]`。
- 四元数顺序为 `[w, x, y, z]`；旋转采用主动旋转约定。
- Euler 大写序列为内旋，小写为外旋，支持全部 24 种序列；万向锁时第三个角为零。
- `quintic` 与 `min_jerk` 在两端静止条件下使用同一条标准五次时间律。
- 当前范围不包括碰撞检测、避障、接触动力学、完整逆动力学、硬件驱动、ROS/Gazebo 和动作重定向。机械臂基座固定，MuJoCo 模型的几何体不参与接触。

更多设计说明见 [docs/architecture.md](docs/architecture.md)。

## Legacy C++

原仓库中的 C++17 正运动学示例、CMake 配置和学习日志保持不变，仍可按原方式构建：

```powershell
cmake -S . -B build
cmake --build build
```

该示例不属于新 Python 包的验收范围。
