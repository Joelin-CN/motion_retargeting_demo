# 六/七自由度机械臂运动学与控制系统实施计划

**执行状态：** 计划已批准，按以下顺序实施；每个阶段均需在 `RL` 环境通过相关测试后提交并推送。

**Goal:** 交付同时支持 6 轴和 7 轴机械臂的运动学与控制系统，并通过 MuJoCo 交叉验证全部验收指标。

**Architecture:** NumPy 通用串联链负责运动学、轨迹、重力补偿和阻抗控制；JSON 配置同时生成 MuJoCo 模型；MuJoCo 只作为独立验证器和被控对象。

**Tech Stack:** Python 3.11 (conda `RL`), NumPy, MuJoCo, pytest；SciPy 仅作测试参照。

## Global Constraints

- SI 单位、弧度接口、世界系 z 向上、主动旋转、四元数 `[w,x,y,z]`。
- Euler 大写为内旋、小写为外旋，支持 24 种序列；万向锁时第三个角为零。
- 保留现有 C++ 代码和 CMake 构建，不修改既有文件。
- 不创建 `.venv`，不升级 conda `RL` 环境已有依赖；使用 `pip install -e . --no-deps` 安装本项目。
- 每个里程碑先在本地运行相关测试，再提交并推送到 `origin/main`。
- 验收门槛固定；不通过时修复实现，不放宽测试。

## 实施阶段

- [x] **阶段 1：文档与决定**
  - 新增 `docs/architecture.md`、`docs/validation_protocol.md` 和本计划。
  - 提交信息：`docs: record architecture and validation protocol`。
  - 验收：文档互相一致，提交并推送成功。

- [x] **阶段 2：项目脚手架与数学基础**
  - 新增 `pyproject.toml`、`src/armcontrol/__init__.py`、`src/armcontrol/math3d.py` 及数学测试。
  - `math3d` 提供 Euler/矩阵/四元数转换、`so3_exp`、`so3_log` 和不可变 `SE3`。
  - 先写测试：往返、万向锁、非法输入、SE(3) 运算。
  - 提交信息：`feat: add SO(3)/SE(3) math foundation`。
  - 验收：`RL` 环境下数学测试通过。

- [x] **阶段 3：机器人模型、FK 与 Jacobian**
  - 新增 `src/armcontrol/model.py`、`src/armcontrol/kinematics.py`、两个机器人 JSON 配置和测试。
  - 通用 n 转动关节串联链；`arm6`、`arm7` 仅由配置区分。
  - 实现 FK、连杆位姿、几何 Jacobian、奇异指标，并在两种模型上用中心差分验证。
  - 提交信息：`feat: add serial arm models, FK and Jacobian`。
  - 验收：FK 组合性质、Jacobian 有限差分、配置错误处理测试通过。

- [x] **阶段 4：MuJoCo 交叉验证**
  - 新增 `src/armcontrol/mujoco_backend.py`、生成脚本、生成的 MJCF 和验收/性能测试。
  - 每个模型 10,000 组 FK 对比 MuJoCo；Jacobian 与有限差分对比；记录性能。
  - 提交信息：`feat: validate kinematics against MuJoCo`。
  - 验收：FK 最大位置误差 < 0.1 mm；10,000 组/模型；本库 FK 10,000 次 < 10 s。

- [x] **阶段 5：数值 IK**
  - 新增 `src/armcontrol/ik.py`、IK 单元和验收测试。
  - 自适应阻尼最小二乘、Jacobian 奇异值、步长限制、限位、7 轴零空间、固定种子重启。
  - 每个模型 300 个可达目标，成功标准为位置 ≤ 1 mm、姿态 ≤ 0.01 rad、满足限位。
  - 提交信息：`feat: add numerical IK with singularity handling`。
  - 验收：成功率 > 95%；不可达与奇异场景行为正确。

- [x] **阶段 6：轨迹规划**
  - 新增 `src/armcontrol/trajectories.py` 和测试。
  - 关节空间三次、五次、minimum jerk；笛卡尔直线与圆弧；位置/弧参数时间律；姿态 SLERP；解析速度和角速度。
  - 提交信息：`feat: add joint and Cartesian trajectory planners`。
  - 验收：边界条件、连续性、弧线几何、姿态最短路径和非法输入测试通过。

- [x] **阶段 7：重力补偿**
  - 新增 `src/armcontrol/dynamics.py` 和 MuJoCo 校验测试。
  - 通过各连杆质心雅可比计算静止保持力矩；对比 MuJoCo `qfrc_bias`（保持力矩与偏置力同号）。
  - 每个模型 1,000 个位形，最大误差 < 1e-5 N·m。
  - 提交信息：`feat: add gravity compensation`。
  - 验收：单元测试和 1,000 组交叉验证通过。

- [x] **阶段 8：阻抗控制与闭环仿真**
  - 新增 `src/armcontrol/control.py`、`configs/control/impedance.json` 和仿真测试。
  - 控制器组合重力补偿、平移/旋转阻抗、7 轴零空间和力矩饱和诊断。
  - 每个模型跟踪 2 s 直线参考，控制/仿真周期 1 ms，位置 RMSE < 5 mm。
  - 提交信息：`feat: add Cartesian impedance control`。
  - 验收：控制器单元测试和两模型闭环 RMSE 通过。

- [x] **阶段 9：报告与收尾**
  - 新增 `scripts/validate.py`、`docs/validation_report.md`，更新 `README.md`。
  - 运行全量 pytest、生成实际验收报告并提交。
  - 提交信息：`docs: publish validation report and usage`。
  - 验收：所有功能均有对应实现/测试/文档；报告中的门槛全部通过；工作区干净且远端同步。

## 风险与处理

- 万向锁：固定第三角为零并在测试中锁定。
- IK 奇异：自适应阻尼和步长限制；奇异与不可达以可测试结果表示。
- MuJoCo 与自研模型不一致：同一配置生成，用 10,000 组位姿和重力测试发现漂移。
- 跟踪误差：在固定力矩限位内调整阻抗参数和轨迹任务条件；不得通过放宽 RMSE 门槛通过。
- 推送失败：暂停后续阶段并报告，不声称已同步。
