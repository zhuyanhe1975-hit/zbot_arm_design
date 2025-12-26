# zbot_arm_design

构型优化设计软件（v0.1 起步版）：基于 ZBOT 1-DoF 模块的离散连接方位搜索，生成 N=6 串联机械臂的 MJCF，并为后续 workspace / 灵巧度 / 奇异性指标与优化算法预留接口。

## 快速开始

### 1) 生成一条 6 模块链（5 个连接旋转）
```bash
PYTHONPATH=src python3 -m zbot_arm_design generate \
  --base models/zbot/ZBot.xml \
  --n 6 \
  --rotations 0,90,180,270,0 \
  --out generated/arm.xml
```

说明：
- `--rotations` 是相邻模块连接处绕连接面法线的离散旋转（度），可取 `0/90/180/270`。
- 生成的 MJCF 会复用 `models/zbot/` 下的 mesh 资源引用路径。

也可使用配置文件：
```bash
PYTHONPATH=src python3 -m zbot_arm_design generate --config configs/example_arm6.json --out generated/arm.xml
```

### 2) （可选）检查输出 XML 是否可解析
```bash
PYTHONPATH=src python3 -m zbot_arm_design check --xml generated/arm.xml
```

## replicate 模板（scene.xml）链式拼装 Demo
`models/zbot/scene.xml` 使用 MuJoCo 的 `<replicate>` 做了 6 模块复制，但各模块彼此独立。为了表达“0-5 模块父子链式关系（ma_{i+1} 挂在 mb_i）”，可使用：

```bash
PYTHONPATH=src python3 -m zbot_arm_design generate-scene-chain \
  --scene models/zbot/scene.xml \
  --rotations 0,90,180,270,0 \
  --out generated/scene_chain.xml
```

也可直接运行脚本（可选 `--load` 尝试用 mujoco python 加载）：
```bash
PYTHONPATH=src python3 scripts/demo_chain_from_scene.py --rotations 0,90,180,270,0 --out generated/scene_chain.xml
```

## workspace 评估（随机采样 + 体素体积）
需要你的虚拟环境里已安装 `mujoco`（以及其依赖）。评估会随机采样 6 个关节角，读取末端 `ee_site_5` 的位置点云，并用体素计数估计体积：

```bash
./scripts/eval_workspace.sh 0,90,180,270,0 5000 0.02
```

默认行为：
- 采样优先使用 MJCF 里每个关节的 `range`（转成 MuJoCo 内部弧度范围），并拒绝任何 `data.ncon > 0` 的自碰撞样本。
- 如需忽略关节范围：使用 `PYTHONPATH=src python3 -m zbot_arm_design eval-workspace --no-joint-ranges ...`
- 如需不拒绝碰撞样本：使用 `... --allow-collisions`

## 文档
- 任务描述：`TASK.md`

## OMPL 规划（机械臂 vs 人体避碰）
使用 OMPL-Python 做关节空间规划，状态有效性由 MuJoCo 碰撞检测提供（规划时仅对“机械臂 vs 人体”应用安全距离 `d_safe`，实现方式为把人体碰撞几何按 `d_safe` 膨胀后生成规划用场景）。

```bash
FORCE_VIEWER=1 ./scripts/plan_and_play_ompl.sh configs/ompl_plan_example.json
```

说明：
- `configs/ompl_plan_example.json` 的 `target.mask6` 控制目标误差维度（6D：`[x,y,z,rx,ry,rz]`），`orientation_scale_m_per_rad` 把姿态误差（rad）映射到“等效米”，与位置误差同一量纲。
- `configs/ompl_plan_example.json` 可选启用 `redundancy`（更远离人体）与 `posture`（更圆润/少折线）作为 OMPL 优化目标；启用时会使用优化型规划器（RRT*）。
- viewer 中会显示 `handoff_target_frame`（目标位姿坐标轴）与 `ee_mocap_frame`（末端 `ee_site_5` 的实时位姿坐标轴）。

## 笛卡尔直线 + 连续 IK（不绕障，失败即报错）
按你的 handoff 需求：末端在笛卡尔空间沿直线插值（位置），姿态只在 `mask6[3:6]` 有效时插值；每个插值点用 MuJoCo Jacobian 做连续 IK，并用 MuJoCo 碰撞检测（含人体 `d_safe` 膨胀）做约束；任一插值点不可达/碰撞就直接报错退出。

```bash
FORCE_VIEWER=1 ./scripts/plan_and_play_cartesian_ik.sh configs/cartesian_ik_plan_example.json
```
8 模块（全 180° 连接）示例：
```bash
FORCE_VIEWER=1 ./scripts/plan_and_play_cartesian_ik.sh configs/cartesian_ik_plan_example_8.json
```

姿态建议：
- 如果你对 `euler_deg` 的旋转顺序不确定，推荐直接在 config 里用 `target.xaxis` + `target.zaxis` 指定目标坐标系（更直观，也避免欧拉角奇异）。`euler_deg` 与 `xaxis/zaxis` 二选一即可。
- `euler_deg` 约定：与 MJCF 一致，表示 intrinsic XYZ（等价于矩阵 `R = Rz * Ry * Rx`）。

调试工具：
```bash
PYTHONPATH=src ./env/bin/python scripts/inspect_frames.py --config configs/cartesian_ik_plan_example.json
```

## Live 编辑目标（保存 JSON 即运动）
打开 viewer 后，直接编辑并保存 `configs/cartesian_ik_plan_example.json` 的 `target.pos` / `target.euler_deg`（或 `target.xaxis/zaxis`）/ `target.mask6`，机械臂会中断当前运动并重新规划，然后朝新目标移动（失败会在终端打印原因并停在原位）。

```bash
./scripts/live_cartesian_ik_viewer.sh configs/cartesian_ik_plan_example.json
```

路径点可视化：
- live 模式会把当前规划的 waypoints（末端位置）以小球显示，并在每次重规划时清除上一次的点集。
- 配置项：`visualization.waypoints.count / radius_m / rgba`（见 `configs/cartesian_ik_plan_example_8.json`）。

避障（推荐用于 8 模块冗余臂）：
- 在 `planner.mode="ompl"` 时，live 模式会调用 OMPL 生成一条绕障无碰撞路径（子进程运行 `scripts/plan_ompl_handoff.py`，避免 OMPL-Python 进程内崩溃问题）。
- 示例配置：`configs/live_ompl_example_8.json`
