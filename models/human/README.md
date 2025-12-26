# 人体/航天服（参数化简化模型）

本目录提供一个**参数化的人体+航天服外形**简化模型，用于：
- 与机械臂的**自碰撞/人体碰撞**检测
- 递送工具任务的可达性评估（后续）

当前版本采用 MuJoCo 原生 `capsule`/`sphere` 几何体组合（非真实高精度网格），优点是速度快、可调参数明确、适合作为优化阶段的碰撞约束。

## 生成
```bash
PYTHONPATH=src env/bin/python scripts/gen_astronaut_mjcf.py \
  --config models/human/astronaut_default.json \
  --out generated/astronaut.xml
```

## 可视化
```bash
./scripts/visualize.sh generated/astronaut.xml
```

如果当前环境没有 X11/显示器（比如远程/容器），可以用离屏渲染输出帧（PPM）：
```bash
PYTHONPATH=src env/bin/python scripts/render_offscreen.py generated/astronaut.xml --egl --frames 120 --out-dir generated/astronaut_frames
```
