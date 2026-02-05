# 使用说明

本项目提供一个可复用的摄影测量验证流水线，用于计算手动 SfM 位姿、导入 RealityScan 导出的外参，并进行相似变换对齐与可视化输出。

## 1. 环境依赖

建议使用 Python 3.10+，并安装以下依赖：

```bash
pip install opencv-python numpy matplotlib
```

如需更高性能与 SIFT 支持，请确保 OpenCV 版本包含 `SIFT_create`。

## 2. 运行方式

### 2.1 仅手动位姿重建

```bash
python run_pipeline.py \
  --images ./data/images \
  --calibration ./data/calibration \
  --chessboard-rows 6 \
  --chessboard-cols 9 \
  --square-size 0.025 \
  --out ./outputs
```

### 2.2 使用已有内参

```bash
python run_pipeline.py \
  --images ./data/images \
  --intrinsics ./outputs/intrinsics.json \
  --out ./outputs
```

### 2.3 对齐 RealityScan 位姿

```bash
python run_pipeline.py \
  --images ./data/images \
  --intrinsics ./outputs/intrinsics.json \
  --rs-csv ./data/registrations.csv \
  --out ./outputs
```

## 3. 输出目录结构

运行完成后，输出目录包含：

```
outputs/
  intrinsics.json
  poses_manual.json
  poses_manual_aligned.json
  poses_rs.csv
  alignment.json
  matches/
    match_000.png
  plots/
    reprojection_error.png
    camera_poses_3d.png
```

### 说明

- `intrinsics.json`：相机内参矩阵 K 与畸变参数。
- `poses_manual.json`：手动计算的绝对位姿。
- `poses_manual_aligned.json`：对齐后的手动位姿。
- `poses_rs.csv`：从 RealityScan 导出并解析的相机中心坐标。
- `alignment.json`：相似变换参数与对齐误差指标。
- `matches/`：匹配可视化图。
- `plots/`：重投影误差与 3D 轨迹对比图。

## 4. 常见问题

### 4.1 找不到棋盘格

请确认棋盘格行列数与实际图像一致，并确保图像清晰、角点可见。

### 4.2 RealityScan CSV 解析失败

RealityScan 导出的 CSV 版本差异较大，若解析失败，请检查 CSV 是否包含以下任意字段：

- 图像列：`image_name` / `filename`
- 外参列：`r00..r22` 与 `tx ty tz`

若不一致，可自行在 CSV 中调整列名。
