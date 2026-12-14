# YOLOv10 Vehicle Pose · 车辆检测与关键点定位

在 [YOLOv10](https://github.com/THU-MIG/yolov10) 上加入车辆关键点预测。输入一张图，模型输出车辆位置和关键点。接口保留 14 个点，每个点含横坐标、纵坐标和可见性；本次 CarFusion 标注只有 13 个点可以训练和评价。

- **没有 GPU 或数据**：先做下方的[合成样本检查](#快速开始)，验证转换、划分和预览逻辑。
- **想复现结果**：按[完整指南](README_VEHICLE_POSE.md)准备授权数据，使用已有权重验证，或分阶段训练。
- **只看实验**：从[验收结论](reports/09_final_acceptance.md)、[指标明细](reports/evaluation/carfusion_baseline_best_metrics.json)和[可视化样本](reports/visualization/review_boxfix/)开始。

## 结果概览

训练环境为 WSL2 + RTX 3090 Ti，YOLOv10n Vehicle Pose，`imgsz=640`、`batch=16`、200 epochs。

| 指标 | 结果 |
|---|---:|
| 验证集 | 3,606 images / 11,569 instances |
| Box mAP50 / mAP50-95 | 0.818 / 0.665 |
| Pose mAP50 / mAP50-95 | 0.765 / 0.515 |
| PCK@0.05 / PCK@0.10 | 0.6686 / 0.8525 |
| NME | 0.05960 |
| E 盘到 WSL ext4 端到端延迟 | 60.10 → 16.63 ms |
| 端到端平均延迟之比 | 3.61×，更换数据存储位置，未改网络 |

**怎么读这些数字？** 车辆框和标注框先一对一匹配，再统计 124,325 个有效关键点。以标注框长边的 5% 为容限，66.86% 的点落在容限内。这个比例不包括没有配对的车辆，不能当作车辆检出率。Pose mAP 是本工程的辅助指标，不是统一标准的车辆关键点成绩。

![训练曲线](reports/training/final_assets/results.png)

## 系统流程

```mermaid
flowchart LR
    A[CarFusion 授权数据] --> B[转换与质量检查]
    B --> C[Smoke 测试]
    C --> D[32 图 Overfit]
    D --> E[200 Epoch Baseline]
    E --> F[指标评估]
    F --> G[固定样本可视化门禁]
    G --> H[端到端 Benchmark]
    H --> I[WSL ext4 性能优化]
    I --> J[报告与部门分享]
```

训练按短跑检查、小样本过拟合、全量训练三个阶段推进。一次训练中断后从已有权重恢复，过程见[基线记录](reports/training/06_baseline_report.md)。

## 主要改动

- 原生 `14×3` 车辆关键点 Pose Head。
- 保留 YOLOv10 one-to-many / one-to-one 双分配训练语义。
- 推理使用 one-to-one NMS-free 路径。
- CarFusion 确定性转换、分组切分、异常 bbox 策略与可视化质检。
- PCK、NME、可见/遮挡、单关键点及车辆尺度分组指标。
- 测试先行修复 predictor 的 `xywh → xyxy` 框缩放问题。
- PyTorch model-only、端到端 benchmark 与 profiler。
- 独立 WSL ext4 数据暂存方案，不修改 baseline 代码、权重或结果。

## 快速开始

以下命令适用于 Linux 或 WSL2 的 Bash。只测试数据处理逻辑，无需 CarFusion 原图、预训练权重或 GPU。

```bash
git clone https://github.com/Caius-Lu/yolov10-vehicle-pose.git
cd yolov10-vehicle-pose
python3 -m venv .venv-check
.venv-check/bin/python -m pip install pytest Pillow
.venv-check/bin/python -m pytest --noconftest -q tests/test_carfusion_pipeline.py
```

这个[合成数据测试文件](tests/test_carfusion_pipeline.py)单独运行时绕过仓库通用的测试初始化。它不验证模型精度、权重或数据授权。训练使用另一套 `.venv`，见[完整环境说明](README_VEHICLE_POSE.md)。仓库默认依赖版本和[历史 GPU 实验环境](reports/bootstrap/01_bootstrap_report.md)有差异，不能混为一次复现。

## 数据、训练和验证

| 目标 | 操作 | 验收依据 |
| --- | --- | --- |
| 准备数据 | 按[复现指南](README_VEHICLE_POSE.md)设置自己的归档及解压路径，或者从已解压目录转换 | `conversion_summary.json` 为 `READY`，核对[数据划分](docs/dataset.md)与标注预览 |
| 验证已有模型 | 选择 `outputs/baseline_weights/best.pt`，用本地验证集运行 `yolo pose val` | 本次验证目录生成 `matched_pose_pairs.json` 和 `vehicle_pose_metrics.json` |
| 自己训练 | 以 `weights/yolov10n.pt` 为预训练起点，先短跑，再过拟合 32 张图片，最后训练全量 | 核对每一步日志、曲线与预测图，中断时只用本轮实际产生的 `last.pt` 续训 |

请自行取得数据授权，不要提交原始数据、私密下载地址或访问凭据。仓库含训练与评估材料，不代表获得数据再分发权限。只加载可信的模型文件。

![宽图上的车辆框与关键点验收示例](reports/visualization/review_boxfix/4_30728.jpg)

## 性能测量

固定模型、100 张图片和单张推理，比较两种文件位置。每组 3 轮，每轮 1,000 次。端到端平均耗时从 [挂载盘的 60.10 ms](reports/benchmark/carfusion_baseline_best_boxfix_e2e.json) 降到 [WSL 本地的 16.63 ms](reports/optimization/carfusion_wsl_local_e2e.json)。计时从输入 JPEG 路径到模型返回解析后的结果，包含读图；这个差值不能解释为神经网络本身加速了 3.61 倍。

[性能建议](reports/optimization/08_final_recommendation.md)保留了存储位置与蒸馏的对比。[复现指南](README_VEHICLE_POSE.md)列出测速必需的图片清单、独立输出目录和检查步骤。

### 可选研究：结构化剪枝 + 恢复蒸馏

仓库新增了独立、默认不启用的结构化剪枝方案。它从 640 baseline 复制学生，物理删除保守通道，再用原模型作冻结教师恢复精度；不会覆盖 baseline。是否采用必须同时通过参数量、完整验证集、固定 100 图可视化和同机 FP16 latency 门禁，蒸馏精度恢复本身不等于部署加速。

```bash
.venv/bin/python -m pip install --no-deps -r requirements-pruning.txt
.venv/bin/python scripts/prune_vehicle_pose.py --pruning-ratio 0.15 --device cuda
.venv/bin/python scripts/train_pose_pruned_distillation.py --config configs/pose_prune_distill.yaml
```

具体实现、实验梯度和止损边界见 [docs/pruning_distillation.md](docs/pruning_distillation.md)。当前只交付代码与轻量测试，没有运行新的完整训练，也没有新增精度/耗时结论。

## 完整环境下的回归检查

```bash
DEVICE=cuda:0 IMGSZ=640 scripts/validate_project.sh
```

[历史验收记录](reports/09_final_acceptance.md)中的 Vehicle Pose 回归结果为 9/9；这是当时的测试集，不是上方合成检查的计数。当前脚本见 [validate_project.sh](scripts/validate_project.sh)，测试文件见 [tests](tests)。

## 文档与分享材料

- [完整项目用法](README_VEHICLE_POSE.md)
- [系统架构](docs/architecture.md)
- [训练说明](docs/training.md)
- [评估说明](docs/evaluation.md)
- [性能优化说明](docs/optimization.md)
- [结构化剪枝与恢复蒸馏方案](docs/pruning_distillation.md)
- [Codex 构建训练系统部门分享底稿](docs/部门分享_从YOLOv10到车辆关键点训练系统.md)
- [最终版 PPT](outputs/Codex构建YOLOPose训练系统_部门分享_最终版.pptx)
- [完整演讲稿](outputs/Codex构建YOLOPose训练系统_完整演讲稿.md)
- [Codex 提示词压缩包](yolov10_vehicle_pose_codex_prompts.zip)

## 已知数据边界

模型接口保持 `14×3`，但当前 CarFusion 源数据中关键点索引 13 在全部 62,434 个实例里可见性均为 0，因此只有 13 个点具备有效监督和评估证据。完整左右语义映射确认前，训练保持 `fliplr=0.0`。

## 上游与许可证

本项目基于 [YOLOv10](https://github.com/THU-MIG/yolov10) 和 Ultralytics 代码扩展。仓库代码许可见 [GNU AGPL v3](LICENSE)。CarFusion 数据与第三方材料的授权须单独核对。
