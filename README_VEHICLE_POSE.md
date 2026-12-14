# YOLOv10 Vehicle Pose · 复现指南

只核对项目结构时，先跑[合成数据测试](README.md#快速开始)，不必下载数据或加载模型。下文是 Linux / WSL2 上的完整流程，假设当前目录为仓库根目录。训练与评估只使用有权使用的数据和可信权重。

## 1. 选择运行环境

不要从上游 YOLOv10 仓库开始，上游没有这里的车辆关键点扩展。还没有本仓库时：

```bash
git clone https://github.com/Caius-Lu/yolov10-vehicle-pose.git
cd yolov10-vehicle-pose
```

[历史环境记录](reports/bootstrap/01_bootstrap_report.md)使用 Python 3.10.12、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124 和 NumPy 1.26.4；[requirements.txt](requirements.txt) 另固定了 PyTorch 2.0.1、torchvision 0.15.2。两者不是同一环境。若机器上已有匹配的 CUDA 环境，先核对差异，不要直接用旧依赖清单覆盖。

以下是从仓库依赖清单新建环境的路径，不是历史基准环境的精确复刻。请使用单独的工作副本，并保证 `.venv` 是新的。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e . pytest
python -m pip check
python -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), ultralytics.__file__)"
```

核对导入的 `ultralytics` 来自这个工作副本。下文的 `device=0` 假定第 1 张 GPU 可用；GPU 不可用时先停在数据检查，不要把 CPU 时间与历史 GPU 结果直接比较。

## 2. 检查权重

[权重目录](weights/)中的 `yolov10n.pt` 是预训练起点；[已训练的车辆模型](outputs/baseline_weights/)中 `best.pt` 用于验证，`last.pt` 是历史训练状态。仓库已有这些文件，无需先覆盖下载。

```bash
sha256sum weights/yolov10n.pt
```

[原始记录](reports/bootstrap/01_bootstrap_report.md)中的预训练文件 SHA-256 为 `61b91ffc99b284792dca49bf40216945833cc2a515e1a742954e6e9327cfc19e`。此值只对应预训练文件。来源不明或校验不符的权重不要加载。

## 3. 准备 CarFusion

先取得数据使用授权。原始数据和私密下载地址不包含在本指南中。转换依赖两份关键点标注、相应图像及正确目录层级；详细划分见 [docs/dataset.md](docs/dataset.md)。以下两种方式 **只选一种**。转换会在仓库内生成清单、预览和配置，建议使用干净工作副本，避免覆盖已有实验。

**A. 持有与项目对应的双层归档。** 先把下面的两个示例路径换成真实绝对路径。第二个目录中不应已有解压结果。[解包脚本](scripts/extract_carfusion_remote.sh)校验 SHA-256，并检查外层归档中的 `CarFusion/carfusion.tar`。若校验不符，停止并核对来源与版本。

```bash
export CARFUSION_ARCHIVE="$HOME/data/CarFusion/raw/CarFusion.tar.gz.00"
export CARFUSION_EXTRACTED="$HOME/data/CarFusion/extracted"
scripts/run_carfusion_pipeline.sh
```

**B. 已经解压。** 将 `SOURCE` 改为同时含有 `annotations/`、`train/`、`test/` 的目录，不要重复解包。从转换开始，顺序执行：

```bash
SOURCE="$HOME/data/CarFusion/extracted/carfusion"
.venv/bin/python scripts/prepare_carfusion_coco.py \
  --train-json "$SOURCE/annotations/car_keypoints_train.json" \
  --test-json "$SOURCE/annotations/car_keypoints_test.json" \
  --output datasets/CarFusion/coco/car_keypoints_all.json
.venv/bin/python scripts/convert_carfusion.py \
  --coco-json datasets/CarFusion/coco/car_keypoints_all.json \
  --images-root "$SOURCE" --output datasets/CarFusion/yolo_pose \
  --seed 0 --invalid-bbox-policy drop --fixed-test-group car_penn
.venv/bin/python scripts/check_carfusion.py --root datasets/CarFusion/yolo_pose
.venv/bin/python scripts/visualize_carfusion.py \
  --root datasets/CarFusion/yolo_pose --output reports/data/preview --limit 100 --seed 0
.venv/bin/python scripts/create_carfusion_lists.py \
  --root datasets/CarFusion/yolo_pose \
  --fixed-eval-output reports/training/fixed_eval_images.txt --seed 0
```

检查 `datasets/CarFusion/yolo_pose/conversion_summary.json` 中的 `status` 是否为 `READY`。同一路口两台相机按组划分，`car_fifth` 用于验证，`car_penn` 保留为测试。预览还需人工核对关键点顺序；左右映射确认前保持 `fliplr=0.0`。

## 4. 分阶段训练

每行都是一次独立作业。先看短跑是否能正确读入数据、保存权重，再看 32 张图片能否学会，最后才跑全量。不要直接整段排队执行。

| 阶段 | 从根目录执行 | 默认轮数 |
| --- | --- | ---: |
| 短跑检查 | `scripts/train_vehicle_pose_smoke.sh` | 3 |
| 小样本过拟合 | `scripts/train_vehicle_pose_overfit.sh` | 100 |
| 完整基线 | `scripts/train_vehicle_pose_full.sh` | 200 |

只有原任务中断时才使用 `scripts/resume_vehicle_pose.sh vehicle_pose_runs/baseline/weights/last.pt`。先把路径换成这次中断任务实际产生的 `last.pt`。同名重复实验可能使用带编号的目录。

## 5. 从权重到可复算指标

已完成数据准备但不想重新训练时，可直接验证仓库中的基线权重。下面在 `vehicle_pose_runs` 下新建独立目录，避免覆盖历史报告。请在同一 Bash 终端依次执行。

```bash
mkdir -p vehicle_pose_runs
RUN=$(mktemp -d "$PWD/vehicle_pose_runs/verify.XXXXXX")
.venv/bin/python scripts/materialize_dataset_config.py \
  --template ultralytics/cfg/datasets/CarFusion-pose.yaml \
  --dataset-root datasets/CarFusion/yolo_pose --output "$RUN/data.yaml"
.venv/bin/yolo pose val model=outputs/baseline_weights/best.pt \
  data="$RUN/data.yaml" device=0 project="$RUN" name=val
```

[车辆关键点验证器](ultralytics/models/yolov10/val.py)在本次验证目录里写出 `matched_pose_pairs.json` 和 `vehicle_pose_metrics.json`。前者是已配对的标注与预测，后者是统计结果。若配对文件不存在，先核对终端打印的保存位置与验证器，不能拿其他轮次的数据代替。

```bash
.venv/bin/python scripts/evaluate_vehicle_pose.py \
  --pairs-json "$RUN/val/matched_pose_pairs.json" \
  --json-output "$RUN/recomputed.json" --csv-output "$RUN/recomputed.csv"
```

[配对与计算方法](ultralytics/utils/vehicle_pose_metrics.py)：预测框和标注框的交并比至少为 0.5，再做一对一配对。关键点误差除以标注框长边，无效点不计入。PCK@0.05 是归一化误差不超过 5% 的有效点比例，NME 是归一化平均误差。两项都不能替代检测召回率。与[历史指标](reports/evaluation/carfusion_baseline_best_metrics.json)对照时，先核对数据划分、配对条件和有效点数。

## 6. 单图推理

在同一环境下，用有权处理的图像替换下面的示例文件名：

```python
from ultralytics import YOLOv10

model = YOLOv10("outputs/baseline_weights/best.pt", task="pose")
results = model.predict("image.jpg", imgsz=640, device=0)
```

## 7. 分开测模型与完整流程

以下沿用步骤 5 的 `RUN` 目录和步骤 3 生成的固定图片清单。模型测速不含读图；端到端测速从图片路径算到解码结果。两者都要注明设备、输入大小、预热、轮数和批量。

```bash
scripts/benchmark_torch.sh --checkpoint outputs/baseline_weights/best.pt \
  --output "$RUN/model"
scripts/benchmark_end_to_end.sh --checkpoint outputs/baseline_weights/best.pt \
  --source-list reports/training/fixed_eval_images.txt \
  --warmup 100 --iterations 1000 --rounds 3 --output "$RUN/end_to_end.json"
scripts/profile_torch.sh --checkpoint outputs/baseline_weights/best.pt \
  --output "$RUN/profile"
```

比较挂载盘和 WSL 本地文件系统时，应让两份清单分别指向各自位置的同一批图像。生成清单时会解析绝对路径；仅复制数据而继续使用旧清单，仍可能读到原盘。

## 8. 验收与限制

```bash
DEVICE=cuda:0 IMGSZ=640 scripts/validate_project.sh
```

[验收脚本](scripts/validate_project.sh)会调用一组选定测试、对照模型输出，并尝试加载可信预训练权重。遇到 `BLOCKED data validation` 时没有完成真实数据校验，`SKIP` 也不等于已通过。该命令不等同于重新训练 200 轮。

`scripts/reproduce_fast.sh`、`scripts/reproduce_balanced.sh` 和 `scripts/reproduce_accurate.sh` 属于预留入口，不作为可部署版本。需要了解旧实验结论时，请查看[验收记录](reports/09_final_acceptance.md)和[性能建议](reports/optimization/08_final_recommendation.md)。
