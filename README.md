# Space_DP: Satellite Vehicle Detection & Distillation Pipeline

 This is a modular Python package for vehicle and large-vehicle detection in satellite Earth observation imagery (DOTA-v1.5 and Sentinel-1 SAR), featuring:
- **YOLOv8**: State-of-the-art detector for vehicle object detection (`large-vehicle` and `small-vehicle`).
- **Dino-4scale**:(DETR with Improved deNoising anchOr boxes), a state-of-the-art end-to-end foundation modelobject detector.
- **Knowledge Distillation**: Channel-Wise Distillation (CWD) and logit distillation losses to transfer representations from foundation models to compact edge models.
- **Scene-Level Splitting & Slicing**: Geospatial chipping with strict scene-level partitioning to prevent spatial data leakage.

---
# Project review
## 1.Mission & Aim
2026 has seen the first Foundation model running in space with a compressed version of Prithvi-EO-2.0  onto Thales Alenia Space’s IMAGIN-e payload to test onboard inference across Earth observation tasks like flood, wildfire, landslide, and cloud detection. 
With this project, we wanted to provide a foundation model-based solution for vehicle detection. We believe that transformers bring significant value by their understanding of context, which is crucial for use-cases that imply human behavior. 

Therefore, we will explore a vehicle detection use-case: vehicle detection for economic prediction.

---
## 2.Data contract
This data contract defines the schema, preprocessing rules, quality thresholds, and usage policies for combining DOTA (pre-training) and xView (domain adaptation / fine-tuning) to train a robust truck detection model on satellite imagery.
- Stage 1 (Pre-training — DOTA): Used to initialize visual feature representations on aerial/satellite perspectives and establish baseline vehicle localization.

![DOTA-v1.5 training batch](checkpoints/yolov8_vehicle_run_v2/train_batch1.jpg)

- Stage 2 (Fine-tuning — xView): Used to adapt the model to pure satellite sensor characteristics (0.3 m GSD WorldView-3), refine class granularity, and align output geometry to Horizontal Bounding Boxes (HBB).
---

## 3.Distillation Pipeline
This study will compare 2 model architectures, with the final aim to make it run on a NVIDIA Jetson and measure the deployment.
### Teachers
- Yolov8: Yolov8 is a widely used CNN architecture built for object detection with bounded boxes. Trained on DOTA-v1.5 and fine-tuned on Xview we obtained the following results:
![YOLOv8 training results](checkpoints/yolov8_vehicle_run_v2/results.png)

- Dino-4scale: we use the 4scale version with a Swin-L backbone






## 4.Benchmark on Nvidia Jetson
Next!
























---
# How to use this repo?
## 1. Installation

Clone the repository and install it in editable mode inside your conda or virtual environment:

```bash
# Option A: With pip in editable mode
pip install -e .

# Option B: With requirements.txt
pip install -r requirements.txt
```

---

## 2. Project Architecture

```text
Space_DP/
├── config/
│   ├── config.yaml                    # Master project configuration (paths, classes, hyperparameters)
│   └── experiments/
│       └── yolov8_vehicle.yaml        # Specific experiment configuration
├── notebooks/                         # DEMOS ONLY (EDA, visualizations, qualitative checks)
│   ├── data_processing.ipynb
│   └── Baseline_CNN_MobileNet.ipynb
├── scripts/                           # Thin CLI entry points
│   ├── train.py                       # Training launcher (--config)
│   ├── evaluate.py                    # Model evaluation (--config, --checkpoint)
│   └── prepare_data.py                # Chipping & dataset conversion (--config)
├── src/                               # Reusable library package (space-dp)
│   ├── __init__.py
│   ├── config.py                      # load_config(): YAML loading & path resolution
│   ├── dataset.py                     # ChipDataset, scene-level splits, chipping, YOLO export
│   ├── models.py                      # MobileNet, YOLOv8Detector, build_model factory
│   ├── distillation.py                # CWD & Logit Distillation losses
│   ├── training.py                    # Training & validation engines, checkpointing
│   └── utils.py                       # Seeding, metrics, plotting, BBOX visualization
├── checkpoints/                       # Saved model checkpoints (.pt)
├── outputs/                           # Metric curves and figures
├── logs/                              # CSV training logs
├── pyproject.toml                     # Package dependencies and metadata
└── MIGRATION.md                       # Verification mapping of notebook cells to src/
```

---

## 3. Usage & CLI Entry Points

All scripts run from the repository root and read all variables from YAML:

### A. Preprocess & Chip Raw Satellite Imagery
```bash
# Chip raw training scenes into 512x512 overlapping chips
python scripts/prepare_data.py --config config/config.yaml --phase training

# Export chipped annotations to YOLOv8 format
python scripts/prepare_data.py --config config/config.yaml --export-yolo
```

### B. Train Models (MobileNet or YOLOv8)
```bash
# Train the baseline MobileNet model
python scripts/train.py --config config/config.yaml

# Train the YOLOv8 vehicle detector
python scripts/train.py --config config/experiments/yolov8_vehicle.yaml
```

### C. Evaluate Checkpoints
```bash
# Evaluate a trained MobileNet checkpoint on the validation set
python scripts/evaluate.py --config config/config.yaml --checkpoint checkpoints/best.pt --split validation
```

---

## 4. Python API Usage in Notebooks

In your notebooks, you can now import everything directly:

```python
from src.config import load_config
from src.dataset import ChipDataset, load_local_split
from src.models import build_model
from src.utils import show_chipped_bbox

# 1. Load config
cfg = load_config("config/config.yaml")

# 2. Inspect a chipped sample
show_chipped_bbox(
    "DATASET_MIDTERM/validation/Chips_validation/P0000_x1535_y3684.png",
    "DATASET_MIDTERM/validation/Chips_label_validation/P0000_x1535_y3684.txt"
)

# 3. Instantiate model
model = build_model(cfg)
```
