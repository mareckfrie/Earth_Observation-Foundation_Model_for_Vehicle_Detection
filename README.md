# Space_DP — Satellite Vehicle Detection, Knowledge Distillation & Jetson Nano Deployment

**Space_DP** is a lightweight PyTorch & Ultralytics pipeline for **onboard satellite vehicle detection** on **xView 640×640 WorldView-3 imagery** (`0.3 m` GSD). Its goal is to compare two distilled edge architectures—a **CNN distilled from YOLOv8** vs. a **Vision Transformer (TinyViT) distilled from a DINOv2 Foundation Model**—exported automatically to **ONNX** for FP16/INT8 **TensorRT** deployment on **NVIDIA Jetson Nano**.

---

## 1. Mission & Motivation

Following the first orbital demonstrations of compressed Earth-observation Foundation Models (such as Prithvi-EO-2.0 on Thales Alenia Space's IMAGIN-e payload), **Space_DP** investigates whether a compact Vision Transformer distilled from a Foundation Model (`DINOv2`) can rival or outperform a classic distilled CNN (`YOLOv8 → MobileNet`) for **satellite vehicle detection** (e.g. traffic monitoring and economic activity estimation) under strict edge hardware constraints (**NVIDIA Jetson Nano + TensorRT**).

---

## 2. Dataset — Kaggle xView (`640×640`, Unified `vehicle` Class)

All training, distillation, and evaluation pipelines share the exact same **Kaggle xView** dataset (`config/xview_yolo.yaml` → `DATASET_MIDTERM/kaggle/input/xview-yolo-dataset`), tiled to native **`640×640` RGB chips** (`0.3 m` GSD WorldView-3).

| Split | Images | Images with ≥ 1 `vehicle` | `vehicle` Bounding Boxes | Native Resolution |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | `19,844` | `7,693` (`38.8%`) | `211,557` | `≤ 640×640` (zero-padded to `640×640`) |
| **Validation** | `2,480` | `951` (`38.3%`) | `28,745` | `≤ 640×640` (median box: `14×13 px`) |
| **Test** | `2,482` | `979` (`39.4%`) | `25,592` | `≤ 640×640` |

### Class Unification & Coherent Loss Weighting
- **15 road-vehicle xView classes** are collapsed into a **single target class `vehicle`** (excluding railway cars):
  - **Cars & Buses:** `4: Passenger Vehicle`, `5: Small Car`, `6: Bus`
  - **Trucks & Trailers:** `7: Pickup Truck`, `8: Utility Truck`, `9: Truck`, `10: Cargo Truck`, `11: Truck Tractor w/ Box Trailer`, `12: Truck Tractor`, `13: Trailer`, `14: Truck Tractor w/ Flatbed Trailer`, `15: Truck Tractor w/ Liquid Tank`, `16: Crane Truck`, `39: Dump Truck`, `40: Haul Truck`
- **Coherent inverse-frequency loss weighting (`class_weight: "auto"`):** computed automatically from the training split appearance rate (`w_bg = 0.817`, `w_vehicle = 1.290` for binary cross-entropy; `cls = 1.29` for YOLOv8).
- **Scale-preserving `640×640` preprocessing:** border chips smaller than `640×640` are zero-padded rather than stretched, preserving exact ground-sample distance (`0.3 m/px`) and bounding-box geometry.

| Labeled xView `640×640` Training Batch (`vehicle`) | YOLOv8s Validation Predictions (`640×640`) |
| :---: | :---: |
| ![xView 640x640 Training Batch](checkpoints/yolov8_vehicle_20261213_121506/train_batch1.jpg) | ![YOLOv8 Validation Predictions](checkpoints/yolov8_vehicle_20261213_121506/val_batch0_pred.jpg) |

---

## 3. Comparison & Knowledge Distillation Pipeline

```mermaid
flowchart TD
    DATA["Kaggle xView Dataset (640x640 RGB, 15 road classes -> single 'vehicle' class)"]

    DATA --> T_YOLO["Track A Teacher: YOLOv8s Detector (640x640, cls=1.295 auto)"]
    DATA --> T_DINO["Track B Teacher: Multi-Scale DINOv2 ViT-B/14 (layers [5,8,11], stride-7, 87.6M params)"]

    T_YOLO -->|"Soft-Logit KL + Balanced CE Distillation"| S_CNN["Track A Student: MobileNet CNN (~270k params, ~264 KB INT8)"]
    T_DINO -->|"FG Objectness + Decoded-Box Distillation + Varifocal/CIoU"| S_VIT["Track B Student: Hybrid TinyViT FPN (~632k params, stride-8, ~617 KB INT8)"]

    S_CNN -->|"Best Epoch -> best.pt + student_best.onnx"| EVAL["Fair Comparison on xView Val/Test (mAP50, mAP50-95, F1, Params, ONNX Size)"]
    S_VIT -->|"Best Epoch -> best.pt + student_best.onnx"| EVAL

    EVAL --> TRT["TensorRT Compilation (FP16 / INT8) -> NVIDIA Jetson Nano Benchmark"]
```

### Model Tracks Overview

| Track | Role | Architecture | Input | Parameters | Checkpoint / Export |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Track A (CNN)** | Teacher | `YOLOv8s` (`YOLOv8Detector`) | `640×640` | `11.1M` | `checkpoints/yolov8_vehicle_<ts>/weights/best.pt` |
| **Track A (CNN)** | Student | `MobileNet` (`DepthwiseSeparableConv`) | `640×640` | `270,146` | `checkpoints/cnn_from_yolov8_<ts>/best.pt` + `student_best.onnx` |
| **Track B (ViT)** | Teacher | `DINOv2Detector` (`dinov2_vitb14_reg`, layers `[5,8,11]`, last 4 blocks unfrozen, stride 7) | `640×640` (`+4 px` pad → `644×644`) | `87.6M` (`29.4M` trainable) | `checkpoints/vit_teacher_xview_<ts>/best.pt` |
| **Track B (ViT)** | Student | `TinyViT` (Hybrid Conv-Stem + 4-layer ViT + Stride-8 Skip-FPN, `80×80` grid) | `640×640` | `631,621` | `checkpoints/vit_from_foundation_<ts>/best.pt` + `student_best.onnx` |

> Every training and distillation run automatically creates a **new timestamped run directory** (`<run_name>_YYYYMMDD_HHMMSS`) without overwriting previous runs. Distillation automatically selects the latest teacher checkpoint (`teacher_weights: "auto"`), restores the student's **best epoch**, and exports `student_best.onnx` validated with `onnx.checker`.

---

## 4. Current Teacher Training Results (xView `640×640`)

| Teacher Model | Run | mAP@50 (Prev → New) | mAP@50-95 (Prev → New) | Key Upgrades |
| :--- | :--- | :---: | :---: | :--- |
| **YOLOv8s** (`Track A`) | `yolov8_vehicle_20261213_121506` | `47.91%` → **`62.41%`** (`+14.50 pts`) | `16.46%` → **`24.61%`** (`+8.15 pts`) | `yolov8s.pt`, `warmup_bias_lr=0.0` (AdamW), tight `scale=0.20`, `flipud=0.5`, `<2px` train filter |
| **DINOv2 ViT-B/14** (`Track B`) | `vit_teacher_xview_20261213_022816` | `26.40%` → **`58.64%`** (`+32.24 pts`) | `7.04%` → **`21.13%`** (`+14.09 pts`) | Multi-scale `[5,8,11]`, stride-7 upsampling (`92×92`), D4 nadir augs, differential LR (`2e-5` / `5e-4`), fp32 Varifocal + CIoU |

### Track A Teacher — YOLOv8s (`yolov8_vehicle_20261213_121506`, 30 epochs)
Trained on unified `vehicle` (`640×640`, `cls=1.295`):
- **Best mAP@50:** `62.41%` (Epoch 24) | **Best mAP@50-95:** `24.61%` (Epoch 30) | **Precision:** `73.57%` | **Recall:** `61.44%`

| YOLOv8s Training & Validation Curves | Precision–Recall Curve |
| :---: | :---: |
| ![YOLOv8s Results](checkpoints/yolov8_vehicle_20261213_121506/results.png) | ![YOLOv8s PR Curve](checkpoints/yolov8_vehicle_20261213_121506/BoxPR_curve.png) |

### Track B Teacher — Multi-Scale DINOv2 ViT-B/14 Detector (`vit_teacher_xview_20261213_022816`, 25 epochs)
Fine-tuned with **multi-layer feature fusion `[5, 8, 11]`**, **2× upsampling to `92×92` (stride 7)**, and the **last 4 transformer blocks + norm unfrozen** (`29.4M` trainable params, differential LR `2e-5` / `5e-4`, fp32 Varifocal + CIoU + L1):
- **Epoch 1 → Epoch 25:** Val Loss `3.32 → 2.85` | **Best mAP@50:** `58.64%` (Epoch 21; `58.58%` at Ep. 25) | **Best mAP@50-95:** `21.13%` (Epoch 23; `21.13%` at Ep. 25)

![DINOv2 Teacher Detection Curves](checkpoints/vit_teacher_xview_20261213_022816/training_curves.png)

---

## 5. Edge Deployment — NVIDIA Jetson Nano & TensorRT

Both distillation pipelines automatically export the student's best epoch to **ONNX** (`student_best.onnx`, opset 17, verified numerically against PyTorch via `onnxruntime`).

Next milestone on **NVIDIA Jetson Nano**:
1. Compile each `student_best.onnx` into a **TensorRT** engine (`trtexec --onnx=student_best.onnx --saveEngine=student.engine --fp16` or `--int8`).
2. Benchmark **latency (ms/frame)**, **throughput (FPS)**, **power/memory footprint**, and **detection accuracy** comparing **CNN (← YOLOv8)** vs. **TinyViT (← DINOv2)**.

---

## 6. Training on Google Colab GPU (`notebooks/Colab_Training.ipynb`)

To train directly on a **Google Colab GPU (T4 / L4 / A100)** without duplicating any training code, use **[notebooks/Colab_Training.ipynb](notebooks/Colab_Training.ipynb)**.

### Quick Colab Workflow
1. **Push local changes** to GitHub (`git push`).
2. **Upload xView once to Google Drive as a single `.zip`** (much faster than reading 25k loose files over Drive):
   ```bash
   cd DATASET_MIDTERM/kaggle/input && zip -r -q ~/xview-yolo-dataset.zip xview-yolo-dataset
   ```
   Upload `xview-yolo-dataset.zip` to `MyDrive/xview-yolo-dataset.zip`.
3. **Open `notebooks/Colab_Training.ipynb` in Colab**:
   - Enable GPU: `Runtime → Change runtime type → GPU` (T4 / L4 / A100).
   - If the GitHub repo is private, add your GitHub PAT in Colab **Secrets** (key icon on the left) as `GITHUB_TOKEN` and toggle notebook access.
4. **Run Cell 0 (Setup)**: clones/pulls the repo into `/content/Space_DP`, installs `ultralytics`, `onnx`, `onnxruntime`, `rasterio`, `pyyaml`, `kagglehub`, mounts Google Drive, unzips `xview-yolo-dataset.zip` onto the fast local SSD (`/content/xview-yolo-dataset`), and symlinks it to `DATASET_MIDTERM/kaggle/input/xview-yolo-dataset`.
5. **Run any training cell** (live unbuffered output via `python -u`):
   - Cell 1: `!python -u scripts/train.py --model yolov8`
   - Cell 2: `!python -u scripts/train.py --model mobilenet`
   - Cell 3: `!python -u scripts/train.py --model vit_teacher`
   - Cell 4: `!python -u scripts/train.py --model vit_student`
6. **Persist checkpoints to Google Drive** before the Colab runtime disconnects:
   ```bash
   cp -r /content/Space_DP/checkpoints/* /content/drive/MyDrive/Space_DP_checkpoints/
   ```

---

## 7. Local Installation & CLI Usage

### Installation
```bash
pip install -r requirements.txt
# or editable package install
pip install -e .
```

### Repository Structure
```text
Space_DP/
├── config/
│   ├── config.yaml                  # Master config (640x640, models, training, distillation)
│   └── xview_yolo.yaml              # Kaggle xView splits & 15 unified road-vehicle classes
├── notebooks/
│   ├── Colab_Training.ipynb         # Ready-to-run Google Colab GPU training notebook
│   ├── Baseline_CNN_MobileNet.ipynb # Exploratory notebook
│   └── data_processing.ipynb        # Dataset visualization notebook
├── scripts/
│   ├── train.py                     # Unified training CLI (--model yolov8|mobilenet|vit_teacher|vit_student)
│   ├── distill.py                   # Distillation + ONNX export CLI (--pipeline yolo_to_mobilenet|dino_to_student|all)
│   └── evaluate.py                  # Evaluation & comparison CLI (mAP50/mAP95 for ViT, F1/IoU for CNN)
├── src/
│   ├── config.py                    # YAML loading & path resolution
│   ├── dataset.py                   # XViewVehicleDataset, XViewDetectionDataset (640x640 zero-padding)
│   ├── models.py                    # YOLOv8Detector, MobileNet, DINOv2Detector, TinyViT, build_model
│   ├── training.py                  # Separated train_yolo, train_mobilenet, train_vit engines
│   ├── distillation.py              # distill_yolo_to_mobilenet, distill_dino_to_student, evaluate_vit_detector
│   └── utils.py                     # Auto class weights, mAP50/mAP95, create_run_dir, export_onnx
├── checkpoints/                     # Timestamped runs (best.pt, student_best.onnx, training_curves.png)
└── requirements.txt
```

### CLI Commands (from repository root)
```bash
# 1. Train teachers (and optional standalone baselines)
python -u scripts/train.py --model yolov8
python -u scripts/train.py --model vit_teacher
python -u scripts/train.py --model mobilenet      # optional CNN baseline
python -u scripts/train.py --model vit_student    # optional TinyViT baseline

# 2. Run knowledge distillation (+ automatic best-epoch ONNX export)
python -u scripts/distill.py --pipeline yolo_to_mobilenet
python -u scripts/distill.py --pipeline dino_to_student
python -u scripts/distill.py --pipeline all

# 3. Evaluate checkpoints on xView val/test
python scripts/evaluate.py --model vit_teacher --checkpoint checkpoints/<run>/best.pt \
    --compare-model vit_student --compare-checkpoint checkpoints/<run>/best.pt
python scripts/evaluate.py --model mobilenet --checkpoint checkpoints/<run>/best.pt
```
*(Add `--max-samples 32 --epochs 1` to any command for a fast local smoke test.)*
