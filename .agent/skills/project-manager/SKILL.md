---
name: project-manager
description: >-
  Manage the Space_DP project, its model tracks, configurations, and deployment roadmap.
  Use this skill when planning work, modifying models or configs, running training or
  knowledge distillation (CNN from YOLOv8 vs ViT from a Foundation Model), comparing
  models, or exporting a distilled student model to run on Arduino—always keeping the
  code as simple as possible.
---

# Space_DP Project Manager

## 1. Final Project Goal

Compare two distilled edge models on satellite vehicle detection/classification, then deploy on **Arduino**:

1. **Track A — Distilled CNN**: A lightweight CNN (`MobileNet` or tiny CNN) distilled from a **YOLOv8** teacher (`YOLOv8Detector`).
2. **Track B — Distilled ViT**: A lightweight Vision Transformer (`ViT`) distilled from a **Foundation Model** teacher (e.g., DINOv2 / DINO-4scale).
3. **Comparison & Arduino Deployment**: Evaluate both distilled students side-by-side (accuracy, F1, IoU, parameter count, size in KB, latency) and export the edge student(s) to INT8 TFLite + C header (`.h`) for Arduino.

## 2. Core Engineering Rule: Simplest Possible Code

Every change in this repository MUST follow these simplicity rules:

- **Flat over nested**: Write direct, linear functions and short scripts. Avoid wrapper classes, abstract factories, or deep inheritance unless strictly needed.
- **Reuse before creating**: Use existing helpers in `src/config.py` (`load_config`), `src/dataset.py` (`load_local_split`, `ChipDataset`), `src/distillation.py` (`knowledge_distillation`, `evaluate_model`, `compare_models`), and `src/utils.py` (`compute_classification_metrics`, `get_device`, `load_weights`, `seed_everything`).
- **One config source**: Keep parameters in `config/config.yaml` rather than scattering hardcoded constants or multiplying YAML files.
- **Minimal dependencies**: Prefer pure PyTorch, `ultralytics`, and standard Python before adding heavy frameworks.
- **Arduino reality check**: Before training a student intended for Arduino, verify its input resolution (e.g. `64x64` or `96x96`) and parameter count fit microcontroller Flash/SRAM (see [arduino_export.md](./references/arduino_export.md)).

## 3. Repository & Model Inventory

| Component | Role | Current Status in Repo | Key Files / Symbols |
| :--- | :--- | :--- | :--- |
| **Config & Data** | Master hyperparameters & Kaggle xView loader | Ready (`XViewTruckDataset`, `load_xview_split`) | `config/config.yaml`, `config/xview_yolo.yaml`, `src/dataset.py` |
| **Track A Teacher** | YOLOv8 vehicle detector | Trained (`best.pt` exists) | `src/models.py` (`YOLOv8Detector`), `src/training.py` (`train_yolo`), `checkpoints/yolov8_vehicle_run_v2/weights/best.pt` |
| **Track A Student** | MobileNet CNN (`CNN <- YOLOv8`) | Training & distillation pipelines implemented | `src/models.py` (`MobileNet`), `src/training.py` (`train_mobilenet`), `src/distillation.py` (`distill_yolo_to_mobilenet`) |
| **Track B Teacher** | Foundation Model (`DINOv2Classifier`, ViT-B/14) | Training pipeline implemented (`train_vit`) | `src/models.py` (`DINOv2Classifier`), `src/training.py` (`train_vit`) |
| **Track B Student** | Compact ViT (`TinyViT` or `dinov2_vits14_reg`) | Training & distillation pipelines implemented | `src/models.py` (`TinyViT`), `src/distillation.py` (`distill_dino_to_student`) |
| **Comparison** | Side-by-side xView metrics + params/INT8 size | Ready via CLI & Python | `src/distillation.py` (`evaluate_model`, `compare_models`), `scripts/evaluate.py` |
| **Arduino Export** | INT8 TFLite + C header + `.ino` | Not yet implemented | See [arduino_export.md](./references/arduino_export.md) |

## 4. Standard Workflows

### Step 0: Always Inspect Current Status First

Run the status script before planning or editing models:

```bash
python .agent/skills/project-manager/scripts/status.py
```

### Workflow A: Track A (YOLOv8 Teacher -> MobileNet Student on Kaggle xView)

1. **Train or verify YOLOv8 teacher**:
   ```bash
   python scripts/train.py --model yolov8
   ```
   (Optional baseline MobileNet without distillation: `python scripts/train.py --model mobilenet`)
2. **Distill YOLOv8 -> MobileNet**:
   ```bash
   python scripts/distill.py --pipeline yolo_to_mobilenet
   ```
   Saves best checkpoint to `checkpoints/cnn_from_yolov8.pt`.

### Workflow B: Track B (DINOv2 Teacher -> ViT Student on Kaggle xView)

1. **Fine-tune DINOv2 Foundation Teacher** (`dinov2_vitb14_reg` frozen backbone + binary truck head):
   ```bash
   python scripts/train.py --model vit_teacher
   ```
   Saves best checkpoint to `checkpoints/vit_teacher_xview/best.pt`.
2. **Distill DINOv2 -> Compact ViT Student** (`TinyViT` by default, or `dinov2_vits14_reg` via `model.vit_student.arch`):
   ```bash
   python scripts/distill.py --pipeline dino_to_student
   ```
   Saves best checkpoint to `checkpoints/vit_from_foundation.pt`.

### Workflow C: Compare CNN vs ViT Students on Kaggle xView

Run both distillation pipelines together or compare saved checkpoints directly:

```bash
python scripts/evaluate.py \
  --model mobilenet --checkpoint checkpoints/cnn_from_yolov8.pt \
  --compare-model vit_student --compare-checkpoint checkpoints/vit_from_foundation.pt
```

### Workflow D: Export & Run on Arduino

Follow [arduino_export.md](./references/arduino_export.md):

1. Export the PyTorch student to INT8 `.tflite` (input resized for MCU, e.g., `96x96` or `64x64`).
2. Verify INT8 accuracy drop on the validation split in Python.
3. Convert `.tflite` to `arduino/model_data.h` via `xxd -i` and run with a minimal `.ino` sketch using TensorFlow Lite Micro.

## 5. Decision Checklist When Modifying Code

Before writing or refactoring any file:
1. Can this be solved by editing an existing function in `src/` or `scripts/` instead of adding a new file? (Prefer editing.)
2. Are all hyperparameters read from `config/config.yaml`?
3. Are Track A and Track B evaluated on the exact same split and metric definitions?
4. If targeting Arduino, did you check the model size in KB and input tensor RAM?
