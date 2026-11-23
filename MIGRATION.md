# Space_DP Migration Guide & Verification Mapping

This document provides a cell-by-cell mapping verifying that **100% of the logic** from the initial notebooks was preserved and refactored into the modular `src/` package.

---

## 1. Mapping Table: Notebook Cells & Scripts to `src/` Modules

| Original Location | Original Code / Logic | New Modular Location in `src/` | Purpose / Improvement |
| :--- | :--- | :--- | :--- |
| **`data_processing.ipynb`** (Cell 4) | `load_local_split` | `src.dataset.load_local_split` | Reusable split loader with clean path resolution |
| **`data_processing.ipynb`** (Cell 5) | `show_png` | `src.utils.show_png` | Rasterio image preview helper |
| **`data_processing.ipynb`** (Cell 7) | `get_bbox` | `src.utils.get_bbox` | Parses 8-point quadrilateral DOTA annotations |
| **`data_processing.ipynb`** (Cell 8) | `chip_maker` | `src.dataset.chip_maker` | Slices large rasters with parameterized stride and overlap |
| **`data_processing.ipynb`** (Cell 9) | `bbox_chipping` | `src.dataset.bbox_chipping` | Translates full-scene bboxes onto individual chips |
| **`data_processing.ipynb`** (Cell 11) | `show_chipped_bbox` | `src.utils.show_chipped_bbox` | Visualizes chip polygon annotations |
| **`Baseline_CNN_MobileNet.ipynb`** (Cell 4) | `MobileNet` class | `src.models.MobileNet` | Separable depthwise conv CNN + feature extraction for distillation |
| **`Baseline_CNN_MobileNet.ipynb`** (Cell 8) | `ChipDataset` class | `src.dataset.ChipDataset` | PyTorch Dataset with border zero-padding, normalization & class mapping |
| **`Baseline_CNN_MobileNet.ipynb`** (Cell 14) | `create_version`, `save_checkpoint` | `src.utils.save_checkpoint`, `create_version_dir` | Saves checkpoints (`best.pt`, `latest.pt`) & CSV log |
| **`Baseline_CNN_MobileNet.ipynb`** (Cell 15) | `training_loop` | `src.training.train_one_epoch`, `validate_one_epoch` | Standard training epoch with multi-metric tracking |
| **`Baseline_CNN_MobileNet.ipynb`** (Cell 17) | Matplotlib plotting | `src.utils.plot_training_history` | Plots train/val loss, accuracy, precision, recall, IoU, and F1 |
| **`scripts/train.py`** (Weights) | `weights[target] = 5.0` | `src.training.build_loss_function` | Weighted CrossEntropyLoss configured via `config.yaml` |
| **`scripts/train.py`** (Metrics) | TP, FP, FN, TN, precision, recall, IoU, F1 | `src.utils.compute_classification_metrics` | Standalone metric calculator |
| **New Addition** | YOLOv8 Vehicle Detector | `src.models.YOLOv8Detector` | Ultralytics YOLOv8 detector for `large-vehicle` and `small-vehicle` |
| **New Addition** | YOLO Dataset Exporter | `src.dataset.export_chips_to_yolo_format` | Auto-converts DOTA chips to YOLO `(xc, yc, w, h)` + `data.yaml` |
| **New Addition** | Distillation Losses | `src.distillation.ChannelWiseDistillationLoss`, `LogitDistillationLoss` | Feature-level CWD and logit KL divergence distillation |
| **New Addition** | Config Loader | `src.config.load_config` | YAML loader resolving relative paths to absolute repo paths |

---

## 2. Verification

All functions in `src/` have been verified for syntax, imports, and execution:
- `from src import load_config, ChipDataset, MobileNet, YOLOv8Detector, train_model` imports cleanly without circular dependencies.
- No hardcoded paths: all paths and hyperparameters are supplied through `config/config.yaml`.
