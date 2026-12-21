# Earth Observation — Satellite Vehicle Detection, Knowledge Distillation & EVK1000 DPU Deployment

**This project** presents a lightweight AI pipeline for **onboard satellite vehicle detection** trained on **xView 640×640 WorldView-3 imagery** (@`0.3 m` GSD). Its goal is to compare two distilled edge architectures—a **MobileNet distilled from YOLOv8** vs. a **Vision Transformer (TinyViT) distilled from a DINOv2 Foundation Model**—choose the best—and export it for **INT8 fixed-point** inference on the **EVK1000 DPU**.

---

## 1. Mission & Motivation

Following the first orbital demonstrations of compressed Earth-observation Foundation Models (such as Prithvi-EO-2.0 on Thales Alenia Space's IMAGIN-e payload), **this project** investigates whether a compact Vision Transformer distilled from a Foundation Model (`DINOv2`) can rival or outperform a classic distilled CNN (`YOLOv8 → MobileNet`) for **satellite vehicle detection** (e.g. traffic monitoring and economic activity estimation) under strict edge hardware constraints (**EVK1000**).

---
## 2. Comparison & Knowledge Distillation Pipeline

### Model Tracks Overview
| Model | Role | Input | Output Grid | Output Tensor | Parameters | Size in ONNX INT8 format |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`YOLOv8s`** | Teacher Track A | `640 × 640` | `80² + 40² + 20²` | `(B, 5, 8400)` | `11 135 987` | `11.4 MB` |
| **`MobileNet`** | Student Track A | `640 × 640` | **`80 × 80`** (stride 8) | **`(B, 5, 80, 80)`** | **`608 485`** | **`727 KB`** (`1,135 KB` `.xmodel`) |
| **`DINOv2Detector`** | Teacher Track B | `644 × 644` (+4 pixels pad) | **`92 × 92`** (stride 7) | **`(B, 5, 92, 92)`** | `87 601 285` (`29.4M` trained) | `96.2 MB` |
| **`TinyViT`** | Student Track B | `640 × 640` | **`80 × 80`** (stride 8) | **`(B, 5, 80, 80)`** | **`631 621`** | **`1 024 KB`** |

### Distillation Pipeline
```mermaid
flowchart LR
    DATA["Kaggle xView Dataset in YOLO format (640x640 RGB, 15 road-vehicle classes -> unified into one 'vehicle' class)"]

    DATA -->|"Training: classification + BBOX"| T_YOLO["Track A Teacher: YOLOv8s Detector"]
    DATA -->|"Training: classification + BBOX"| T_DINO["Track B Teacher: DINOv2 ViT-B/14"]

    T_YOLO -->|"Knowledge Distillation"| S_CNN["Track A Student: MobileNet FPN Detector"]
    T_DINO -->|"Knowledge Distillation"| S_VIT["Track B Student: Convolution + TinyViT FPN"]

    S_CNN -->|"MobileNet: student_best.onnx"| EVAL["Comparison on xView Val/Test: mAP@50, mAP@50-95, FPS, Latency"]
    S_VIT -->|"TinyViT: student_best.onnx"| EVAL

    EVAL --> DPU["Vitis AI 3.0 Compilation (INT8 .xmodel) -> EVK1000 DPU Benchmark"]
```


---

## 3. Dataset — Kaggle xView (`640×640`, Unified `vehicle` Class)

- link: https://www.kaggle.com/code/ollypowell/xview-dataset-to-yolo-and-coco-format
- creator: Olly Powell

**This dataset was chosen because it brings YOLO BBOX on xView dataset.** xView has a consistent GSD of `0.3 m`, which I wanted to exploit to make this project close to real earth observation missions. This GSD of `0.3 m` created **some challenges** with the models we use in this project (**see section 6**).
<div align="center">

| *xView Sample `640×640`* |
| :---: |
| ![xView Sample 640x640](notebooks/img_2544_640_640.jpg) |
</div>



### Class Merge & Coherent Loss Weighting (vehicle/background)
- **15 road-vehicle xView classes** are merged into a **single target class `vehicle`** (excluding railway cars):
  - **Cars & Buses:** `4: Passenger Vehicle`, `5: Small Car`, `6: Bus`
  - **Trucks & Trailers:** `7: Pickup Truck`, `8: Utility Truck`, `9: Truck`, `10: Cargo Truck`, `11: Truck Tractor w/ Box Trailer`, `12: Truck Tractor`, `13: Trailer`, `14: Truck Tractor w/ Flatbed Trailer`, `15: Truck Tractor w/ Liquid Tank`, `16: Crane Truck`, `39: Dump Truck`, `40: Haul Truck`
- **Coherent inverse-frequency loss weighting (`class_weight: "auto"`):** computed automatically from the training split appearance rate (`w_bg = 0.817`, `w_vehicle = 1.290` for binary cross-entropy; `cls = 1.295` for YOLOv8).
- **Scale-preserving `640×640` preprocessing:** border chips smaller than `640×640` are zero-padded rather than stretched, preserving exact ground-sample distance (`0.3 m/px`) and bounding-box geometry.

| Labeled xView `640×640` Training Batch (`vehicle`) | YOLOv8s Validation Predictions (`640×640`) |
| :---: | :---: |
| ![xView 640x640 Training Batch](checkpoints/yolov8_vehicle_20261213_121506/val_batch1_labels.jpg) | ![YOLOv8 Validation Predictions](checkpoints/yolov8_vehicle_20261213_121506/val_batch1_pred.jpg) |

---



## 4. Training & Knowledge Distillation Results 

### 4.1 Teachers Models

| Teacher Model | Epochs | Params | Best mAP@50 | Best mAP@50-95 | Val Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **YOLOv8s** (`Track A`)  | `30` | `11.1M` | **`62.41%`** (Ep. 24) | **`24.61%`** (Ep. 30) | `1.94` (box) |
| **DINOv2 ViT-B/14** (`Track B`)  | `25` | `87.6M` (`29.4M` trained) | **`58.64%`** (Ep. 21) | **`21.13%`** (Ep. 23) | `2.85` |

- **YOLOv8s (`Track A`):** Precision `73.57%` | Recall `61.44%` | `cls=1.295` (`warmup_bias_lr=0.0`, `scale=0.20`, `flipud=0.5`).
- **DINOv2 ViT-B/14 (`Track B`):** Multi-layer fusion `[5, 8, 11]`, `2×` upsampling to `92×92` (`stride 7`), last 4 blocks unfrozen (`backbone_lr=2e-5`, `head_lr=5e-4`).

| **YOLOv8s** `Training` & `Validation` Curves: `Loss`, `mAP50` & `mAP95` |
| :---: |
| ![YOLOv8s Results](checkpoints/yolov8_vehicle_20261213_121506/results.png) |

| **Dinov2** `Training` & `Validation` Curves: `Loss`, `mAP50` & `mAP95` |
| :---: | 
![DINOv2 Teacher Detection Curves](checkpoints/vit_teacher_xview_20261213_022816/training_curves.png)

### 4.2 Knowledge Distillation & Student Models Results

Both students are trained on the exact same **`80×80` (`stride 8`)** dense detection grid using **foreground-weighted teacher distillation**:
- **Objectness distillation:** teacher probabilities weight the soft BCE loss (`t_prob` on foreground vs. `0.5 * t_prob²` on background) so the 99% background cells never drown out vehicles.
- **Decoded box distillation:** `Smooth L1` loss directly on decoded `[x1, y1, x2, y2]` coordinates (`YOLOv8` `P3/P4/P5` projected to `80×80`; `DINOv2` `92×92` aligned to `80×80`), combined (`0.5 / 0.5`) with ground-truth `Varifocal + CIoU + L1` supervision.

| Model | Track | Params | Compression | Best Epoch | mAP@50 | mAP@50-95 | Val Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNet FPN** (`← YOLOv8s`) | `Track A Student` | **`608,485`** | **`18.3×` smaller** | `19 / 20` | **`51.35%`** | **`18.12%`** | `3.03` |
| **TinyViT FPN** (`← DINOv2`) | `Track B Student` | **`631,621`** | **`138.7×` smaller** | `19 / 20` | **`39.51%`** | **`12.69%`** | `3.28` |

> - **`MobileNet FPN`** (`cnn_from_yolov8_20261214_224528`, `student_best.onnx = 2.32 MiB`) retains **`82.3%`** of the `YOLOv8s` teacher's `mAP@50` (`51.35%` vs `62.41%`) with **`18.3×` fewer parameters**.
> - **`TinyViT FPN`** (`vit_from_foundation_20261215_002111`, `student_best.onnx = 2.52 MiB`) retains **`67.4%`** of the `DINOv2` teacher's `mAP@50` (`39.51%` vs `58.64%`) despite an extreme **`138.7×` parameter reduction**.
> - **Comparison takeaway (`~620k`-param edge budget):** `MobileNet FPN` outperforms `TinyViT FPN` by **`+11.84 pts` on `mAP@50`** and **`+5.43 pts` on `mAP@50-95`**, confirming that strong convolutional spatial inductive bias remains more data- and parameter-efficient than a non-pretrained sub-million-parameter Transformer for `~15 px` satellite targets.

---

## 5. Edge Deployment — EVK1000 (running on DPU)

### What is `mobilenet_evk1000.xmodel`?
An **`.xmodel`** is the compiled binary graph produced by **Vitis AI 3.0** (`vai_q_pytorch` + `vai_c_xir`) for the **Xilinx Zynq UltraScale+ XCZU4EV** MPSoC (`DPUCZDX8G_ISA1_B4096` @ `300 MHz`, fingerprint `0x101000056010407`). Unlike ONNX/PyTorch, the FPGA DPU executes only **INT8 fixed-point** (`real = int8 × 2^-fix_point`, here `in=6`, `out=4`) and a fixed set of hardware operators:
- **1-subgraph DPU adaptation (`best_dpu_relu.pt`):** `GELU` in the detection head and `bilinear` upsampling in the FPN were replaced by **`ReLU`** and **`nearest` upsampling** so the entire `608,485`-parameter `MobileNet` compiles into **1 single DPU subgraph** (`1,135.2 KB`, zero CPU bridge), executed natively via **VART/XIR** (`NHWC` INT8) while the 4× ARM Cortex-A53 PS handles GeoTIFF decoding, tiling, and NMS.

### Onboard Benchmark (`evk1000`, `aarch64`, Vitis AI 3.0 VART/XIR)

| Metric | Measured Value | Notes |
| :--- | :---: | :--- |
| **Model / Provider** | `mobilenet_evk1000.xmodel` (`1,135.2 KB`) | `VART_DPU` (`DPUCZDX8G_ISA1_B4096`, `1` DPU subgraph) |
| **DPU Latency (per `640×640` chip)** | **`13.63 ms` mean** (`13.61 ms` median, `13.85 ms` p95) | **`73.37 FPS`** pure FPGA throughput (`16` chips, `3` warm-ups) |
| **End-to-End Latency (full `1300×1300` GeoTIFF)** | **`1,622.06 ms`** (`0.62 FPS`) | `13` vehicles detected (`conf >= 0.25`) |

---

### Example: one tiff

| Pipeline Stage (per `1300×1300` image, `16` chips) | Mean Time (ms) | Share | Executed On |
| :--- | :---: | :---: | :--- |
| **Read File** (raw GeoTIFF decode) | `309.6 ms` | `19.1%` | ARM Cortex-A53 (CPU) |
| **Pre-process** (tiling, resize, `INT8` quantize) | `977.6 ms` | `60.3%` | ARM Cortex-A53 (CPU) |
| **DPU Inference** (`16 × 640×640` passes) | **`218.1 ms`** (`13.63 ms/chip`) | **`13.4%`** | **FPGA DPU (`B4096`)** |
| **Post-process** (dequantize, decode, NMS) | `113.5 ms` | `7.0%` | ARM Cortex-A53 (CPU) |


![Final result of the model](results_evk/predictions/mobilenet_evk1000_paris_suburb_wv3_16bit.png)


---

## 6. Models Adaptations to xView

**xView** has a consistent GSD of `0.3 m`, which means that a `5 m` **vehicle** appears to the model as a `16 pixels` object. In practice, median boxes are only `14×13 px`, and in dense parking lots two side-by-side cars have centers separated by just `8–12 px`. This creates several concrete constraints for our architectures:

- **The stride bottleneck:** in a dense anchor-free detector, each grid cell predicts at most one box. A coarse `stride 16` (`40×40` grid, `16 px` per cell) merges neighboring cars into the same cell and caps recall. Moving down to **`stride 8` (`80×80`, `8 px` per cell)** for `MobileNet` and `TinyViT`—and **`stride 7` (`92×92`, `7 px` per cell)** via `2×` upsampling for `DINOv2`—gives each parked car its own distinct center cell.
- **Why `TinyViT` is Hybrid (Conv-Stem + ViT + Skip-FPN):** running Transformer self-attention directly on `80×80` (`6,400` tokens) is `16×` heavier in compute and memory ($\mathcal{O}(N^2)$) than `40×40` (`1,600` tokens), while a raw `16×16` patch projection blurs `14 px` edges. Instead, `TinyViT` uses a progressive `3×3` Conv stem to preserve sharp local edges at `80×80`, runs 4 global attention layers at `40×40`, and fuses both via a `2×` Skip-FPN back to `80×80` (`631,621` params).
- **Dense-chip memory spikes & tiny-box gradients:** outlier xView chips pack up to `1,056` vehicles in a single `640×640` tile (`744` in `val`), which caused `YOLOv8-P2` (`34k` anchors) to OOM inside `TaskAlignedAssigner`—leading us to `YOLOv8s` (`8,400` anchors) with `scale=0.20` (so `14 px` cars aren't shrunk to `7 px`) and `max_train_boxes_per_chip: 350`. On the ViT side, `fp16` `CIoU` underflowed on `w ≈ 0.025` boxes until we moved loss decoding to `float32` around a `16 px` log-scale prior (`BOX_PRIOR_NORM = 0.025`) with 3-cell multi-positive assignment and IoU-aware Varifocal loss.
- **Fixed `0.30 m` GSD vs. variable-scale imagery:** because the models only see `0.30 m/px` during training, external datasets like DIOR (`800×800`, `0.10–1.0 m/px`) contain cars ranging from `6 px` to `60 px`. Our standalone inference script (`export_onnx/inference.py`, supporting VART/XIR `.xmodel` on EVK1000) handles this at inference time with multi-scale `640×640` sliding-window tiling (`--scales auto`).

| Stride | Grid (`640×640`) | Cell Size | Behavior on Dense xView Parking Lots | Used In |
| :---: | :---: | :---: | :--- | :--- |
| **`16`** | `40×40` | `16×16 px` | Too coarse — neighboring cars collide in 1 cell | `TinyViT` attention stage only |
| **`14`** | `46×46` | `14×14 px` | Borderline — 1 car fills 1 token | Raw `DINOv2` backbone |
| **`8`** | `80×80` | `8×8 px` | Sweet spot for edge — clean separation + fast EVK1000 DPU | `MobileNet`, `TinyViT`, `YOLOv8s P3` |
| **`7`** | `92×92` | `7×7 px` | High-density teacher supervision (`2×` upsample) but big computational cost!! | `DINOv2Detector` output |

## 7. Conclusion — Why the CNN Outperforms the Foundation Model on Satellite Vehicle Detection

Across both teacher and distilled edge student tracks, the **CNN pipeline (`YOLOv8s → MobileNet FPN`) consistently outperforms the Foundation Model pipeline (`DINOv2 → TinyViT FPN`)** (`62.41%` vs. `58.64%` `mAP@50` for teachers; **`51.35%` vs. `39.51%` `mAP@50`** for `~620k`-parameter students) for four structural reasons:

1. **Local spatial inductive bias on `~15 px` targets:** At `0.3 m` GSD, vehicles are tiny local edge/texture patterns (`14×13 px` median). Convolutions natively enforce translation equivariance and local neighborhood aggregation from the very first layer, whereas Vision Transformers rely on global self-attention that lacks local bias unless trained at massive scale.
2. **Patchification vs. native `stride 8` resolution:** `DINOv2`'s `14×14` patch tokenization compresses an entire car into a single token (requiring `2×` upsampling to `92×92` just to separate adjacent cars), while `TinyViT` cannot afford `80×80` self-attention (`6,400` tokens, $\mathcal{O}(N^2)$). `MobileNet` operates natively at `stride 8` (`80×80`) with sharp `3×3` depthwise-separable convolutions.
3. **Parameter & distillation efficiency at `< 1M` params:** Under a strict edge budget (`~620k` params), `MobileNet FPN` retains **`82.3%`** of its teacher's `mAP@50` (`+11.84 pts` over `TinyViT FPN`), whereas `TinyViT` loses much more (`67.4%` retention) because self-attention blocks are harder to distill from scratch than convolutional feature maps.
4. **Hardware alignment (EVK1000 DPU):** Pure `Conv2d + BN + ReLU` maps directly to **1 single DPU subgraph** (`13.63 ms/chip`, `73.37 FPS` in `INT8` on `DPUCZDX8G B4096`), whereas Transformer `LayerNorm`, `GELU`, and attention operators force CPU fallbacks or graph splits on embedded FPGA accelerators.


## 7-Further work
One track for further work would be to put more work on the **TinyViT** training.
- Training the **TinyViT** on satellite images to specialize him on the target geometry, and the specificity of satellite images
- Freeze the backbone and distill the last layers on a **DINOv2** or a specialized Space Foundation model to achieve excellent results
- Compare it again with the CNN track 

That way the TinyViT would gain a basic recognition of the target geometry, and the power of global context comprehension by the distillation part.