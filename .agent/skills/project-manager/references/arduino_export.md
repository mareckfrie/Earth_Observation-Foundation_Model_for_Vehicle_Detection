# Arduino Export & Deployment Reference (Simplest Path)

## 1. Hardware Constraints Check

Microcontrollers have strict Flash (model weights) and SRAM (tensor arena + activations) limits:

| Board | Flash | SRAM | Realistic Model Budget |
| :--- | :--- | :--- | :--- |
| Arduino Nano 33 BLE Sense | 1 MB | 256 KB | <= 150 KB `.tflite` (INT8), input <= 64x64 or 96x96 |
| Arduino Nicla Vision | 2 MB | 1 MB | <= 500 KB `.tflite` (INT8), input <= 96x96 |
| Arduino Portenta H7 | 2 MB (16 MB QSPI) | 1 MB | <= 1 MB `.tflite` (INT8), input <= 96x96 or 128x128 |

**Rule of thumb**:
- Keep student models **tiny** (`MobileNet` width-reduced or tiny CNN; ultra-compact ViT with small patch/embed dim) and use **INT8 quantization**.
- Avoid standard ViTs like `dinov2_vits14_reg` (~22M params, ~85 MB FP32) directly on Arduino—it will not fit. For Arduino deployment, Track B's student must be a microcontroller-sized tiny ViT (e.g., <= 100k–300k params, 64x64 or 96x96 input) distilled from the Foundation Model.

## 2. Simplest Export Pipeline (PyTorch -> INT8 TFLite -> C Array)

Keep export in one short script (`scripts/export_arduino.py`):

1. **Export PyTorch to TFLite** (simplest modern option: `ai-edge-torch`, or fallback `torch.onnx.export` -> `onnx2tf`):
   ```python
   import ai_edge_torch
   import torch

   model.eval().cpu()
   sample = torch.randn(1, 3, 96, 96)
   edge_model = ai_edge_torch.convert(model, (sample,))
   edge_model.export("checkpoints/student.tflite")
   ```
   For INT8 quantization (recommended for Arduino Flash/RAM): pass a small representative dataset (`~100` training chips) to TFLite's `TFLiteConverter.optimizations = [tf.lite.Optimize.DEFAULT]` with `tf.int8` ops.

2. **Convert `.tflite` to a C header** (standard Linux CLI):
   ```bash
   xxd -i checkpoints/student_int8.tflite > arduino/model_data.h
   ```
   Ensure the array in `arduino/model_data.h` is `const unsigned char` with `alignas(8)` so Flash storage is used instead of SRAM.

3. **Minimal Arduino Sketch (`arduino/vehicle_detector.ino`)**:
   - Load `model_data.h` with TensorFlow Lite Micro (`TensorFlowLite.h` / `Arduino_TensorFlowLite`).
   - Allocate a fixed `constexpr int kTensorArenaSize = ...;` (start at `64 * 1024` or `128 * 1024`).
   - Copy quantized image bytes into `input->data.int8`, call `interpreter->Invoke()`, and read `output->data.int8`.
   - Measure inference latency with `micros()` over `Serial.println(...)`.

## 3. Validation Checklist

- [ ] Verify `.tflite` file size fits board Flash (print size in KB).
- [ ] Run a local Python check comparing PyTorch FP32 vs `.tflite` INT8 accuracy on validation chips before flashing.
- [ ] Confirm `tensor_arena` fits in board SRAM during Arduino IDE / `arduino-cli` compile.
