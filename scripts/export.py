"""Export any Space_DP model (mobilenet, vit_student, yolov8, vit_teacher) to FP32 ONNX and INT8 ONNX inside export_onnx/.

Examples:
    python scripts/export.py --model vit_student
    python scripts/export.py --model mobilenet
    python scripts/export.py --model yolov8
    python scripts/export.py --model vit_teacher
    python scripts/export.py --model vit_student --checkpoint checkpoints/vit_from_foundation_.../best.pt
"""

import argparse
import gc
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Dict, List, Optional

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.preprocess import quant_pre_process
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPORT_DIR = REPO_ROOT / "export_onnx"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import XViewDetectionDataset, load_xview_detection_split
from src.models import build_model
from src.utils import export_onnx, find_latest_checkpoint, load_weights

MODEL_ALIASES: Dict[str, str] = {
    "mobilenet": "mobilenet",
    "cnn": "mobilenet",
    "cnn_from_yolov8": "mobilenet",
    "vit_student": "vit_student",
    "tiny_vit": "vit_student",
    "vit": "vit_student",
    "vit_from_foundation": "vit_student",
    "yolov8": "yolov8",
    "yolo": "yolov8",
    "vit_teacher": "vit_teacher",
    "dino": "vit_teacher",
    "dinov2": "vit_teacher",
}

AUTO_PATTERNS: Dict[str, List[str]] = {
    "mobilenet": ["cnn_from_yolov8*/best.pt", "mobilenet_xview*/best.pt"],
    "vit_student": ["vit_from_foundation*/best.pt", "vit_student_xview*/best.pt"],
    "yolov8": ["yolov8_vehicle*/weights/best.pt"],
    "vit_teacher": ["vit_teacher_xview*/best.pt"],
}


class XViewCalibrationReader(CalibrationDataReader):
    """Stream 640x640 RGB [0, 1] chips to ONNX Runtime static INT8 calibrator."""

    def __init__(self, input_name: str, samples: List[np.ndarray]) -> None:
        self._iter = iter([{input_name: s} for s in samples])

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        return next(self._iter, None)


def resolve_checkpoint(model_type: str, checkpoint_arg: str, checkpoints_dir: Path) -> Optional[Path]:
    """Find explicit checkpoint or most recent matching run in checkpoints/."""
    if checkpoint_arg and checkpoint_arg.lower() != "auto":
        p = Path(checkpoint_arg)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    candidates: List[Path] = []
    for pattern in AUTO_PATTERNS.get(model_type, []):
        found = find_latest_checkpoint(checkpoints_dir, pattern)
        if found is not None:
            candidates.append(found)
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)

    if model_type == "yolov8":
        fallback = checkpoints_dir / "yolov8n.pt"
        if fallback.is_file():
            return fallback
    return None


def load_calibration_samples(config: dict, imgsz: int, n_samples: int) -> List[np.ndarray]:
    """Load full-size 640x640 xView chips containing vehicles for accurate static INT8 calibration."""
    try:
        from PIL import Image

        yaml_rel = config.get("xview", {}).get("data_yaml", "config/xview_yolo.yaml")
        data_cfg = load_config(REPO_ROOT / yaml_rel)
        # Scan enough validation entries to pick full 640x640 chips with vehicles (avoids 98%-black border strips)
        paths, boxes = load_xview_detection_split(data_cfg, "val", project_root=REPO_ROOT, max_samples=max(200, n_samples * 6))
        samples: List[np.ndarray] = []
        for p, b in zip(paths, boxes):
            if len(b) == 0:
                continue
            with Image.open(p) as im:
                im = im.convert("RGB")
                if im.size != (imgsz, imgsz):
                    continue
                arr = np.asarray(im, dtype=np.float32) / 255.0
            samples.append(np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...]))
            if len(samples) >= n_samples:
                break
        if samples:
            print(f"[Calib] Loaded {len(samples)} full {imgsz}x{imgsz} xView vehicle chips for INT8 calibration.")
            return samples
    except Exception as exc:
        print(f"[Calib] WARNING: Could not load xView chips ({exc}); falling back to synthetic calibration data.")

    rng = np.random.default_rng(42)
    return [rng.random((1, 3, imgsz, imgsz), dtype=np.float32) for _ in range(max(4, min(n_samples, 16)))]


def export_fp32_model(model_type: str, ckpt_path: Optional[Path], config: dict, out_fp32: Path, imgsz: int, opset: int = 12) -> Path:
    """Export the selected model to FP32 ONNX (default opset 12 for Jetson Nano JetPack 4.x compatibility)."""
    out_fp32.parent.mkdir(parents=True, exist_ok=True)

    if model_type == "yolov8":
        from ultralytics import YOLO

        weights = str(ckpt_path) if ckpt_path else config.get("model", {}).get("yolov8", {}).get("model_name", "yolov8s.pt")
        print(f"[Export] Loading YOLOv8 from: {weights} (opset={opset})")
        yolo = YOLO(weights)
        exported = Path(yolo.export(format="onnx", imgsz=imgsz, opset=opset, simplify=True, dynamic=False))
        if exported.resolve() != out_fp32.resolve():
            shutil.move(str(exported), str(out_fp32))
        onnx.checker.check_model(str(out_fp32))
        print(f"[ONNX FP32] Saved to: {out_fp32} ({out_fp32.stat().st_size / 1024:.1f} KB)")
        return out_fp32

    model = build_model(config, device=torch.device("cpu"), model_type=model_type)
    if ckpt_path is not None:
        print(f"[Export] Loading {model_type} weights from: {ckpt_path}")
        model = load_weights(model, ckpt_path, device=torch.device("cpu"))
    else:
        print(f"[Export] WARNING: No trained checkpoint found for '{model_type}'; exporting initialized weights.")

    model.eval()

    # Pre-bake DINOv2 bicubic positional embeddings for fixed padded resolution so ONNX exports cleanly
    if model_type == "vit_teacher" and hasattr(model, "backbone") and hasattr(model, "padded_size"):
        with torch.no_grad():
            ps = int(model.padded_size)
            n_patches = (ps // int(model.patch_size)) ** 2
            dummy_tok = torch.zeros(1, 1 + n_patches, int(model.backbone.embed_dim))
            model.backbone.pos_embed = nn.Parameter(model.backbone.interpolate_pos_encoding(dummy_tok, ps, ps))

    return export_onnx(model, out_fp32, imgsz=imgsz, opset_version=opset)


def quantize_to_int8(
    fp32_path: Path,
    int8_path: Path,
    model_type: str,
    quant_mode: str,
    config: dict,
    imgsz: int,
    calib_samples: int,
    opset: int = 12,
) -> Path:
    """Quantize an FP32 ONNX model to INT8 ONNX while preserving the target opset (<=12 uses per-tensor)."""
    mode = quant_mode
    if mode == "auto":
        mode = "dynamic" if model_type == "vit_teacher" else "static"

    # Per-channel QDQ requires ONNX opset >= 13; opset 12 (Jetson JetPack 4.x) must use per_channel=False
    per_channel = opset >= 13

    with tempfile.TemporaryDirectory() as tmp_dir:
        prep_path = Path(tmp_dir) / "preprocessed.onnx"
        try:
            quant_pre_process(
                str(fp32_path),
                str(prep_path),
                skip_symbolic_shape=True,
            )
            quant_input = prep_path
        except Exception:
            quant_input = fp32_path

        if mode == "dynamic":
            print(f"[ONNX INT8] Running dynamic INT8 weight quantization on {fp32_path.name} (opset={opset}, per_channel={per_channel})...")
            quantize_dynamic(
                model_input=str(quant_input),
                model_output=str(int8_path),
                op_types_to_quantize=["MatMul", "Gemm"],
                per_channel=per_channel,
                weight_type=QuantType.QInt8,
            )
        else:
            sess_tmp = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
            input_name = sess_tmp.get_inputs()[0].name
            del sess_tmp

            # Keep final 1x1 detection logit/DFL projection convs in FP32 so unbounded logits aren't clipped
            onnx_graph = onnx.load(str(quant_input)).graph
            head_pat = re.compile(r"(/model\.22/(cv[23]\.\d+/cv[23]\.\d+\.2|dfl)/|det_head\.3)")
            exclude_nodes = [n.name for n in onnx_graph.node if n.op_type == "Conv" and head_pat.search(n.name)]
            del onnx_graph

            samples = load_calibration_samples(config, imgsz=imgsz, n_samples=calib_samples)
            print(
                f"[ONNX INT8] Running static QDQ INT8 quantization ({len(samples)} calibration chips, "
                f"opset={opset}, per_channel={per_channel}, {len(exclude_nodes)} final head convs kept in FP32)..."
            )
            quantize_static(
                model_input=str(quant_input),
                model_output=str(int8_path),
                calibration_data_reader=XViewCalibrationReader(input_name, samples),
                quant_format=QuantFormat.QDQ,
                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                nodes_to_exclude=exclude_nodes,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=per_channel,
            )

    onnx.checker.check_model(str(int8_path))
    m_out = onnx.load(str(int8_path))
    op_ver = max((o.version for o in m_out.opset_import if o.domain in ("", "ai.onnx")), default=opset)
    print(f"[ONNX INT8] Saved to: {int8_path} ({int8_path.stat().st_size / 1024:.1f} KB, opset={op_ver}, ir={m_out.ir_version})")
    return int8_path


def verify_exports(fp32_path: Path, int8_path: Optional[Path], imgsz: int) -> None:
    """Run a quick ONNX Runtime check comparing FP32 and INT8 sizes and outputs."""
    rng = np.random.default_rng(0)
    x = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)

    s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    in_fp32 = s_fp32.get_inputs()[0].name
    y_fp32 = s_fp32.run(None, {in_fp32: x})[0]
    fp32_kb = fp32_path.stat().st_size / 1024.0

    print("\n=== Export Verification Summary ===")
    print(f"FP32 ONNX : {fp32_path} | {fp32_kb:,.1f} KB | input='{in_fp32}' (1,3,{imgsz},{imgsz}) -> output={y_fp32.shape}")

    if int8_path is not None and int8_path.is_file():
        s_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        in_int8 = s_int8.get_inputs()[0].name
        y_int8 = s_int8.run(None, {in_int8: x})[0]
        int8_kb = int8_path.stat().st_size / 1024.0
        ratio = fp32_kb / max(int8_kb, 1e-6)
        cos = float(
            np.dot(y_fp32.ravel(), y_int8.ravel())
            / (np.linalg.norm(y_fp32.ravel()) * np.linalg.norm(y_int8.ravel()) + 1e-9)
        )
        mae = float(np.mean(np.abs(y_fp32 - y_int8)))
        print(
            f"INT8 ONNX : {int8_path} | {int8_kb:,.1f} KB ({ratio:.2f}x smaller) | "
            f"cosine_sim={cos:.4f} | mean_abs_diff={mae:.4f}"
        )
    print("===================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Space_DP model to FP32 ONNX & INT8 ONNX into export_onnx/")
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        required=True,
        choices=sorted(MODEL_ALIASES.keys()),
        help="Model to export: mobilenet | vit_student | yolov8 | vit_teacher (or aliases)",
    )
    parser.add_argument("--checkpoint", "-c", type=str, default="auto", help="Path to .pt checkpoint (default: auto)")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "config" / "config.yaml"), help="Config YAML")
    parser.add_argument("--output-dir", "-o", type=str, default=str(DEFAULT_EXPORT_DIR), help="Output directory (default: export_onnx/)")
    parser.add_argument("--name", type=str, default=None, help="Base filename without extension (default: model name)")
    parser.add_argument("--img-size", dest="img_size", type=int, default=None, help="Input size (default: 640)")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version (default: 12 for Jetson Nano JetPack 4.x)")
    parser.add_argument(
        "--quant-mode",
        dest="quant_mode",
        type=str,
        default="auto",
        choices=["auto", "static", "dynamic"],
        help="INT8 quantization mode (default: auto -> static QDQ for CNN/TinyViT/YOLO, dynamic for DINOv2)",
    )
    parser.add_argument("--calib-samples", dest="calib_samples", type=int, default=32, help="xView calibration chips for static INT8")
    parser.add_argument("--skip-int8", dest="skip_int8", action="store_true", help="Export FP32 ONNX only")
    parser.add_argument("--int8-only", dest="int8_only", action="store_true", help="Keep only the INT8 ONNX model in output_dir")
    args = parser.parse_args()

    model_type = MODEL_ALIASES[args.model.lower()]
    config = load_config(args.config)
    imgsz = int(args.img_size or config.get("xview", {}).get("img_size", 640))
    checkpoints_dir = REPO_ROOT / config.get("paths", {}).get("checkpoints_dir", "checkpoints")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_name = args.name or model_type
    fp32_path = out_dir / f"{base_name}.onnx"
    int8_path = None if args.skip_int8 else (out_dir / f"{base_name}_int8.onnx")

    ckpt_path = resolve_checkpoint(model_type, args.checkpoint, checkpoints_dir)
    export_fp32_model(model_type, ckpt_path, config, fp32_path, imgsz=imgsz, opset=args.opset)
    gc.collect()

    if int8_path is not None:
        quantize_to_int8(
            fp32_path=fp32_path,
            int8_path=int8_path,
            model_type=model_type,
            quant_mode=args.quant_mode,
            config=config,
            imgsz=imgsz,
            calib_samples=args.calib_samples,
            opset=args.opset,
        )
        gc.collect()

    verify_exports(fp32_path, int8_path, imgsz=imgsz)

    if args.int8_only and int8_path is not None and fp32_path.is_file():
        fp32_path.unlink()
        print(f"[Export] Removed intermediate FP32 model; kept only: {int8_path}")


if __name__ == "__main__":
    main()
