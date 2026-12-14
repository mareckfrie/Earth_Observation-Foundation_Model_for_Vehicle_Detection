"""Standalone ONNX Runtime inference & FP32/INT8 benchmark script (lives inside export_onnx/).

Requires only `numpy`, `onnxruntime`, and `Pillow` for `--source` edge inference (Jetson Nano / CPU).
Supports multi-scale + sliding-window 640x640 tiling (`--scales auto`) so models trained on fixed 0.30 m/px
xView imagery generalize cleanly to variable-GSD datasets like DIOR (800x800, 0.1m-1.2m GSD) and DOTA.

Examples:
    # 1. Inference on DIOR / DOTA / any external image or folder (multi-scale + tiling active by default):
    python export_onnx/inference.py --onnx export_onnx/yolov8_int8.onnx --source path/to/dior_images/ --save-vis

    # 2. Fast single-pass 640x640 edge inference (when input is already ~0.3m/px 640x640):
    python export_onnx/inference.py --onnx export_onnx/vit_student_int8.onnx --source chip.jpg --scales 1.0

    # 3. Side-by-side FP32 vs INT8 benchmark on xView validation split:
    python export_onnx/inference.py --onnx export_onnx/yolov8.onnx --compare-onnx export_onnx/yolov8_int8.onnx --max-samples 64
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
BOX_PRIOR_NORM = 0.025  # 16 px @ 640x640 (matches src/models.py)


def load_rgb_image(image_path: Path) -> Image.Image:
    """Load 8-bit, 16-bit, grayscale, or RGBA satellite/aerial image cleanly as 8-bit RGB."""
    with Image.open(image_path) as img:
        if img.mode == "RGB":
            return img.copy()
        if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(img, dtype=np.float32)
            lo, hi = float(np.percentile(arr, 1.0)), float(np.percentile(arr, 99.5))
            arr = np.clip((arr - lo) / max(hi - lo, 1e-5) * 255.0, 0.0, 255.0).astype(np.uint8)
            return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")
        return img.convert("RGB")


def numpy_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    max_det: int = 300,
    iomin_threshold: float = 0.80,
) -> np.ndarray:
    """Pure-NumPy NMS (+ nested-box IoMin suppression across multi-scale predictions)."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
        iomin = inter / (np.minimum(areas[i], areas[rest]) + 1e-7)
        order = rest[(iou <= iou_threshold) & (iomin <= iomin_threshold)]

    return np.array(keep, dtype=np.int64)


def preprocess_chip(
    image_path: Path,
    imgsz: int = 640,
    letterbox: bool = False,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[float, float, float, float]]:
    """Single-chip 640x640 preprocessing used for xView validation benchmarking."""
    img = load_rgb_image(image_path)
    w, h = img.size
    if w < 2 or h < 2:
        return np.zeros((1, 3, imgsz, imgsz), dtype=np.float32), (w, h), (0.0, 0.0, 1.0, 1.0)

    if (h, w) == (imgsz, imgsz):
        arr = np.asarray(img, dtype=np.float32) / 255.0
        pad_box = (0.0, 0.0, 1.0, 1.0)
    elif letterbox:
        r = min(imgsz / float(w), imgsz / float(h))
        new_w, new_h = int(round(w * r)), int(round(h * r))
        left = int(round((imgsz - new_w) / 2.0 - 0.1))
        top = int(round((imgsz - new_h) / 2.0 - 0.1))
        resized = img.resize((new_w, new_h), Image.BILINEAR) if (w, h) != (new_w, new_h) else img
        arr = np.full((imgsz, imgsz, 3), 114.0 / 255.0, dtype=np.float32)
        arr[top : top + new_h, left : left + new_w, :] = np.asarray(resized, dtype=np.float32) / 255.0
        pad_box = (left / float(imgsz), top / float(imgsz), new_w / float(imgsz), new_h / float(imgsz))
    elif h <= imgsz and w <= imgsz:
        arr = np.zeros((imgsz, imgsz, 3), dtype=np.float32)
        arr[:h, :w, :] = np.asarray(img, dtype=np.float32) / 255.0
        pad_box = (0.0, 0.0, w / float(imgsz), h / float(imgsz))
    else:
        img = img.resize((imgsz, imgsz), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        pad_box = (0.0, 0.0, 1.0, 1.0)

    x = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    return np.ascontiguousarray(x), (w, h), pad_box


def unpad_boxes(boxes: np.ndarray, pad_box: Tuple[float, float, float, float]) -> np.ndarray:
    """Map normalized [0, 1] canvas boxes back to normalized [0, 1] original image coordinates."""
    if len(boxes) == 0:
        return boxes
    lx, ty, sw, sh = pad_box
    out = boxes.copy()
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - lx) / max(sw, 1e-6), 0.0, 1.0)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - ty) / max(sh, 1e-6), 0.0, 1.0)
    return out


def detect_head_kind(output_shape: Tuple[Any, ...], imgsz: int) -> Tuple[str, float]:
    """Auto-detect model head ('classifier', 'vit_det', 'yolo_det') and grid_scale from ONNX output shape."""
    ndim = len(output_shape)
    if ndim == 2:
        return "classifier", 1.0
    if ndim == 3:
        return "yolo_det", 1.0
    if ndim == 4:
        h_g = output_shape[2] if isinstance(output_shape[2], int) else 0
        pad_14 = (14 - imgsz % 14) % 14
        dino_grid = 2 * ((imgsz + pad_14) // 14)
        grid_scale = (imgsz / float(imgsz + pad_14)) if h_g == dino_grid else 1.0
        return "vit_det", grid_scale
    raise ValueError(f"Unsupported ONNX output shape: {output_shape}")


def decode_vit_numpy(
    pred_map: np.ndarray,
    grid_scale: float = 1.0,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    top_k: int = 600,
    max_det: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy decoder for TinyViT (1, 5, 80, 80) and DINOv2 (1, 5, 92, 92) outputs."""
    pm = pred_map[0].astype(np.float32)
    _, h_g, w_g = pm.shape
    scores = (1.0 / (1.0 + np.exp(-np.clip(pm[0], -40.0, 40.0)))).reshape(-1)
    keep = scores >= conf_threshold
    if not np.any(keep):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    gy, gx = np.meshgrid(np.arange(h_g, dtype=np.float32), np.arange(w_g, dtype=np.float32), indexing="ij")
    dx = 2.0 / (1.0 + np.exp(-np.clip(pm[1], -40.0, 40.0))) - 0.5
    dy = 2.0 / (1.0 + np.exp(-np.clip(pm[2], -40.0, 40.0))) - 0.5
    xc = ((gx + dx) / float(w_g)) / grid_scale
    yc = ((gy + dy) / float(h_g)) / grid_scale
    bw = (BOX_PRIOR_NORM * np.exp(np.clip(pm[3], -2.5, 3.5))) / grid_scale
    bh = (BOX_PRIOR_NORM * np.exp(np.clip(pm[4], -2.5, 3.5))) / grid_scale

    x1 = np.clip(xc - 0.5 * bw, 0.0, 1.0).reshape(-1)[keep]
    y1 = np.clip(yc - 0.5 * bh, 0.0, 1.0).reshape(-1)[keep]
    x2 = np.clip(xc + 0.5 * bw, 0.0, 1.0).reshape(-1)[keep]
    y2 = np.clip(yc + 0.5 * bh, 0.0, 1.0).reshape(-1)[keep]
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    scores = scores[keep]

    if len(scores) > top_k:
        idx = np.argpartition(scores, -top_k)[-top_k:]
        boxes, scores = boxes[idx], scores[idx]
    nms_idx = numpy_nms(boxes, scores, iou_threshold=iou_threshold, max_det=max_det)
    return boxes[nms_idx], scores[nms_idx]


def decode_yolo_numpy(
    raw_out: np.ndarray,
    imgsz: int,
    conf_threshold: float,
    iou_threshold: float = 0.45,
    max_det: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy decoder for Ultralytics YOLOv8 (1, 5, 8400) output."""
    pred = raw_out[0]
    if pred.shape[0] > pred.shape[1] and pred.shape[1] <= 32:
        pred = pred.T
    scores = pred[4:].max(axis=0) if pred.shape[0] > 5 else pred[4]
    keep = scores >= conf_threshold
    if not np.any(keep):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    xywh = pred[:4, keep].T.astype(np.float32)
    scores_k = scores[keep].astype(np.float32)
    xc, yc, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
    boxes = np.stack(
        [
            np.clip((xc - 0.5 * bw) / float(imgsz), 0.0, 1.0),
            np.clip((yc - 0.5 * bh) / float(imgsz), 0.0, 1.0),
            np.clip((xc + 0.5 * bw) / float(imgsz), 0.0, 1.0),
            np.clip((yc + 0.5 * bh) / float(imgsz), 0.0, 1.0),
        ],
        axis=1,
    )
    if len(scores_k) > 1000:
        idx = np.argpartition(scores_k, -1000)[-1000:]
        boxes, scores_k = boxes[idx], scores_k[idx]
    nms_idx = numpy_nms(boxes, scores_k, iou_threshold=iou_threshold, max_det=max_det)
    return boxes[nms_idx], scores_k[nms_idx]


def _tile_starts(length: int, crop_sz: int, overlap: float = 0.20) -> List[int]:
    """Compute sliding-window start positions covering [0, length) without losing edge objects."""
    if length <= crop_sz:
        return [0]
    stride = max(1, int(round(crop_sz * (1.0 - overlap))))
    starts = list(range(0, length - crop_sz, stride))
    if not starts or starts[-1] != length - crop_sz:
        starts.append(length - crop_sz)
    return starts


def infer_multiscale_tiled(
    sess: ort.InferenceSession,
    in_name: str,
    img: Image.Image,
    imgsz: int,
    head_kind: str,
    grid_scale: float,
    conf: float,
    iou: float,
    scales: Sequence[float],
    max_det: int = 500,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Multi-scale sliding-window detector adapting variable-GSD images (DIOR, DOTA, etc.) to xView 0.30m/px."""
    w, h = img.size
    pad_val = 114.0 / 255.0 if head_kind == "yolo_det" else 0.0
    merged_boxes: List[np.ndarray] = []
    merged_scores: List[np.ndarray] = []
    max_raw_conf = 0.0

    for s in scales:
        crop_sz = max(32, int(round(imgsz / float(s))))
        xs = _tile_starts(w, crop_sz, overlap=0.20)
        ys = _tile_starts(h, crop_sz, overlap=0.20)

        for y0 in ys:
            for x0 in xs:
                x1_c, y1_c = min(w, x0 + crop_sz), min(h, y0 + crop_sz)
                cw, ch = x1_c - x0, y1_c - y0
                nw = min(imgsz, max(8, int(round(cw * s))))
                nh = min(imgsz, max(8, int(round(ch * s))))

                crop = img.crop((x0, y0, x1_c, y1_c))
                if (cw, ch) != (nw, nh):
                    crop = crop.resize((nw, nh), Image.BILINEAR)

                canvas = np.full((imgsz, imgsz, 3), pad_val, dtype=np.float32)
                canvas[:nh, :nw, :] = np.asarray(crop, dtype=np.float32) / 255.0
                inp = np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None, ...])

                raw = sess.run(None, {in_name: inp})[0]
                if head_kind == "yolo_det":
                    tile_max = float(raw[0, 4:].max()) if raw.shape[1] >= 5 else 0.0
                    boxes, scores = decode_yolo_numpy(raw, imgsz=imgsz, conf_threshold=conf, iou_threshold=iou)
                else:
                    tile_max = float(1.0 / (1.0 + np.exp(-np.clip(raw[0, 0].max(), -40.0, 40.0))))
                    boxes, scores = decode_vit_numpy(raw, grid_scale=grid_scale, conf_threshold=conf, iou_threshold=iou)
                max_raw_conf = max(max_raw_conf, tile_max)

                if len(boxes) == 0:
                    continue

                # Discard spurious boxes centered inside the padded border margin
                cx_px = 0.5 * (boxes[:, 0] + boxes[:, 2]) * imgsz
                cy_px = 0.5 * (boxes[:, 1] + boxes[:, 3]) * imgsz
                valid = (cx_px < nw) & (cy_px < nh)
                boxes, scores = boxes[valid], scores[valid]
                if len(boxes) == 0:
                    continue

                eff_sx = nw / float(max(cw, 1))
                eff_sy = nh / float(max(ch, 1))
                b_img = boxes.copy()
                b_img[:, [0, 2]] = np.clip(((boxes[:, [0, 2]] * imgsz) / eff_sx + x0) / float(w), 0.0, 1.0)
                b_img[:, [1, 3]] = np.clip(((boxes[:, [1, 3]] * imgsz) / eff_sy + y0) / float(h), 0.0, 1.0)
                non_empty = ((b_img[:, 2] - b_img[:, 0]) * w >= 2.0) & ((b_img[:, 3] - b_img[:, 1]) * h >= 2.0)
                if np.any(non_empty):
                    merged_boxes.append(b_img[non_empty])
                    merged_scores.append(scores[non_empty])

    if not merged_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), max_raw_conf

    cat_boxes = np.concatenate(merged_boxes, axis=0)
    cat_scores = np.concatenate(merged_scores, axis=0)
    keep = numpy_nms(cat_boxes, cat_scores, iou_threshold=iou, max_det=max_det)
    return cat_boxes[keep], cat_scores[keep], max_raw_conf


def save_visualization(
    image_path: Path,
    out_path: Path,
    boxes_norm: np.ndarray,
    scores: np.ndarray,
    cls_info: Optional[Tuple[int, float]] = None,
) -> None:
    """Draw predicted vehicle bounding boxes or classification label onto the image."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis = load_rgb_image(image_path)
    w, h = vis.size
    draw = ImageDraw.Draw(vis)

    if cls_info is not None:
        pred_cls, prob = cls_info
        label = f"{'VEHICLE' if pred_cls == 1 else 'BACKGROUND'} ({prob:.1%})"
        color = (0, 220, 90) if pred_cls == 1 else (220, 80, 80)
        draw.rectangle([4, 4, 240, 28], fill=(0, 0, 0))
        draw.text((8, 8), label, fill=color)
    else:
        line_w = max(2, min(4, max(w, h) // 600))
        for box, sc in zip(boxes_norm.tolist(), scores.tolist()):
            x1, y1 = max(0.0, min(w, box[0] * w)), max(0.0, min(h, box[1] * h))
            x2, y2 = max(0.0, min(w, box[2] * w)), max(0.0, min(h, box[3] * h))
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 100), width=line_w)
            draw.text((x1 + 2, max(0.0, y1 - 12)), f"{sc:.2f}", fill=(255, 230, 0))

    vis.save(out_path)


def create_session(onnx_path: Path, provider: str = "auto") -> Tuple[ort.InferenceSession, str, int]:
    """Create ONNX Runtime session and return (session, input_name, imgsz)."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    avail = ort.get_available_providers()
    if provider in ("cuda", "auto") and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = sess.get_inputs()[0]
    imgsz = int(inp.shape[-1]) if isinstance(inp.shape[-1], int) else 640
    return sess, inp.name, imgsz


def parse_scales(scales_arg: str, w: int, h: int) -> List[float]:
    """Resolve '--scales auto' or comma-separated scale factors for variable-GSD satellite/aerial images."""
    if scales_arg.strip().lower() != "auto":
        vals = [float(s) for s in scales_arg.split(",") if s.strip()]
        return vals or [1.0]
    # Images <= 1200px (e.g. 800x800 DIOR, 640x640 xView, 256x256 DOTA chips):
    #   1.0 = native 0.3m/px, 0.5 = close-up 0.10-0.15m/px (40px->20px), 2.0 = high-altitude 0.6-1.0m/px (7px->14px)
    if max(w, h) <= 1200:
        return [1.0, 0.5, 2.0]
    # Large full scenes (> 1200px, e.g. 2000x5000 DOTA): tile at 1.0x (640) and 0.5x (1280) without slow 320px grid
    return [1.0, 0.5]


def run_on_source(
    onnx_path: Path,
    source: Path,
    conf: float,
    iou: float,
    scales_arg: str,
    provider: str,
    vis_dir: Optional[Path],
    max_samples: Optional[int],
) -> None:
    """Run standalone ONNX inference on a single image or a folder of images (zero PyTorch dependency)."""
    sess, in_name, imgsz = create_session(onnx_path, provider=provider)
    head_kind, grid_scale = detect_head_kind(tuple(sess.get_outputs()[0].shape), imgsz)

    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = [p for p in sorted(source.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        if max_samples and max_samples > 0:
            images = images[:max_samples]
    else:
        raise FileNotFoundError(f"Source path not found: {source}")

    print(
        f"[ONNX Inference] Model={onnx_path.name} ({head_kind}, {imgsz}x{imgsz}, scales={scales_arg}) | "
        f"Images={len(images)} | conf>={conf:.2f}"
    )
    for img_path in images:
        t0 = time.perf_counter()
        if head_kind == "classifier":
            x, (w, h), _ = preprocess_chip(img_path, imgsz=imgsz, letterbox=False)
            raw = sess.run(None, {in_name: x})[0]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            logits = raw[0]
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            pred_cls = int(np.argmax(probs))
            label = "vehicle" if pred_cls == 1 else "background"
            print(f"  {img_path.name:<32} -> {label:<10} (p_vehicle={probs[1]:.2%}) | {dt_ms:.1f} ms")
            if vis_dir is not None:
                save_visualization(img_path, vis_dir / f"{onnx_path.stem}_{img_path.name}", np.empty((0, 4)), np.empty((0,)), (pred_cls, float(probs[1])))
        else:
            img = load_rgb_image(img_path)
            w, h = img.size
            scales = parse_scales(scales_arg, w, h)
            boxes, scores, max_raw = infer_multiscale_tiled(
                sess=sess,
                in_name=in_name,
                img=img,
                imgsz=imgsz,
                head_kind=head_kind,
                grid_scale=grid_scale,
                conf=conf,
                iou=iou,
                scales=scales,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            info = f"max_conf={scores[0]:.2f}" if len(scores) > 0 else f"max_raw_score={max_raw:.2f}"
            print(f"  {img_path.name:<32} ({w}x{h}) -> {len(boxes):3d} vehicles ({info}) | {dt_ms:.1f} ms")
            if vis_dir is not None:
                save_visualization(img_path, vis_dir / f"{onnx_path.stem}_{img_path.name}", boxes, scores)

    if vis_dir is not None:
        print(f"[ONNX Inference] Saved annotated visualizations to: {vis_dir}")


def benchmark_on_xview(
    onnx_path: Path,
    config_path: str,
    split: str,
    max_samples: Optional[int],
    conf: float,
    iou: float,
    provider: str,
    vis_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Benchmark ONNX model on xView split (accuracy/F1 or mAP50/mAP95 + latency & FPS)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import torch
    from src.config import load_config
    from src.dataset import load_xview_detection_split, load_xview_split
    from src.utils import compute_classification_metrics, compute_detection_map

    config = load_config(config_path)
    sess, in_name, imgsz = create_session(onnx_path, provider=provider)
    head_kind, grid_scale = detect_head_kind(tuple(sess.get_outputs()[0].shape), imgsz)
    yaml_rel = config.get("xview", {}).get("data_yaml", "config/xview_yolo.yaml")
    data_cfg = load_config(REPO_ROOT / yaml_rel)
    cap = None if (max_samples is not None and max_samples <= 0) else max_samples

    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    for _ in range(2):
        sess.run(None, {in_name: dummy})

    latencies_ms: List[float] = []
    size_kb = onnx_path.stat().st_size / 1024.0

    if head_kind == "classifier":
        paths, labels = load_xview_split(data_cfg, split, project_root=REPO_ROOT, max_samples=cap)
        preds: List[int] = []
        for idx, p in enumerate(paths):
            x, _, _ = preprocess_chip(p, imgsz=imgsz, letterbox=False)
            t0 = time.perf_counter()
            logits = sess.run(None, {in_name: x})[0][0]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            pred_cls = int(np.argmax(probs))
            preds.append(pred_cls)
            if vis_dir is not None and idx < 8:
                save_visualization(p, vis_dir / f"{onnx_path.stem}_{p.name}", np.empty((0, 4)), np.empty((0,)), (pred_cls, float(probs[1])))

        cls_metrics = compute_classification_metrics(torch.tensor(preds), torch.tensor(labels), target_class_idx=1)
        mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        return {
            "onnx": onnx_path.name,
            "kind": head_kind,
            "size_kb": size_kb,
            "samples": len(paths),
            "mean_ms": mean_ms,
            "fps": 1000.0 / max(mean_ms, 1e-6),
            **cls_metrics,
        }

    paths, gt_boxes_np = load_xview_detection_split(data_cfg, split, project_root=REPO_ROOT, max_samples=cap)
    all_pred_boxes: List[torch.Tensor] = []
    all_pred_scores: List[torch.Tensor] = []
    all_gt_boxes: List[torch.Tensor] = []
    total_conf_dets = 0
    eval_conf = min(conf, 0.01)
    use_letterbox = head_kind == "yolo_det"

    for idx, (p, gt_np) in enumerate(zip(paths, gt_boxes_np)):
        x, (w, h), pad_box = preprocess_chip(p, imgsz=imgsz, letterbox=use_letterbox)
        gt = np.zeros((0, 4), dtype=np.float32) if (w < 10 or h < 10) else gt_np.copy()
        all_gt_boxes.append(torch.from_numpy(gt))

        t0 = time.perf_counter()
        raw = sess.run(None, {in_name: x})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if head_kind == "yolo_det":
            boxes, scores = decode_yolo_numpy(raw, imgsz=imgsz, conf_threshold=eval_conf, iou_threshold=iou)
        else:
            boxes, scores = decode_vit_numpy(raw, grid_scale=grid_scale, conf_threshold=eval_conf, iou_threshold=iou)
        boxes = unpad_boxes(boxes, pad_box)

        all_pred_boxes.append(torch.from_numpy(boxes))
        all_pred_scores.append(torch.from_numpy(scores))
        vis_keep = scores >= conf
        total_conf_dets += int(np.sum(vis_keep))

        if vis_dir is not None and idx < 8:
            save_visualization(p, vis_dir / f"{onnx_path.stem}_{p.name}", boxes[vis_keep], scores[vis_keep])

    map_metrics = compute_detection_map(all_pred_boxes, all_pred_scores, all_gt_boxes)
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return {
        "onnx": onnx_path.name,
        "kind": head_kind,
        "size_kb": size_kb,
        "samples": len(paths),
        "mean_ms": mean_ms,
        "fps": 1000.0 / max(mean_ms, 1e-6),
        "dets_at_conf": total_conf_dets,
        **map_metrics,
    }


def print_benchmark_summary(res1: Dict[str, Any], res2: Optional[Dict[str, Any]] = None) -> None:
    """Pretty-print single model or FP32 vs INT8 comparison benchmark table."""
    print("\n=== Space_DP ONNX Runtime Benchmark ===")
    for r in [res1] + ([res2] if res2 is not None else []):
        if r["kind"] == "classifier":
            print(
                f"  {r['onnx']:<26} | {r['size_kb']:8.1f} KB | {r['mean_ms']:6.1f} ms/img ({r['fps']:5.1f} FPS) | "
                f"Acc={r['accuracy']:.2%} | F1={r['f1']:.2%} | IoU={r['iou']:.2%} (n={r['samples']})"
            )
        else:
            print(
                f"  {r['onnx']:<26} | {r['size_kb']:8.1f} KB | {r['mean_ms']:6.1f} ms/img ({r['fps']:5.1f} FPS) | "
                f"mAP50={r['map50']:.2%} | mAP95={r['map95']:.2%} | dets={r['dets_at_conf']} (n={r['samples']})"
            )
    if res2 is not None:
        ratio = res1["size_kb"] / max(res2["size_kb"], 1e-6)
        speedup = res1["mean_ms"] / max(res2["mean_ms"], 1e-6)
        print(f"  Compression: {ratio:.2f}x | Speed ratio: {speedup:.2f}x")
    print("=======================================\n")


def resolve_default_onnx() -> Path:
    """Pick the most recently exported .onnx file inside export_onnx/ when --onnx is omitted."""
    candidates = sorted(SCRIPT_DIR.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(
            f"No .onnx file found in {SCRIPT_DIR}. Run `python scripts/export.py --model <model>` first."
        )
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP ONNX / INT8 Inference & Benchmark Script")
    parser.add_argument("--onnx", "-m", type=str, default=None, help="Path to .onnx or _int8.onnx model (default: latest in export_onnx/)")
    parser.add_argument("--compare-onnx", dest="compare_onnx", type=str, default=None, help="Optional 2nd ONNX model for side-by-side comparison")
    parser.add_argument("--source", "-s", type=str, default=None, help="Image file or folder (omit to benchmark on xView split)")
    parser.add_argument(
        "--scales",
        type=str,
        default="auto",
        help="Multi-scale factors for --source (default: 'auto' -> 1.0,0.5,2.0 for <=1200px DIOR/chips, 1.0,0.5 for large scenes; pass '1.0' for fast single scale)",
    )
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="xView split when --source is omitted")
    parser.add_argument("--max-samples", dest="max_samples", type=int, default=64, help="Max images to evaluate (0 = full split)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for detections (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="ONNX Runtime execution provider")
    parser.add_argument("--save-vis", dest="save_vis", action="store_true", help="Save annotated prediction images to export_onnx/predictions/")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "config" / "config.yaml"), help="Config YAML (for xView benchmark)")
    args = parser.parse_args()

    onnx_path = Path(args.onnx).resolve() if args.onnx else resolve_default_onnx()
    vis_dir = (SCRIPT_DIR / "predictions") if args.save_vis else None

    if args.source:
        src_path = Path(args.source).resolve()
        run_on_source(
            onnx_path,
            src_path,
            conf=args.conf,
            iou=args.iou,
            scales_arg=args.scales,
            provider=args.provider,
            vis_dir=vis_dir,
            max_samples=args.max_samples,
        )
        if args.compare_onnx:
            run_on_source(
                Path(args.compare_onnx).resolve(),
                src_path,
                conf=args.conf,
                iou=args.iou,
                scales_arg=args.scales,
                provider=args.provider,
                vis_dir=vis_dir,
                max_samples=args.max_samples,
            )
        return

    res1 = benchmark_on_xview(
        onnx_path, config_path=args.config, split=args.split, max_samples=args.max_samples, conf=args.conf, iou=args.iou, provider=args.provider, vis_dir=vis_dir
    )
    res2 = None
    if args.compare_onnx:
        res2 = benchmark_on_xview(
            Path(args.compare_onnx).resolve(), config_path=args.config, split=args.split, max_samples=args.max_samples, conf=args.conf, iou=args.iou, provider=args.provider, vis_dir=vis_dir
        )
    print_benchmark_summary(res1, res2)


if __name__ == "__main__":
    main()
