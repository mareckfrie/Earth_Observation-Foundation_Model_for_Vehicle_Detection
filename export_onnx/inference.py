"""Standalone GPU/CPU ONNX Runtime inference & benchmark script for SSH / Jetson boards.

100% standalone (Python 3.6+ compatible): requires ONLY `numpy`, `onnxruntime` (or `onnxruntime-gpu`),
and `Pillow` — zero dependency on `torch`, `torchvision`, `pyyaml`, or `src/`.

Automatically saves predictions and benchmark metrics to `export_onnx/results/` (or `--output-dir`)
so you can inspect them over SSH or retrieve them with `scp`:
  - `results/predictions/`          : annotated images with bounding boxes & scores
  - `results/predictions.json`      : per-image bounding boxes (pixel & normalized), scores, latency
  - `results/predictions_summary.csv`: per-image counts, max confidence, and latency table
  - `results/benchmark_metrics.json`: GPU provider, mean/median/p95 latency (ms), FPS, model size, mAP50/mAP95
  - `results/benchmark_summary.txt` : formatted benchmark report

Examples (over SSH on GPU board):
    # 1. Run inference + GPU benchmark on an image or folder of images:
    python3 inference.py --source ./images --provider cuda

    # 2. Pure GPU latency/FPS benchmark (even without images on the board):
    python3 inference.py --provider cuda --benchmark-iters 100

    # 3. Compare two ONNX models side-by-side:
    python3 inference.py --onnx yolov8.onnx --compare-onnx yolov8_int8.onnx --source ./images
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import socket
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
BOX_PRIOR_NORM = 0.025  # 16 px @ 640x640 (matches src/models.py)
# Unified 1-class ID {0} OR raw multi-class xView road-vehicle IDs
XVIEW_VEHICLE_IDS = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 39, 40}


# ==============================================================================
# 1. Raw GeoTIFF / Image Loading, Preprocessing & Pure-NumPy Decoders (Py 3.6+)
# ==============================================================================

def _parse_tiff_ifd(image_path: Path) -> Dict[int, Any]:
    """Lightweight pure-Python TIFF / GeoTIFF IFD tag parser (reads bit-depth, layout, and GSD/GPS tags)."""
    tags = {}  # type: Dict[int, Any]
    try:
        with open(str(image_path), "rb") as f:
            hdr = f.read(8)
            if len(hdr) < 8 or hdr[:2] not in (b"II", b"MM"):
                return tags
            endian = "<" if hdr[:2] == b"II" else ">"
            magic, ifd_off = struct.unpack(endian + "HI", hdr[2:8])
            if magic != 42:
                return tags
            tags[-1] = endian
            f.seek(ifd_off)
            n_entries = struct.unpack(endian + "H", f.read(2))[0]
            raw_entries = [f.read(12) for _ in range(n_entries)]
            type_fmt = {
                1: ("B", 1),
                2: ("s", 1),
                3: ("H", 2),
                4: ("I", 4),
                5: ("II", 8),
                6: ("b", 1),
                8: ("h", 2),
                9: ("i", 4),
                11: ("f", 4),
                12: ("d", 8),
            }
            for ent in raw_entries:
                if len(ent) < 12:
                    continue
                tag, typ, cnt, val_off = struct.unpack(endian + "HHII", ent)
                if typ not in type_fmt or cnt <= 0 or cnt > 200000:
                    continue
                fmt_c, sz = type_fmt[typ]
                tot = cnt * sz
                if tot <= 4:
                    raw_b = ent[8 : 8 + tot]
                else:
                    f.seek(val_off)
                    raw_b = f.read(tot)
                if len(raw_b) < tot:
                    continue
                if typ == 2:
                    tags[tag] = raw_b.decode("latin1", errors="ignore").rstrip("\x00")
                elif typ == 5:
                    vals = struct.unpack(endian + "II" * cnt, raw_b)
                    out_r = tuple(vals[2 * i] / float(max(vals[2 * i + 1], 1)) for i in range(cnt))
                    tags[tag] = out_r[0] if cnt == 1 else out_r
                else:
                    vals = struct.unpack(endian + fmt_c * cnt, raw_b)
                    tags[tag] = vals[0] if cnt == 1 else vals
    except Exception:
        return {}
    return tags


def _as_tuple_ints(val: Any, default: int = 0) -> Tuple[int, ...]:
    if val is None:
        return (default,)
    if isinstance(val, (tuple, list)):
        return tuple(int(v) for v in val)
    return (int(val),)


def _decompress_packbits(data: bytes) -> bytes:
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        b = data[i]
        i += 1
        if b < 128:
            cnt = b + 1
            out.extend(data[i : i + cnt])
            i += cnt
        elif b > 128:
            cnt = 257 - b
            if i < n:
                out.extend(bytes([data[i]]) * cnt)
                i += 1
    return bytes(out)


def _read_tiff_array_pure(image_path: Path, tags: Dict[int, Any]) -> Optional[np.ndarray]:
    """Pure-Python + NumPy multi-band 8/16/32-bit TIFF pixel reader (zero rasterio/GDAL required)."""
    w = int(tags.get(256, 0))
    h = int(tags.get(257, 0))
    if w <= 0 or h <= 0:
        return None
    bps_t = _as_tuple_ints(tags.get(258, 8), 8)
    bps = bps_t[0]
    comp = int(tags.get(259, 1))
    spp = int(tags.get(277, len(bps_t)))
    planar = int(tags.get(284, 1))
    predictor = int(tags.get(317, 1))
    sfmt = _as_tuple_ints(tags.get(339, 1), 1)[0]
    endian = tags.get(-1, "<")

    if comp not in (1, 8, 32946, 32773):
        return None

    dtype_map = {
        (1, 8): "u1",
        (1, 16): endian + "u2",
        (1, 32): endian + "u4",
        (2, 8): "i1",
        (2, 16): endian + "i2",
        (2, 32): endian + "i4",
        (3, 32): endian + "f4",
        (3, 64): endian + "f8",
    }
    dt_str = dtype_map.get((sfmt, bps))
    if dt_str is None:
        return None
    dt = np.dtype(dt_str)

    def _decode_chunk(buf: bytes) -> bytes:
        if comp == 1:
            return buf
        if comp in (8, 32946):
            return zlib.decompress(buf)
        if comp == 32773:
            return _decompress_packbits(buf)
        return buf

    try:
        with open(str(image_path), "rb") as f:
            # Strip-based TIFF
            if 273 in tags and 279 in tags:
                offsets = _as_tuple_ints(tags[273])
                counts = _as_tuple_ints(tags[279])
                rps = int(tags.get(278, h))
                if planar == 1:
                    out = np.zeros((h, w, spp), dtype=dt)
                    row_cursor = 0
                    for off, bc in zip(offsets, counts):
                        rows = min(rps, h - row_cursor)
                        if rows <= 0:
                            break
                        f.seek(off)
                        chunk = np.frombuffer(_decode_chunk(f.read(bc)), dtype=dt)
                        expected = rows * w * spp
                        arr_s = chunk[:expected].reshape((rows, w, spp))
                        if predictor == 2:
                            arr_s = np.cumsum(arr_s, axis=1, dtype=dt)
                        out[row_cursor : row_cursor + rows] = arr_s
                        row_cursor += rows
                    return out
                else:
                    strips_per_band = max(1, len(offsets) // max(spp, 1))
                    bands = []
                    for b_idx in range(spp):
                        band = np.zeros((h, w), dtype=dt)
                        row_cursor = 0
                        for s_i in range(strips_per_band):
                            idx = b_idx * strips_per_band + s_i
                            if idx >= len(offsets):
                                break
                            rows = min(rps, h - row_cursor)
                            if rows <= 0:
                                break
                            f.seek(offsets[idx])
                            chunk = np.frombuffer(_decode_chunk(f.read(counts[idx])), dtype=dt)
                            arr_s = chunk[: rows * w].reshape((rows, w))
                            if predictor == 2:
                                arr_s = np.cumsum(arr_s, axis=1, dtype=dt)
                            band[row_cursor : row_cursor + rows] = arr_s
                            row_cursor += rows
                        bands.append(band)
                    return np.stack(bands, axis=-1)

            # Tiled TIFF / COG
            if 324 in tags and 325 in tags and 322 in tags and 323 in tags:
                tw, th = int(tags[322]), int(tags[323])
                offsets = _as_tuple_ints(tags[324])
                counts = _as_tuple_ints(tags[325])
                nx = (w + tw - 1) // tw
                ny = (h + th - 1) // th
                if planar == 1:
                    out = np.zeros((h, w, spp), dtype=dt)
                    for t_idx, (off, bc) in enumerate(zip(offsets, counts)):
                        ty, tx = (t_idx // nx) * th, (t_idx % nx) * tw
                        if ty >= h or tx >= w:
                            continue
                        f.seek(off)
                        chunk = np.frombuffer(_decode_chunk(f.read(bc)), dtype=dt)
                        tile = chunk[: th * tw * spp].reshape((th, tw, spp))
                        if predictor == 2:
                            tile = np.cumsum(tile, axis=1, dtype=dt)
                        ch_h, ch_w = min(th, h - ty), min(tw, w - tx)
                        out[ty : ty + ch_h, tx : tx + ch_w] = tile[:ch_h, :ch_w]
                    return out
                else:
                    tiles_per_band = nx * ny
                    bands = []
                    for b_idx in range(spp):
                        band = np.zeros((h, w), dtype=dt)
                        for t_i in range(tiles_per_band):
                            idx = b_idx * tiles_per_band + t_i
                            if idx >= len(offsets):
                                break
                            ty, tx = (t_i // nx) * th, (t_i % nx) * tw
                            f.seek(offsets[idx])
                            chunk = np.frombuffer(_decode_chunk(f.read(counts[idx])), dtype=dt)
                            tile = chunk[: th * tw].reshape((th, tw))
                            if predictor == 2:
                                tile = np.cumsum(tile, axis=1, dtype=dt)
                            ch_h, ch_w = min(th, h - ty), min(tw, w - tx)
                            band[ty : ty + ch_h, tx : tx + ch_w] = tile[:ch_h, :ch_w]
                        bands.append(band)
                    return np.stack(bands, axis=-1)
    except Exception:
        return None
    return None


def _stretch_raw_eo_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert raw 11-bit/16-bit/float multi-band satellite array (H, W[, C]) into natural 8-bit RGB."""
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[2] > 3:
        arr = arr[:, :, :3]

    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)

    rgb_f = arr.astype(np.float32)
    valid = np.max(rgb_f, axis=-1) > 0
    if not np.any(valid):
        return np.zeros(rgb_f.shape, dtype=np.uint8)

    out = np.zeros(rgb_f.shape, dtype=np.uint8)
    for c in range(3):
        ch = rgb_f[:, :, c]
        vals = ch[valid]
        lo = float(np.percentile(vals, 0.5))
        hi = float(np.percentile(vals, 99.5))
        scaled = np.clip((ch - lo) / max(hi - lo, 1e-5) * 255.0, 0.0, 255.0).astype(np.uint8)
        scaled[~valid] = 0
        out[:, :, c] = scaled
    return out


def _extract_geotiff_meta(tags: Dict[int, Any]) -> Dict[str, Any]:
    """Extract bit-depth, band count, GSD (meters/pixel), and GPS tiepoints from GeoTIFF IFD tags."""
    bps_t = _as_tuple_ints(tags.get(258, 8), 8)
    spp = int(tags.get(277, len(bps_t)))
    meta = {
        "is_tiff": bool(tags),
        "bit_depth": int(bps_t[0]),
        "bands": spp,
        "gsd_m": None,
        "is_lonlat": False,
        "tiepoint": None,
    }  # type: Dict[str, Any]

    sx, sy, i0, j0, x0, y0 = None, None, 0.0, 0.0, None, None
    if 33550 in tags and isinstance(tags[33550], (tuple, list)) and len(tags[33550]) >= 2:
        sx, sy = float(tags[33550][0]), float(tags[33550][1])
        if 33922 in tags and isinstance(tags[33922], (tuple, list)) and len(tags[33922]) >= 6:
            i0, j0 = float(tags[33922][0]), float(tags[33922][1])
            x0, y0 = float(tags[33922][3]), float(tags[33922][4])
    elif 34264 in tags and isinstance(tags[34264], (tuple, list)) and len(tags[34264]) >= 16:
        mat = tags[34264]
        sx, sy = abs(float(mat[0])), abs(float(mat[5]))
        x0, y0 = float(mat[3]), float(mat[7])

    if sx is not None and sy is not None and sx > 0 and sy > 0:
        if sx < 0.01 and sy < 0.01 and (x0 is None or (-180.5 <= x0 <= 180.5 and -90.5 <= y0 <= 90.5)):
            lat_rad = math.radians(y0 if y0 is not None else 0.0)
            gsd_x = sx * 111320.0 * max(0.2, abs(math.cos(lat_rad)))
            gsd_y = sy * 111320.0
            meta["gsd_m"] = round(0.5 * (gsd_x + gsd_y), 4)
            meta["is_lonlat"] = True
        elif 0.02 <= sx <= 100.0:
            meta["gsd_m"] = round(0.5 * (sx + sy), 4)
            meta["is_lonlat"] = False
        if x0 is not None and y0 is not None:
            meta["tiepoint"] = (i0, j0, x0, y0, sx, sy)
    return meta


def pixel_to_geo(px: float, py: float, meta: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """Convert raw image pixel (px, py) to (lat, lon) if EPSG:4326 or (easting, northing) if projected."""
    tp = meta.get("tiepoint")
    if tp is None:
        return None
    i0, j0, x0, y0, sx, sy = tp
    gx = x0 + (px - i0) * sx
    gy = y0 - (py - j0) * sy
    if meta.get("is_lonlat"):
        return (round(gy, 6), round(gx, 6))
    return (round(gx, 2), round(gy, 2))


def load_raw_image_and_meta(image_path: Path) -> Tuple[Image.Image, Dict[str, Any]]:
    """Load raw 8-bit/16-bit/multi-band GeoTIFF or standard image as clean 8-bit RGB + sensor metadata."""
    is_tif = image_path.suffix.lower() in (".tif", ".tiff")
    tags = _parse_tiff_ifd(image_path) if is_tif else {}
    meta = _extract_geotiff_meta(tags) if tags else {"is_tiff": is_tif, "bit_depth": 8, "bands": 3, "gsd_m": None, "is_lonlat": False, "tiepoint": None}

    # IMPORTANT: Pillow silently bit-shifts 3-band uint16 GeoTIFFs (e.g. 11-bit WorldView 0..2047) by >>8 to near-black (0..7)!
    if is_tif and (meta["bit_depth"] > 8 or meta["bands"] > 4):
        arr = _read_tiff_array_pure(image_path, tags)
        if arr is None:
            # Optional fallback for exotic 16-bit LZW/JPEG2000 compressions if tifffile/rasterio exist
            try:
                import rasterio  # type: ignore
                with rasterio.open(str(image_path)) as src:
                    arr = np.transpose(src.read(), (1, 2, 0))
            except Exception:
                try:
                    import tifffile  # type: ignore
                    arr = tifffile.imread(str(image_path))
                except Exception:
                    arr = None
        if arr is not None:
            rgb8 = _stretch_raw_eo_to_uint8(arr)
            return Image.fromarray(rgb8, mode="RGB"), meta

    with Image.open(str(image_path)) as img:
        if img.mode == "RGB":
            return img.copy(), meta
        if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            rgb8 = _stretch_raw_eo_to_uint8(np.asarray(img, dtype=np.float32))
            return Image.fromarray(rgb8, mode="RGB"), meta
        return img.convert("RGB"), meta


def load_rgb_image(image_path: Path) -> Image.Image:
    """Load 8-bit, 16-bit, grayscale, multi-band GeoTIFF, or RGBA satellite image cleanly as 8-bit RGB."""
    img, _ = load_raw_image_and_meta(image_path)
    return img


def numpy_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    max_det: int = 400,
    iomin_threshold: float = 0.78,
) -> np.ndarray:
    """Pure-NumPy NMS (+ nested-box IoMin & multi-positive same-vehicle center deduplication)."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    bw = np.maximum(0.0, x2 - x1)
    bh = np.maximum(0.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    areas = bw * bh
    order = scores.argsort()[::-1]
    keep = []  # type: List[int]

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
        # Adjacent 8px cells in multi-positive stride-8 detectors can fire 2-4px apart on the same 14px car
        dist2 = (cx[rest] - cx[i]) ** 2 + (cy[rest] - cy[i]) ** 2
        same_center = (iou >= 0.20) & (dist2 <= (0.42 * min(float(bw[i]), float(bh[i]))) ** 2)
        order = rest[(iou <= iou_threshold) & (iomin <= iomin_threshold) & (~same_center)]

    return np.array(keep, dtype=np.int64)


def preprocess_chip(
    image_path: Path,
    imgsz: int = 640,
    letterbox: bool = False,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[float, float, float, float]]:
    """Single-pass 640x640 preprocessing returning (input_nchw, (orig_w, orig_h), pad_box)."""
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
    """Auto-detect model head ('classifier', 'grid_det', 'yolo_det') and grid_scale from ONNX output shape."""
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
        return "grid_det", grid_scale
    raise ValueError("Unsupported ONNX output shape: {}".format(output_shape))


def decode_grid_numpy(
    pred_map: np.ndarray,
    grid_scale: float = 1.0,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    top_k: int = 600,
    max_det: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy decoder for MobileNet / TinyViT (1, 5, 80, 80) and DINOv2 (1, 5, 92, 92) outputs."""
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


# ==============================================================================
# 2. GPU Session Initialization (JetPack 4.x / 5.x / Desktop ORT Compatible)
# ==============================================================================

def create_session(onnx_path: Path, provider: str = "auto") -> Tuple[ort.InferenceSession, str, int, str]:
    """Create ONNX Runtime session on GPU (CUDA/TensorRT) or CPU, compatible with ORT 1.4+ (Python 3.6+)."""
    if not onnx_path.is_file():
        raise FileNotFoundError("ONNX model not found: {}".format(onnx_path))

    avail = ort.get_available_providers()
    req = provider.lower()
    if req == "trt":
        preferred = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    elif req == "cuda":
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if "CUDAExecutionProvider" not in avail:
            print("[WARNING] CUDAExecutionProvider not available in onnxruntime (available={}). Falling back to CPU!".format(avail))
    elif req == "cpu":
        preferred = ["CPUExecutionProvider"]
    else:  # auto: prefer CUDA on GPU boards (instant startup), then TensorRT, then CPU
        preferred = [p for p in ("CUDAExecutionProvider", "TensorrtExecutionProvider", "CPUExecutionProvider") if p in avail]

    if not preferred:
        preferred = avail or ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    try:
        sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=preferred)
    except TypeError:
        # Compatibility with older ONNX Runtime (e.g. ORT <= 1.6 on JetPack 4.x Python 3.6)
        sess = ort.InferenceSession(str(onnx_path), sess_opts)
        if hasattr(sess, "set_providers"):
            try:
                sess.set_providers(preferred)
            except Exception:
                pass

    active = sess.get_providers()[0] if hasattr(sess, "get_providers") and sess.get_providers() else preferred[0]
    inp = sess.get_inputs()[0]
    imgsz = int(inp.shape[-1]) if isinstance(inp.shape[-1], int) else 640
    print("[ORT Session] Model={} | Active Provider={} (available={})".format(onnx_path.name, active, avail), flush=True)
    return sess, inp.name, imgsz, active


# ==============================================================================
# 3. Pure-NumPy mAP@50 & mAP@50-95 + Ground-Truth Label Discovery
# ==============================================================================

def _box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute [N, M] IoU matrix between two [x1, y1, x2, y2] arrays."""
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    a2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    return inter / (a1[:, None] + a2[None, :] - inter + 1e-7)


def _average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        if mpre[i] > mpre[i - 1]:
            mpre[i - 1] = mpre[i]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_map_numpy(
    pred_boxes_list: List[np.ndarray],
    pred_scores_list: List[np.ndarray],
    gt_boxes_list: List[np.ndarray],
) -> Dict[str, float]:
    """Compute single-class COCO mAP@50 and mAP@50-95 in pure NumPy (zero PyTorch dependency)."""
    total_gt = sum(int(len(g)) for g in gt_boxes_list)
    if total_gt == 0:
        return {"map50": 0.0, "map95": 0.0, "total_gt": 0}

    all_img, all_scores, all_boxes = [], [], []
    for img_i, (boxes, scores) in enumerate(zip(pred_boxes_list, pred_scores_list)):
        if len(boxes) == 0:
            continue
        all_img.append(np.full((len(boxes),), img_i, dtype=np.int64))
        all_scores.append(scores.astype(np.float32))
        all_boxes.append(boxes.astype(np.float32))

    if not all_scores:
        return {"map50": 0.0, "map95": 0.0, "total_gt": total_gt}

    cat_img = np.concatenate(all_img)
    cat_scores = np.concatenate(all_scores)
    cat_boxes = np.concatenate(all_boxes, axis=0)
    order = np.argsort(-cat_scores)
    cat_img = cat_img[order]
    cat_boxes = cat_boxes[order]

    img_ranks = {}  # type: Dict[int, List[int]]
    for rank, img_i in enumerate(cat_img.tolist()):
        img_ranks.setdefault(img_i, []).append(rank)

    ious_per_img = {}  # type: Dict[int, np.ndarray]
    local_row = [0] * len(cat_img)
    for img_i, ranks in img_ranks.items():
        for r_idx, r in enumerate(ranks):
            local_row[r] = r_idx
        if len(gt_boxes_list[img_i]) > 0:
            ious_per_img[img_i] = _box_iou_matrix(cat_boxes[ranks], gt_boxes_list[img_i])

    thresholds = [0.50 + 0.05 * k for k in range(10)]
    aps = []  # type: List[float]
    n_preds = len(cat_img)

    for thr in thresholds:
        tp = np.zeros(n_preds, dtype=np.float32)
        fp = np.zeros(n_preds, dtype=np.float32)
        matched = {i: np.zeros(len(gt_boxes_list[i]), dtype=bool) for i in range(len(gt_boxes_list))}

        for rank, img_i in enumerate(cat_img.tolist()):
            iou_mat = ious_per_img.get(img_i)
            if iou_mat is None:
                fp[rank] = 1.0
                continue
            row = iou_mat[local_row[rank]]
            best_gt = int(np.argmax(row))
            if float(row[best_gt]) >= thr and not matched[img_i][best_gt]:
                matched[img_i][best_gt] = True
                tp[rank] = 1.0
            else:
                fp[rank] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps.append(_average_precision(recalls, precisions))

    return {"map50": float(aps[0]), "map95": float(np.mean(aps)), "total_gt": total_gt}


def find_yolo_label_file(image_path: Path, labels_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate matching YOLO .txt annotation file next to image or in sibling labels/ folder."""
    stem_txt = "{}.txt".format(image_path.stem)
    candidates = []  # type: List[Path]
    if labels_dir is not None:
        candidates.append(labels_dir / stem_txt)
    candidates.append(image_path.with_suffix(".txt"))
    parent = image_path.parent
    candidates.append(parent.parent / "labels" / parent.name / stem_txt)
    candidates.append(parent.parent / "labels" / stem_txt)
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_yolo_gt_boxes(label_path: Path, raw_xview_filter: bool = False) -> np.ndarray:
    """Parse YOLO normalized [cls xc yc w h] file into [N, 4] xyxy array in [0, 1]."""
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        vals = line.split()
        if len(vals) != 5:
            continue
        cid = int(float(vals[0]))
        if raw_xview_filter and cid not in XVIEW_VEHICLE_IDS:
            continue
        xc, yc, bw, bh = float(vals[1]), float(vals[2]), float(vals[3]), float(vals[4])
        x1 = max(0.0, min(1.0, xc - 0.5 * bw))
        y1 = max(0.0, min(1.0, yc - 0.5 * bh))
        x2 = max(0.0, min(1.0, xc + 0.5 * bw))
        y2 = max(0.0, min(1.0, yc + 0.5 * bh))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def discover_default_images(split: str, max_samples: Optional[int]) -> Tuple[List[Path], bool]:
    """Auto-discover local test images or xView split without PyTorch/YAML dependencies.

    Returns (image_paths, is_raw_multiclass_xview).
    """
    # 1. Local images folder inside export_onnx/ (convenient when copied to Jetson board)
    for local_sub in ("tif_test", "images", "test_images", "samples"):
        d = SCRIPT_DIR / local_sub
        if d.is_dir():
            imgs = [p for p in sorted(d.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
            if imgs:
                return (imgs[:max_samples] if max_samples and max_samples > 0 else imgs), False

    # 2. Local Kaggle xView manifest inside Space_DP repo
    xview_root = REPO_ROOT / "DATASET_MIDTERM" / "kaggle" / "input" / "xview-yolo-dataset"
    manifest = xview_root / "YOLO_cfg" / "{}.txt".format(split)
    if manifest.is_file():
        imgs = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if not entry:
                continue
            p = Path(entry)
            if p.is_absolute():
                parts = p.parts
                rel = Path(*parts[parts.index(xview_root.name) + 1 :]) if xview_root.name in parts else Path(*parts[-2:])
                img_p = xview_root / rel
            else:
                img_p = xview_root / p
            if img_p.is_file():
                imgs.append(img_p)
                if max_samples and max_samples > 0 and len(imgs) >= max_samples:
                    break
        if imgs:
            return imgs, True

    return [], False


# ==============================================================================
# 4. Multi-Scale Sliding-Window Tiled Inference & Visualization
# ==============================================================================

def _tile_starts(length: int, crop_sz: int, overlap: float = 0.20) -> List[int]:
    if length <= crop_sz:
        return [0]
    max_step = max(1, int(round(crop_sz * (1.0 - overlap))))
    n_tiles = int(math.ceil(float(length - crop_sz) / float(max_step))) + 1
    span = float(length - crop_sz)
    return [int(round(i * span / float(max(1, n_tiles - 1)))) for i in range(n_tiles)]


def parse_scales(
    scales_arg: str,
    w: int,
    h: int,
    imgsz: int = 640,
    native_xview: bool = False,
    gsd_m: Optional[float] = None,
) -> List[float]:
    """Resolve '--scales auto': match physical 0.30 m/px GSD on GeoTIFFs, single pass on xView/640x640, multi-scale otherwise."""
    if scales_arg.strip().lower() != "auto":
        vals = [float(s) for s in scales_arg.split(",") if s.strip()]
        return vals or [1.0]
    if native_xview or (w, h) == (imgsz, imgsz):
        return [1.0]
    if gsd_m is not None and 0.08 <= gsd_m <= 1.20:
        ratio = gsd_m / 0.30
        if 0.80 <= ratio <= 1.20:
            return [1.0]
        return [round(max(0.35, min(2.5, ratio)), 2)]
    if max(w, h) <= 1200:
        return [1.0, 0.5, 2.0]
    return [1.0, 0.5]


def infer_image_tiled(
    sess: ort.InferenceSession,
    in_name: str,
    img: Image.Image,
    imgsz: int,
    head_kind: str,
    grid_scale: float,
    conf: float,
    iou: float,
    scales: Sequence[float],
    forward_times_ms: List[float],
    max_det: int = 800,
) -> Tuple[np.ndarray, np.ndarray, float, float, List[Dict[str, Any]]]:
    """Run single- or multi-scale tiled detection, recording exact GPU latencies & scanned chip coordinates."""
    w, h = img.size
    if w < 10 or h < 10:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), 0.0, 0.0, []

    # Fast single-pass path when scales == [1.0] and image fits within imgsz x imgsz
    if len(scales) == 1 and abs(scales[0] - 1.0) < 1e-6 and w <= imgsz and h <= imgsz:
        chip_specs = [{"chip_id": "r0_c0", "row": 0, "col": 0, "scale": 1.0, "xyxy_px": [0, 0, w, h]}]
        pad_val = 114.0 / 255.0 if head_kind == "yolo_det" else 0.0
        if (w, h) == (imgsz, imgsz):
            canvas = np.asarray(img, dtype=np.float32) / 255.0
            pad_box = (0.0, 0.0, 1.0, 1.0)
        elif head_kind == "yolo_det":
            r = min(imgsz / float(w), imgsz / float(h))
            nw, nh = int(round(w * r)), int(round(h * r))
            left, top = int(round((imgsz - nw) / 2.0 - 0.1)), int(round((imgsz - nh) / 2.0 - 0.1))
            resized = img.resize((nw, nh), Image.BILINEAR) if (w, h) != (nw, nh) else img
            canvas = np.full((imgsz, imgsz, 3), pad_val, dtype=np.float32)
            canvas[top : top + nh, left : left + nw, :] = np.asarray(resized, dtype=np.float32) / 255.0
            pad_box = (left / float(imgsz), top / float(imgsz), nw / float(imgsz), nh / float(imgsz))
        else:
            canvas = np.zeros((imgsz, imgsz, 3), dtype=np.float32)
            canvas[:h, :w, :] = np.asarray(img, dtype=np.float32) / 255.0
            pad_box = (0.0, 0.0, w / float(imgsz), h / float(imgsz))

        inp = np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None, ...])
        t0 = time.perf_counter()
        raw = sess.run(None, {in_name: inp})[0]
        fwd_ms = (time.perf_counter() - t0) * 1000.0
        forward_times_ms.append(fwd_ms)

        if head_kind == "yolo_det":
            max_raw = float(raw[0, 4:].max()) if raw.shape[1] >= 5 else 0.0
            boxes, scores = decode_yolo_numpy(raw, imgsz=imgsz, conf_threshold=conf, iou_threshold=iou, max_det=max_det)
        else:
            max_raw = float(1.0 / (1.0 + np.exp(-np.clip(raw[0, 0].max(), -40.0, 40.0))))
            boxes, scores = decode_grid_numpy(raw, grid_scale=grid_scale, conf_threshold=conf, iou_threshold=iou, max_det=max_det)
        return unpad_boxes(boxes, pad_box), scores, max_raw, fwd_ms, chip_specs

    pad_val = 114.0 / 255.0 if head_kind == "yolo_det" else 0.0
    merged_boxes = []  # type: List[np.ndarray]
    merged_scores = []  # type: List[np.ndarray]
    chip_specs = []  # type: List[Dict[str, Any]]
    max_raw_conf = 0.0
    img_fwd_ms = 0.0
    multi_scale = len(scales) > 1

    for s_idx, s in enumerate(scales):
        crop_sz = max(32, int(round(imgsz / float(s))))
        xs = _tile_starts(w, crop_sz, overlap=0.20)
        ys = _tile_starts(h, crop_sz, overlap=0.20)

        for r_idx, y0 in enumerate(ys):
            for c_idx, x0 in enumerate(xs):
                x1_c, y1_c = min(w, x0 + crop_sz), min(h, y0 + crop_sz)
                cw, ch = x1_c - x0, y1_c - y0
                nw = min(imgsz, max(8, int(round(cw * s))))
                nh = min(imgsz, max(8, int(round(ch * s))))

                if s_idx == 0:
                    cid = "r{}_c{}".format(r_idx, c_idx) if not multi_scale else "s{:.2g}_r{}_c{}".format(s, r_idx, c_idx)
                    chip_specs.append(
                        {
                            "chip_id": cid,
                            "row": r_idx,
                            "col": c_idx,
                            "scale": float(s),
                            "xyxy_px": [int(x0), int(y0), int(x1_c), int(y1_c)],
                        }
                    )

                crop = img.crop((x0, y0, x1_c, y1_c))
                if (cw, ch) != (nw, nh):
                    crop = crop.resize((nw, nh), Image.BILINEAR)

                canvas = np.full((imgsz, imgsz, 3), pad_val, dtype=np.float32)
                canvas[:nh, :nw, :] = np.asarray(crop, dtype=np.float32) / 255.0
                inp = np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None, ...])

                t0 = time.perf_counter()
                raw = sess.run(None, {in_name: inp})[0]
                dt = (time.perf_counter() - t0) * 1000.0
                forward_times_ms.append(dt)
                img_fwd_ms += dt

                if head_kind == "yolo_det":
                    tile_max = float(raw[0, 4:].max()) if raw.shape[1] >= 5 else 0.0
                    boxes, scores = decode_yolo_numpy(raw, imgsz=imgsz, conf_threshold=conf, iou_threshold=iou)
                else:
                    tile_max = float(1.0 / (1.0 + np.exp(-np.clip(raw[0, 0].max(), -40.0, 40.0))))
                    boxes, scores = decode_grid_numpy(raw, grid_scale=grid_scale, conf_threshold=conf, iou_threshold=iou)
                max_raw_conf = max(max_raw_conf, tile_max)

                if len(boxes) == 0:
                    continue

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
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), max_raw_conf, img_fwd_ms, chip_specs

    cat_boxes = np.concatenate(merged_boxes, axis=0)
    cat_scores = np.concatenate(merged_scores, axis=0)
    keep = numpy_nms(cat_boxes, cat_scores, iou_threshold=iou, max_det=max_det)
    return cat_boxes[keep], cat_scores[keep], max_raw_conf, img_fwd_ms, chip_specs


def locate_positive_chips(
    chip_specs: List[Dict[str, Any]],
    boxes_norm: np.ndarray,
    scores: np.ndarray,
    w: int,
    h: int,
    meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Assign each deduplicated vehicle to its nearest containing chip [x0, y0, x1, y1] (& GPS coords) without double-counting."""
    if len(boxes_norm) == 0 or not chip_specs:
        return []

    px_boxes = boxes_norm.copy()
    px_boxes[:, [0, 2]] *= float(w)
    px_boxes[:, [1, 3]] *= float(h)
    cxs = 0.5 * (px_boxes[:, 0] + px_boxes[:, 2])
    cys = 0.5 * (px_boxes[:, 1] + px_boxes[:, 3])

    chip_bounds = np.array([s["xyxy_px"] for s in chip_specs], dtype=np.float32)  # [K, 4]
    chip_cx = 0.5 * (chip_bounds[:, 0] + chip_bounds[:, 2])
    chip_cy = 0.5 * (chip_bounds[:, 1] + chip_bounds[:, 3])

    # Assign each vehicle to the nearest containing chip center so positive chips partition vehicles cleanly
    owners = np.full((len(px_boxes),), -1, dtype=np.int64)
    for b_i in range(len(px_boxes)):
        bx, by = float(cxs[b_i]), float(cys[b_i])
        containing = np.where(
            (bx >= chip_bounds[:, 0]) & (bx <= chip_bounds[:, 2]) & (by >= chip_bounds[:, 1]) & (by <= chip_bounds[:, 3])
        )[0]
        cand = containing if len(containing) > 0 else np.arange(len(chip_specs))
        d2 = (chip_cx[cand] - bx) ** 2 + (chip_cy[cand] - by) ** 2
        owners[b_i] = int(cand[int(np.argmin(d2))])

    positive = []  # type: List[Dict[str, Any]]
    for c_idx, spec in enumerate(chip_specs):
        owned_mask = owners == c_idx
        if not np.any(owned_mask):
            continue
        x0, y0, x1, y1 = spec["xyxy_px"]
        owned_scores = scores[owned_mask]

        # Include all vehicles visible inside [x0, y0, x1, y1] for clean zoomed rendering, marking owned ones
        vis_mask = (cxs >= x0) & (cxs <= x1) & (cys >= y0) & (cys <= y1)
        b_vis = px_boxes[vis_mask]
        s_vis = scores[vis_mask]
        o_vis = owned_mask[vis_mask]
        order = np.argsort(-s_vis)
        b_vis, s_vis, o_vis = b_vis[order], s_vis[order], o_vis[order]

        chip_vehs = []
        for b, sc, is_own in zip(b_vis.tolist(), s_vis.tolist(), o_vis.tolist()):
            chip_vehs.append(
                {
                    "raw_xyxy_px": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)],
                    "chip_xyxy_px": [
                        round(max(0.0, b[0] - x0), 1),
                        round(max(0.0, b[1] - y0), 1),
                        round(min(float(x1 - x0), b[2] - x0), 1),
                        round(min(float(y1 - y0), b[3] - y0), 1),
                    ],
                    "conf": round(float(sc), 4),
                    "primary_in_chip": bool(is_own),
                }
            )

        rec = {
            "chip_id": spec["chip_id"],
            "row": spec["row"],
            "col": spec["col"],
            "chip_xyxy_px": [x0, y0, x1, y1],
            "chip_center_px": [round(0.5 * (x0 + x1), 1), round(0.5 * (y0 + y1), 1)],
            "num_vehicles": int(np.sum(owned_mask)),
            "visible_vehicles_in_crop": int(len(s_vis)),
            "max_conf": round(float(np.max(owned_scores)), 4),
            "vehicles": chip_vehs,
        }  # type: Dict[str, Any]

        c_geo = pixel_to_geo(0.5 * (x0 + x1), 0.5 * (y0 + y1), meta)
        tl_geo = pixel_to_geo(float(x0), float(y0), meta)
        br_geo = pixel_to_geo(float(x1), float(y1), meta)
        if c_geo is not None:
            key_c = "center_latlon" if meta.get("is_lonlat") else "center_xy_proj"
            rec[key_c] = list(c_geo)
        if tl_geo is not None and br_geo is not None and meta.get("is_lonlat"):
            rec["bbox_latlon"] = [min(tl_geo[0], br_geo[0]), min(tl_geo[1], br_geo[1]), max(tl_geo[0], br_geo[0]), max(tl_geo[1], br_geo[1])]
        positive.append(rec)
    return positive


def save_visualization(
    rgb_img: Image.Image,
    out_path: Path,
    boxes_norm: np.ndarray,
    scores: np.ndarray,
    positive_chips: Optional[List[Dict[str, Any]]] = None,
    total_chips: int = 1,
    cls_info: Optional[Tuple[int, float]] = None,
) -> Path:
    """Save full-scene annotated RGB image (showing detected positive chip regions + vehicle boxes) and zoomed positive chips."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save visual outputs as crisp .jpg so 10 MB 16-bit .tif inputs produce universally viewable lightweight predictions
    if out_path.suffix.lower() in (".tif", ".tiff"):
        out_path = out_path.with_suffix(".jpg")

    vis = rgb_img.copy()
    w, h = vis.size
    draw = ImageDraw.Draw(vis)

    if cls_info is not None:
        pred_cls, prob = cls_info
        label = "{} ({:.1%})".format("VEHICLE" if pred_cls == 1 else "BACKGROUND", prob)
        color = (0, 220, 90) if pred_cls == 1 else (220, 80, 80)
        draw.rectangle([4, 4, 240, 28], fill=(0, 0, 0))
        draw.text((8, 8), label, fill=color)
        vis.save(str(out_path), quality=93)
        return out_path

    # 1. Highlight detected positive chip positions [x0, y0, x1, y1] on multi-chip raw satellite scenes
    if positive_chips and total_chips > 1:
        for ch in positive_chips:
            cx0, cy0, cx1, cy1 = ch["chip_xyxy_px"]
            draw.rectangle([cx0, cy0, max(cx0 + 1, cx1 - 1), max(cy0 + 1, cy1 - 1)], outline=(0, 210, 255), width=2)
            badge = "{} [{},{}]: {} veh".format(ch["chip_id"], cx0, cy0, ch["num_vehicles"])
            bw_px = 6 * len(badge) + 10
            by0 = cy0 + 2 if cy0 + 18 < h else max(0, cy0 - 18)
            draw.rectangle([cx0 + 2, by0, min(w - 1, cx0 + bw_px), min(h - 1, by0 + 16)], fill=(0, 25, 45))
            draw.text((cx0 + 6, by0 + 2), badge, fill=(0, 230, 255))

    # 2. Draw all detected vehicle bounding boxes
    line_w = max(2, min(4, max(w, h) // 600))
    for box, sc in zip(boxes_norm.tolist(), scores.tolist()):
        x1, y1 = max(0.0, min(w, box[0] * w)), max(0.0, min(h, box[1] * h))
        x2, y2 = max(0.0, min(w, box[2] * w)), max(0.0, min(h, box[3] * h))
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 100), width=line_w)
        draw.text((x1 + 2, max(0.0, y1 - 12)), "{:.2f}".format(sc), fill=(255, 230, 0))

    vis.save(str(out_path), quality=93)

    # 3. For tiled raw scenes with positive vehicle chips, save zoomed 1:1 positive chips + contact-sheet mosaic
    if positive_chips and total_chips > 1:
        chips_dir = out_path.parent / "chips"
        chips_dir.mkdir(parents=True, exist_ok=True)
        rendered_panels = []  # type: List[Image.Image]
        sorted_pos = sorted(positive_chips, key=lambda c: (-c["num_vehicles"], c["row"], c["col"]))

        for ch in sorted_pos:
            cx0, cy0, cx1, cy1 = ch["chip_xyxy_px"]
            crop_vis = rgb_img.crop((cx0, cy0, cx1, cy1))
            cdraw = ImageDraw.Draw(crop_vis)
            cw, ch_h = crop_vis.size
            for v in ch["vehicles"]:
                vx1, vy1, vx2, vy2 = v["chip_xyxy_px"]
                cdraw.rectangle([vx1, vy1, vx2, vy2], outline=(0, 255, 100), width=2)
                cdraw.text((vx1 + 2, max(0.0, vy1 - 12)), "{:.2f}".format(v["conf"]), fill=(255, 230, 0))

            geo_str = ""
            if "center_latlon" in ch:
                geo_str = " | ({:.4f},{:.4f})".format(ch["center_latlon"][0], ch["center_latlon"][1])
            hdr_text = "{} | px=[{}:{}, {}:{}]{} | {} veh (max {:.2f})".format(
                ch["chip_id"], cx0, cx1, cy0, cy1, geo_str, ch["num_vehicles"], ch["max_conf"]
            )
            panel = Image.new("RGB", (max(cw, 360), ch_h + 26), (18, 24, 34))
            pdraw = ImageDraw.Draw(panel)
            pdraw.text((8, 6), hdr_text, fill=(0, 235, 255))
            panel.paste(crop_vis, (0, 26))

            chip_file = chips_dir / "{}_{}_x{}_y{}.jpg".format(out_path.stem, ch["chip_id"], cx0, cy0)
            panel.save(str(chip_file), quality=93)
            if len(rendered_panels) < 6:
                rendered_panels.append(panel)

        if rendered_panels:
            cols = min(3, len(rendered_panels))
            rows = (len(rendered_panels) + cols - 1) // cols
            pw = max(p.size[0] for p in rendered_panels)
            ph = max(p.size[1] for p in rendered_panels)
            pad = 8
            grid_img = Image.new("RGB", (cols * pw + (cols + 1) * pad, rows * ph + (rows + 1) * pad), (10, 14, 20))
            for idx_p, p_img in enumerate(rendered_panels):
                r_i, c_i = idx_p // cols, idx_p % cols
                grid_img.paste(p_img, (pad + c_i * (pw + pad), pad + r_i * (ph + pad)))
            grid_path = out_path.parent / "{}_chips.jpg".format(out_path.stem)
            grid_img.save(str(grid_path), quality=92)

    return out_path


# ==============================================================================
# 5. Unified Inference + GPU Benchmark Engine & Artifact Writer
# ==============================================================================

def _latency_stats(times_ms: Sequence[float]) -> Dict[str, float]:
    if not times_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "std_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def run_inference_and_benchmark(
    onnx_path: Path,
    images: List[Path],
    raw_xview_filter: bool,
    labels_dir: Optional[Path],
    output_dir: Path,
    conf: float,
    iou: float,
    scales_arg: str,
    provider: str,
    warmup: int,
    benchmark_iters: int,
    save_vis: bool,
    max_vis: int,
) -> Dict[str, Any]:
    """Run GPU warmup, inference/predictions export, and latency/mAP benchmark in one standalone pass."""
    sess, in_name, imgsz, active_provider = create_session(onnx_path, provider=provider)
    out_shape = tuple(sess.get_outputs()[0].shape)
    head_kind, grid_scale = detect_head_kind(out_shape, imgsz)
    size_kb = round(onnx_path.stat().st_size / 1024.0, 2)

    # 1. GPU Warmup (critical on Jetson CUDA/TensorRT so first-frame kernel compilation isn't timed)
    dummy = np.random.RandomState(0).rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(max(1, warmup)):
        sess.run(None, {in_name: dummy})

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = onnx_path.stem
    vis_dir = (output_dir / "predictions") if save_vis else None

    forward_times_ms = []  # type: List[float]
    e2e_times_ms = []  # type: List[float]
    predictions_records = []  # type: List[Dict[str, Any]]

    # 2A. Synthetic GPU benchmark mode when no images exist on the remote board
    if not images:
        n_iters = max(10, benchmark_iters)
        print("[Benchmark] No input images provided/found -> running {} synthetic {}x{} GPU passes...".format(n_iters, imgsz, imgsz), flush=True)
        for _ in range(n_iters):
            t0 = time.perf_counter()
            sess.run(None, {in_name: dummy})
            dt = (time.perf_counter() - t0) * 1000.0
            forward_times_ms.append(dt)
            e2e_times_ms.append(dt)

        metrics = {
            "model": onnx_path.name,
            "model_path": str(onnx_path),
            "head_kind": head_kind,
            "input_shape": [1, 3, imgsz, imgsz],
            "output_shape": [int(d) if isinstance(d, int) else str(d) for d in out_shape],
            "size_kb": size_kb,
            "hostname": socket.gethostname(),
            "platform": "{} ({})".format(platform.system(), platform.machine()),
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "requested_provider": provider,
            "active_provider": active_provider,
            "mode": "synthetic_benchmark",
            "warmup_runs": warmup,
            "num_images": 0,
            "num_forward_passes": len(forward_times_ms),
            "gpu_forward": _latency_stats(forward_times_ms),
            "end_to_end": _latency_stats(e2e_times_ms),
        }
        _write_reports(output_dir, tag, metrics, predictions_records)
        return metrics

    # 2B. Real images inference + predictions + optional mAP evaluation
    print(
        "[Inference] Model={} ({}, {}x{}, scales={}) | Images={} | conf>={:.2f}".format(
            onnx_path.name, head_kind, imgsz, imgsz, scales_arg, len(images), conf
        ),
        flush=True,
    )

    all_map_boxes = []  # type: List[np.ndarray]
    all_map_scores = []  # type: List[np.ndarray]
    all_gt_boxes = []  # type: List[np.ndarray]
    labeled_images = 0
    total_dets_conf = 0
    eval_conf = min(conf, 0.01)

    for idx, img_path in enumerate(images):
        lbl_path = find_yolo_label_file(img_path, labels_dir=labels_dir)
        has_gt = lbl_path is not None

        t_e2e_0 = time.perf_counter()
        if head_kind == "classifier":
            x, (w, h), _ = preprocess_chip(img_path, imgsz=imgsz, letterbox=False)
            t_f0 = time.perf_counter()
            raw = sess.run(None, {in_name: x})[0]
            fwd_ms = (time.perf_counter() - t_f0) * 1000.0
            e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
            forward_times_ms.append(fwd_ms)
            e2e_times_ms.append(e2e_ms)

            logits = raw[0]
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            pred_cls = int(np.argmax(probs))
            p_veh = float(probs[1])
            predictions_records.append(
                {
                    "image": img_path.name,
                    "path": str(img_path),
                    "width": w,
                    "height": h,
                    "predicted_class": "vehicle" if pred_cls == 1 else "background",
                    "prob_vehicle": round(p_veh, 4),
                    "num_vehicles": int(pred_cls == 1),
                    "max_conf": round(p_veh, 4),
                    "forward_ms": round(fwd_ms, 2),
                    "e2e_ms": round(e2e_ms, 2),
                }
            )
            if len(images) <= 25 or (idx + 1) % max(1, len(images) // 10) == 0:
                print("  [{}/{}] {:<30} -> {:<10} (p={:.2%}) | fwd={:.1f} ms".format(idx + 1, len(images), img_path.name, "vehicle" if pred_cls == 1 else "background", p_veh, fwd_ms), flush=True)
            if vis_dir is not None and (max_vis <= 0 or idx < max_vis):
                save_visualization(load_rgb_image(img_path), vis_dir / "{}_{}".format(tag, img_path.name), np.empty((0, 4)), np.empty((0,)), cls_info=(pred_cls, p_veh))
            continue

        img, meta = load_raw_image_and_meta(img_path)
        w, h = img.size
        scales = parse_scales(scales_arg, w, h, imgsz=imgsz, native_xview=raw_xview_filter, gsd_m=meta.get("gsd_m"))
        decode_thr = eval_conf if has_gt else conf

        boxes_all, scores_all, max_raw, fwd_ms, chip_specs = infer_image_tiled(
            sess=sess,
            in_name=in_name,
            img=img,
            imgsz=imgsz,
            head_kind=head_kind,
            grid_scale=grid_scale,
            conf=decode_thr,
            iou=iou,
            scales=scales,
            forward_times_ms=forward_times_ms,
        )
        e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
        if w >= 10 and h >= 10:
            e2e_times_ms.append(e2e_ms)

        if has_gt and lbl_path is not None:
            labeled_images += 1
            gt_b = np.zeros((0, 4), dtype=np.float32) if (w < 10 or h < 10) else load_yolo_gt_boxes(lbl_path, raw_xview_filter=raw_xview_filter)
            all_gt_boxes.append(gt_b)
            all_map_boxes.append(boxes_all)
            all_map_scores.append(scores_all)

        keep_conf = scores_all >= conf
        boxes_c = boxes_all[keep_conf]
        scores_c = scores_all[keep_conf]
        n_veh = int(len(boxes_c))
        total_dets_conf += n_veh
        top_conf = float(scores_c[0]) if n_veh > 0 else float(max_raw)

        positive_chips = locate_positive_chips(chip_specs, boxes_c, scores_c, w=w, h=h, meta=meta)

        boxes_px = []
        for b, sc in zip(boxes_c.tolist(), scores_c.tolist()):
            det_rec = {
                "xyxy_px": [round(b[0] * w, 1), round(b[1] * h, 1), round(b[2] * w, 1), round(b[3] * h, 1)],
                "xyxy_norm": [round(v, 5) for v in b],
                "conf": round(float(sc), 4),
            }  # type: Dict[str, Any]
            c_geo = pixel_to_geo(0.5 * (b[0] + b[2]) * w, 0.5 * (b[1] + b[3]) * h, meta)
            if c_geo is not None and meta.get("is_lonlat"):
                det_rec["center_latlon"] = list(c_geo)
            boxes_px.append(det_rec)

        predictions_records.append(
            {
                "image": img_path.name,
                "path": str(img_path),
                "width": w,
                "height": h,
                "bit_depth": meta.get("bit_depth", 8),
                "gsd_m": meta.get("gsd_m"),
                "scales_used": [float(s) for s in scales],
                "total_chips_scanned": len(chip_specs),
                "num_positive_chips": len(positive_chips),
                "num_vehicles": n_veh,
                "max_conf": round(top_conf, 4),
                "forward_ms": round(fwd_ms, 2),
                "e2e_ms": round(e2e_ms, 2),
                "positive_chips": positive_chips,
                "detections": boxes_px,
            }
        )

        if len(images) <= 25 or (idx + 1) % max(1, len(images) // 10) == 0 or (idx + 1) == len(images):
            info = "max_conf={:.2f}".format(scores_c[0]) if n_veh > 0 else "max_raw={:.2f}".format(max_raw)
            gsd_tag = ", {}bit, GSD={:.2f}m".format(meta.get("bit_depth", 8), meta["gsd_m"]) if meta.get("gsd_m") else ""
            chip_tag = " across {}/{} chips".format(len(positive_chips), len(chip_specs)) if len(chip_specs) > 1 else ""
            print(
                "  [{}/{}] {:<36} ({}x{}{}) -> {:3d} vehicles{} ({}) | gpu_fwd={:.1f} ms | e2e={:.1f} ms".format(
                    idx + 1, len(images), img_path.name, w, h, gsd_tag, n_veh, chip_tag, info, fwd_ms, e2e_ms
                ),
                flush=True,
            )
            if len(chip_specs) > 1 and positive_chips and len(images) <= 20:
                for ch in positive_chips:
                    cx0, cy0, cx1, cy1 = ch["chip_xyxy_px"]
                    geo_s = ""
                    if "center_latlon" in ch:
                        geo_s = " | lat,lon=({:.5f}, {:.5f})".format(ch["center_latlon"][0], ch["center_latlon"][1])
                    print(
                        "      + Chip {:<6} px=[x={}..{}, y={}..{}]{} -> {:2d} vehicles (max_conf={:.2f})".format(
                            ch["chip_id"], cx0, cx1, cy0, cy1, geo_s, ch["num_vehicles"], ch["max_conf"]
                        ),
                        flush=True,
                    )

        if vis_dir is not None and (max_vis <= 0 or idx < max_vis):
            save_visualization(
                img,
                vis_dir / "{}_{}".format(tag, img_path.name),
                boxes_c,
                scores_c,
                positive_chips=positive_chips,
                total_chips=len(chip_specs),
            )

    metrics = {
        "model": onnx_path.name,
        "model_path": str(onnx_path),
        "head_kind": head_kind,
        "input_shape": [1, 3, imgsz, imgsz],
        "output_shape": [int(d) if isinstance(d, int) else str(d) for d in out_shape],
        "size_kb": size_kb,
        "hostname": socket.gethostname(),
        "platform": "{} ({})".format(platform.system(), platform.machine()),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "requested_provider": provider,
        "active_provider": active_provider,
        "mode": "image_inference_benchmark",
        "warmup_runs": warmup,
        "scales": scales_arg,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "num_images": len(images),
        "num_forward_passes": len(forward_times_ms),
        "total_vehicles_detected": total_dets_conf,
        "mean_vehicles_per_image": round(total_dets_conf / float(max(1, len(images))), 2),
        "gpu_forward": _latency_stats(forward_times_ms),
        "end_to_end": _latency_stats(e2e_times_ms),
    }

    if labeled_images > 0 and head_kind != "classifier":
        map_res = compute_map_numpy(all_map_boxes, all_map_scores, all_gt_boxes)
        metrics["labeled_images"] = labeled_images
        metrics["total_gt_boxes"] = map_res["total_gt"]
        metrics["map50"] = round(map_res["map50"], 5)
        metrics["map95"] = round(map_res["map95"], 5)

    _write_reports(output_dir, tag, metrics, predictions_records, vis_dir=vis_dir)
    return metrics


def _write_reports(
    output_dir: Path,
    tag: str,
    metrics: Dict[str, Any],
    predictions: List[Dict[str, Any]],
    vis_dir: Optional[Path] = None,
) -> None:
    """Save JSON predictions, CSV per-image table, JSON benchmark metrics, and human-readable TXT summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_json = output_dir / "benchmark_metrics.json"
    summary_txt = output_dir / "benchmark_summary.txt"
    preds_json = output_dir / "predictions.json"
    preds_csv = output_dir / "predictions_summary.csv"
    chips_csv = output_dir / "positive_chips.csv"

    # Also save model-tagged copies when comparing two models
    (output_dir / "benchmark_metrics_{}.json".format(tag)).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    has_positive_chips = False
    if predictions:
        preds_json.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
        with open(str(preds_csv), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "image",
                    "width",
                    "height",
                    "total_chips",
                    "positive_chips",
                    "num_vehicles",
                    "max_conf",
                    "forward_ms",
                    "e2e_ms",
                ]
            )
            for rec in predictions:
                writer.writerow(
                    [
                        rec["image"],
                        rec["width"],
                        rec["height"],
                        rec.get("total_chips_scanned", 1),
                        rec.get("num_positive_chips", int(rec["num_vehicles"] > 0)),
                        rec["num_vehicles"],
                        rec["max_conf"],
                        rec["forward_ms"],
                        rec["e2e_ms"],
                    ]
                )

        chip_rows = []
        for rec in predictions:
            for ch in rec.get("positive_chips", []):
                cx0, cy0, cx1, cy1 = ch["chip_xyxy_px"]
                latlon = ch.get("center_latlon", ["", ""])
                chip_rows.append(
                    [
                        rec["image"],
                        ch["chip_id"],
                        ch["row"],
                        ch["col"],
                        cx0,
                        cy0,
                        cx1,
                        cy1,
                        latlon[0],
                        latlon[1],
                        ch["num_vehicles"],
                        ch["max_conf"],
                    ]
                )
        if chip_rows:
            has_positive_chips = True
            with open(str(chips_csv), "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "image",
                        "chip_id",
                        "row",
                        "col",
                        "x0_px",
                        "y0_px",
                        "x1_px",
                        "y1_px",
                        "center_lat",
                        "center_lon",
                        "num_vehicles",
                        "max_conf",
                    ]
                )
                writer.writerows(chip_rows)

    fwd = metrics["gpu_forward"]
    e2e = metrics["end_to_end"]
    lines = [
        "======================================================================",
        " Space_DP Edge / GPU Benchmark & Predictions Summary",
        "======================================================================",
        " Host / Board     : {} | {} | Python {} | ORT {}".format(
            metrics["hostname"], metrics["platform"], metrics["python_version"], metrics["onnxruntime_version"]
        ),
        " Active Provider  : {} (requested: {})".format(metrics["active_provider"], metrics["requested_provider"]),
        " Model            : {} ({:.1f} KB | head={} | out={})".format(
            metrics["model"], metrics["size_kb"], metrics["head_kind"], metrics["output_shape"]
        ),
        " Images / Passes  : {} images ({} ONNX forward passes, warmup={})".format(
            metrics["num_images"], metrics["num_forward_passes"], metrics["warmup_runs"]
        ),
        "----------------------------------------------------------------------",
        " Pure Model Forward (640x640) : {:7.2f} ms mean | {:7.2f} ms median | {:7.2f} ms p95 | {:6.2f} FPS".format(
            fwd["mean_ms"], fwd["median_ms"], fwd["p95_ms"], fwd["fps"]
        ),
        " End-to-End (Pre+Fwd+NMS)     : {:7.2f} ms mean | {:7.2f} ms median | {:7.2f} ms p95 | {:6.2f} FPS".format(
            e2e["mean_ms"], e2e["median_ms"], e2e["p95_ms"], e2e["fps"]
        ),
    ]
    if "total_vehicles_detected" in metrics:
        lines.append(
            " Detections (conf>={:.2f})      : {} vehicles total ({:.2f} vehicles/img)".format(
                metrics.get("conf_threshold", 0.25),
                metrics["total_vehicles_detected"],
                metrics["mean_vehicles_per_image"],
            )
        )
    if "map50" in metrics:
        lines.append(
            " Accuracy ({} labeled imgs)   : mAP@50 = {:.2%} | mAP@50-95 = {:.2%} (GT boxes={})".format(
                metrics["labeled_images"], metrics["map50"], metrics["map95"], metrics["total_gt_boxes"]
            )
        )
    lines.extend(
        [
            "----------------------------------------------------------------------",
            " Saved Artifacts  : {}".format(output_dir),
            "   - Metrics JSON : {}".format(metrics_json),
            "   - Summary TXT  : {}".format(summary_txt),
        ]
    )
    if predictions:
        lines.append("   - Boxes JSON   : {}".format(preds_json))
        lines.append("   - Summary CSV  : {}".format(preds_csv))
    if has_positive_chips:
        lines.append("   - Active Chips : {}".format(chips_csv))
    if vis_dir is not None and vis_dir.is_dir():
        lines.append("   - Visual Preds : {}".format(vis_dir))
    lines.append("======================================================================")

    report_str = "\n".join(lines) + "\n"
    summary_txt.write_text(report_str, encoding="utf-8")
    print("\n" + report_str, flush=True)


def print_comparison(res1: Dict[str, Any], res2: Dict[str, Any]) -> None:
    """Print side-by-side comparison when --compare-onnx is provided."""
    f1, f2 = res1["gpu_forward"], res2["gpu_forward"]
    ratio_sz = res1["size_kb"] / max(res2["size_kb"], 1e-6)
    speedup = f1["mean_ms"] / max(f2["mean_ms"], 1e-6)
    print("=== Side-by-Side Model Comparison ===")
    print("  1) {:<26} | {:8.1f} KB | {:6.2f} ms ({:5.2f} FPS)".format(res1["model"], res1["size_kb"], f1["mean_ms"], f1["fps"]) +
          (" | mAP50={:.2%} mAP95={:.2%}".format(res1["map50"], res1["map95"]) if "map50" in res1 else ""))
    print("  2) {:<26} | {:8.1f} KB | {:6.2f} ms ({:5.2f} FPS)".format(res2["model"], res2["size_kb"], f2["mean_ms"], f2["fps"]) +
          (" | mAP50={:.2%} mAP95={:.2%}".format(res2["map50"], res2["map95"]) if "map50" in res2 else ""))
    print("  Size compression: {:.2f}x | Forward speedup: {:.2f}x\n".format(ratio_sz, speedup))


def resolve_default_onnx() -> Path:
    """Pick the most recently modified .onnx file inside export_onnx/ when --onnx is omitted."""
    candidates = sorted(SCRIPT_DIR.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(
            "No .onnx file found in {}. Place your .onnx file in {} or pass --onnx <path>.".format(SCRIPT_DIR, SCRIPT_DIR)
        )
    return candidates[-1]


def collect_source_images(source: Path, max_samples: Optional[int]) -> List[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        imgs = [p for p in sorted(source.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        return imgs[:max_samples] if (max_samples and max_samples > 0) else imgs
    raise FileNotFoundError("Source path not found: {}".format(source))


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone SSH / GPU Board ONNX Inference & Benchmark")
    parser.add_argument("--onnx", "-m", type=str, default=None, help="Path to .onnx model (default: latest in export_onnx/)")
    parser.add_argument("--compare-onnx", dest="compare_onnx", type=str, default=None, help="Optional 2nd ONNX model to compare")
    parser.add_argument("--source", "-s", type=str, default=None, help="Image file or folder (omit for auto xView / synthetic GPU benchmark)")
    parser.add_argument("--labels-dir", dest="labels_dir", type=str, default=None, help="Optional directory of YOLO .txt labels for mAP")
    parser.add_argument("--raw-xview-labels", dest="raw_xview_labels", action="store_true", help="Filter raw 60-class xView .txt labels to 15 road vehicles")
    parser.add_argument("--output-dir", "-o", type=str, default=str(SCRIPT_DIR / "results"), help="Directory to save predictions & benchmark files (default: export_onnx/results)")
    parser.add_argument("--scales", type=str, default="auto", help="Scales: 'auto' (1.0 on 640x640, multi-scale on other sizes) or '1.0'")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="xView split when running inside repo without --source")
    parser.add_argument("--max-samples", dest="max_samples", type=int, default=64, help="Max images to process (0 = all)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "cuda", "trt", "cpu"], help="Execution provider (auto prefers CUDA GPU)")
    parser.add_argument("--warmup", type=int, default=5, help="GPU warmup iterations before timing (default: 5)")
    parser.add_argument("--benchmark-iters", dest="benchmark_iters", type=int, default=50, help="Synthetic benchmark iterations if no images are provided")
    parser.add_argument("--no-vis", dest="no_vis", action="store_true", help="Disable saving annotated prediction images")
    parser.add_argument("--max-vis", dest="max_vis", type=int, default=50, help="Max annotated images to save (0 = save all)")
    args = parser.parse_args()

    onnx_path = Path(args.onnx).resolve() if args.onnx else resolve_default_onnx()
    out_dir = Path(args.output_dir).resolve()
    labels_dir = Path(args.labels_dir).resolve() if args.labels_dir else None

    if args.source:
        images = collect_source_images(Path(args.source).resolve(), args.max_samples)
        raw_xview_filter = bool(args.raw_xview_labels)
    else:
        images, raw_xview_filter = discover_default_images(args.split, args.max_samples)
        if args.raw_xview_labels:
            raw_xview_filter = True

    res1 = run_inference_and_benchmark(
        onnx_path=onnx_path,
        images=images,
        raw_xview_filter=raw_xview_filter,
        labels_dir=labels_dir,
        output_dir=out_dir,
        conf=args.conf,
        iou=args.iou,
        scales_arg=args.scales,
        provider=args.provider,
        warmup=args.warmup,
        benchmark_iters=args.benchmark_iters,
        save_vis=not args.no_vis,
        max_vis=args.max_vis,
    )

    if args.compare_onnx:
        res2 = run_inference_and_benchmark(
            onnx_path=Path(args.compare_onnx).resolve(),
            images=images,
            raw_xview_filter=raw_xview_filter,
            labels_dir=labels_dir,
            output_dir=out_dir,
            conf=args.conf,
            iou=args.iou,
            scales_arg=args.scales,
            provider=args.provider,
            warmup=args.warmup,
            benchmark_iters=args.benchmark_iters,
            save_vis=not args.no_vis,
            max_vis=args.max_vis,
        )
        print_comparison(res1, res2)


if __name__ == "__main__":
    main()
