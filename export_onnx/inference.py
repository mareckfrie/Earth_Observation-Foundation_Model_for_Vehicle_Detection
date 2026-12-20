"""Standalone EVK1000 MPSoC (Vitis AI DPU + ARM Cortex-A53 ONNX Runtime) inference & benchmark script.

Designed specifically for the Liscotech EVK1000 board:
  - SoC       : Xilinx Zynq UltraScale+ XCZU4EV (4x ARM Cortex-A53 PS + FPGA DPUCZDX8G B4096 @ 300 MHz)
  - DPU Arch  : DPUCZDX8G_ISA1_B4096 | Fingerprint: 0x101000056010407 | Vitis AI 3.0 (Python 3.9)
  - Libraries : NumPy 1.21 + OpenCV 4.5 (cv2) + VART/XIR (for .xmodel on DPU) or ONNX Runtime (for .onnx on ARM PS)
  - ZERO dependency on PyTorch, PIL/Pillow, rasterio, pyyaml, or src/!

Supported execution providers (--provider):
  - 'auto'    : VART DPU if a .xmodel is provided/found on the board; otherwise VitisAIExecutionProvider
                -> ArmNN/ACLExecutionProvider -> CPUExecutionProvider (4-core Cortex-A53 PS)
  - 'dpu'     : Native FPGA DPU via Vitis AI Runtime (vart + xir) on compiled .xmodel (NHWC INT8 fix_point)
  - 'vitisai' : ONNX Runtime VitisAIExecutionProvider (with fallback to ARM CPUExecutionProvider)
  - 'cpu'     : ONNX Runtime CPUExecutionProvider tuned for the 4x ARM Cortex-A53 cores

Examples on the EVK1000 board (Web SSH terminal):
    # 1. Verify PC vs Board numerical agreement (Slide 15 & 26):
    python3 inference.py --self-check

    # 2. Pure accelerator benchmark (10 warm-ups + 200 runs, Slide 20 & 29):
    python3 inference.py --benchmark 200

    # 3. Full raw GeoTIFF satellite pipeline (chip positions + PNG detections + timings):
    python3 inference.py --source ./tif_test

    # 4. Compare FPGA DPU (.xmodel) vs ARM Cortex-A53 CPU (.onnx) side-by-side:
    python3 inference.py --model mobilenet_evk1000.xmodel --compare-model mobilenet_int8.onnx --source ./tif_test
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
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
try:
    import cv2  # type: ignore
    if hasattr(cv2, "setLogLevel"):
        try:
            cv2.setLogLevel(0)
        except Exception:
            pass
except ImportError:
    cv2 = None  # Optional PIL fallback used only if cv2 is absent on a PC


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
BOX_PRIOR_NORM = 0.025  # 16 px @ 640x640 (matches src/models.py)
XVIEW_VEHICLE_IDS = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 39, 40}
EVK1000_EXPECTED_FINGERPRINT = "0x101000056010407"


# ==============================================================================
# 1. Pure-Python + OpenCV Raw GeoTIFF / Image I/O (Zero PIL, Zero Rasterio)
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
    """Pure-Python + NumPy multi-band 8/16/32-bit TIFF pixel reader (returns RGB band order)."""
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
                        arr_s = chunk[: rows * w * spp].reshape((rows, w, spp))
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


def load_raw_rgb_and_meta(image_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load raw 8/16-bit GeoTIFF, PNG, or JPEG into an (H, W, 3) uint8 RGB NumPy array + metadata (no PIL needed)."""
    is_tif = image_path.suffix.lower() in (".tif", ".tiff")
    tags = _parse_tiff_ifd(image_path) if is_tif else {}
    meta = (
        _extract_geotiff_meta(tags)
        if tags
        else {"is_tiff": is_tif, "bit_depth": 8, "bands": 3, "gsd_m": None, "is_lonlat": False, "tiepoint": None}
    )

    # 1. Pure-Python raw 16-bit / multi-band GeoTIFF reader (preserves full 11-bit/16-bit dynamic range in RGB order)
    if is_tif and (meta["bit_depth"] > 8 or meta["bands"] > 4):
        arr = _read_tiff_array_pure(image_path, tags)
        if arr is not None:
            return _stretch_raw_eo_to_uint8(arr), meta

    # 2. Primary EVK1000 path: OpenCV 4.5 (cv2.IMREAD_UNCHANGED preserves 16-bit LZW TIFFs; convert BGR -> RGB!)
    if cv2 is not None:
        raw_cv = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw_cv is not None:
            if raw_cv.ndim == 2:
                rgb = np.stack([raw_cv, raw_cv, raw_cv], axis=-1)
            elif raw_cv.shape[2] == 3:
                rgb = raw_cv[:, :, ::-1]  # BGR -> RGB (critical: models were trained on RGB!)
            elif raw_cv.shape[2] >= 4:
                rgb = raw_cv[:, :, [2, 1, 0]]  # BGRA -> RGB
            else:
                rgb = np.repeat(raw_cv[:, :, :1], 3, axis=-1)
            return _stretch_raw_eo_to_uint8(rgb), meta

    # 3. Optional laptop fallback if cv2 is missing
    from PIL import Image  # type: ignore

    with Image.open(str(image_path)) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            return _stretch_raw_eo_to_uint8(np.asarray(im, dtype=np.float32)), meta
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8)), meta


def resize_rgb(rgb: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Fast bilinear resize on (H, W, 3) RGB array using OpenCV (or NumPy/PIL fallback)."""
    h, w = rgb.shape[:2]
    if (w, h) == (new_w, new_h):
        return rgb
    if cv2 is not None:
        return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    from PIL import Image  # type: ignore

    return np.asarray(Image.fromarray(rgb).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)


def save_rgb_image(out_path: Path, rgb: np.ndarray) -> None:
    """Write (H, W, 3) RGB uint8 image to disk as PNG/JPG using OpenCV (converts RGB -> BGR)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if cv2 is not None:
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        cv2.imwrite(str(out_path), bgr)
        return
    from PIL import Image  # type: ignore

    Image.fromarray(rgb, mode="RGB").save(str(out_path))


# ==============================================================================
# 2. Pure-NumPy Box Decoders & NMS
# ==============================================================================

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
        dist2 = (cx[rest] - cx[i]) ** 2 + (cy[rest] - cy[i]) ** 2
        same_center = (iou >= 0.20) & (dist2 <= (0.42 * min(float(bw[i]), float(bh[i]))) ** 2)
        order = rest[(iou <= iou_threshold) & (iomin <= iomin_threshold) & (~same_center)]

    return np.array(keep, dtype=np.int64)


def unpad_boxes(boxes: np.ndarray, pad_box: Tuple[float, float, float, float]) -> np.ndarray:
    """Map normalized [0, 1] canvas boxes back to normalized [0, 1] original image coordinates."""
    if len(boxes) == 0:
        return boxes
    lx, ty, sw, sh = pad_box
    out = boxes.copy()
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - lx) / max(sw, 1e-6), 0.0, 1.0)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - ty) / max(sh, 1e-6), 0.0, 1.0)
    return out


def detect_head_kind(output_shape_nchw: Tuple[Any, ...], imgsz: int) -> Tuple[str, float]:
    """Auto-detect model head ('classifier', 'grid_det', 'yolo_det') from NCHW output shape."""
    ndim = len(output_shape_nchw)
    if ndim == 2:
        return "classifier", 1.0
    if ndim == 3:
        return "yolo_det", 1.0
    if ndim == 4:
        h_g = output_shape_nchw[2] if isinstance(output_shape_nchw[2], int) else 0
        pad_14 = (14 - imgsz % 14) % 14
        dino_grid = 2 * ((imgsz + pad_14) // 14)
        grid_scale = (imgsz / float(imgsz + pad_14)) if h_g == dino_grid else 1.0
        return "grid_det", grid_scale
    raise ValueError("Unsupported output shape: {}".format(output_shape_nchw))


def decode_grid_numpy(
    pred_map: np.ndarray,
    grid_scale: float = 1.0,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    top_k: int = 600,
    max_det: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy decoder for MobileNet / TinyViT (1, 5, 80, 80) and DINOv2 (1, 5, 92, 92) NCHW outputs."""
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
# 3. EVK1000 Hardware Runners: Vitis AI DPU (VART/XIR) & ARM Cortex-A53 ORT
# ==============================================================================

def query_evk1000_dpu_info() -> Dict[str, Any]:
    """Run 'xdputil query' when on the EVK1000 board to log DPU arch, clock MHz, and fingerprint."""
    try:
        proc = subprocess.run(["xdputil", "query"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3)
        if proc.returncode != 0:
            return {}
        txt = proc.stdout.decode("utf-8", errors="ignore")
        start = txt.find("{")
        if start >= 0:
            data = json.loads(txt[start:])
            kernels = data.get("kernels") or []
            if kernels:
                return kernels[0]
            return data
    except Exception:
        pass
    return {}


class VartDpuRunner(object):
    """Native Xilinx Vitis AI 3.0 DPU runner (.xmodel via vart + xir) for EVK1000 DPUCZDX8G B4096."""

    def __init__(self, xmodel_path: Path) -> None:
        import vart  # type: ignore
        import xir  # type: ignore

        if not xmodel_path.is_file():
            raise FileNotFoundError("Compiled DPU .xmodel not found: {}".format(xmodel_path))

        self.model_path = xmodel_path
        self.backend_label = "DPU"
        self.runtime_version = "Vitis-AI-3.0 (VART/XIR)"
        # CRITICAL (Slide 10 #5 & Slide 23): keep xir.Graph alive on self for the runner's entire lifetime!
        self.graph = xir.Graph.deserialize(str(xmodel_path))
        root_sub = self.graph.get_root_subgraph()
        children = root_sub.toposort_child_subgraph()

        dpu_subs = [c for c in children if c.has_attr("device") and c.get_attr("device") == "DPU"]
        cpu_subs = [
            c.get_name()
            for c in children
            if c.has_attr("device") and c.get_attr("device") not in ("DPU", "USER")
        ]
        self.dpu_subgraph_count = len(dpu_subs)
        self.cpu_bridge_subgraphs = cpu_subs

        if self.dpu_subgraph_count == 0:
            raise RuntimeError("No DPU subgraph found inside {}!".format(xmodel_path))
        if self.dpu_subgraph_count > 1:
            print(
                "[WARNING] Expected 1 DPU subgraph, found {} DPU subgraphs (CPU bridges={}). "
                "Only subgraph 0 can run in a single VART runner — replace unsupported op (e.g. GELU/SiLU -> ReLU) "
                "or use ONNX Runtime on the ARM Cortex-A53 PS.".format(self.dpu_subgraph_count, cpu_subs),
                flush=True,
            )

        self.runner = vart.Runner.create_runner(dpu_subs[0], "run")
        in_tensors = self.runner.get_input_tensors()
        out_tensors = self.runner.get_output_tensors()

        self.in_dims = tuple(int(d) for d in in_tensors[0].dims)  # NHWC on DPU: (1, H, W, 3)
        self.input_fix_point = int(in_tensors[0].get_attr("fix_point"))
        self.in_scale = float(2.0 ** self.input_fix_point)
        self.imgsz = int(self.in_dims[1])

        self.out_dims_nhwc = [tuple(int(d) for d in ot.dims) for ot in out_tensors]
        self.output_fix_points = [int(ot.get_attr("fix_point")) for ot in out_tensors]
        self.out_scales = [float(2.0 ** (-fo)) for fo in self.output_fix_points]

        # Pre-allocate contiguous INT8 buffers reused across all calls
        self._in_buf = np.empty(self.in_dims, dtype=np.int8)
        self._out_bufs = [np.empty(dims, dtype=np.int8) for dims in self.out_dims_nhwc]

        # Convert primary DPU output shape -> NCHW shape (1, C, H_g, W_g)
        od0 = self.out_dims_nhwc[0]
        self._out0_is_nhwc = bool(len(od0) == 4 and od0[1] == od0[2] and od0[3] != od0[2])
        if self._out0_is_nhwc:
            self.output_shape_nchw = (od0[0], od0[3], od0[1], od0[2])  # type: Tuple[Any, ...]
        else:
            self.output_shape_nchw = od0

        self.dpu_hw_info = query_evk1000_dpu_info()
        arch_name = self.dpu_hw_info.get("DPU Arch", "DPUCZDX8G_ISA1_B4096")
        fp_hex = self.dpu_hw_info.get("fingerprint", EVK1000_EXPECTED_FINGERPRINT)
        self.active_provider = "VART_DPU ({}, fp={})".format(arch_name, fp_hex)

        print(
            "DPU input : {} INT8 fix_point={} (DPU subgraphs={})".format(
                self.in_dims, self.input_fix_point, self.dpu_subgraph_count
            ),
            flush=True,
        )
        for od, fo in zip(self.out_dims_nhwc, self.output_fix_points):
            print("DPU output: {} INT8 fix_point={}".format(od, fo), flush=True)

    def prepare_input(self, canvas_hwc_float01: np.ndarray) -> np.ndarray:
        """CPU pre-process hand-over: float32 NHWC [0, 1] -> INT8 NHWC (x 2^fix_point)."""
        q = np.clip(np.round(canvas_hwc_float01 * self.in_scale), -128.0, 127.0).astype(np.int8)
        return np.ascontiguousarray(q[None, ...])

    def run_prepared(self, prepared_int8_nhwc: np.ndarray) -> List[np.ndarray]:
        """Pure FPGA DPU execution (timed alone for 'DPU ms')."""
        np.copyto(self._in_buf, prepared_int8_nhwc)
        job = self.runner.execute_async([self._in_buf], self._out_bufs)
        self.runner.wait(job)
        return self._out_bufs

    def postprocess_raw_to_nchw(self, raw_outs: List[np.ndarray]) -> np.ndarray:
        """CPU post-process hand-over: INT8 NHWC -> float32 NCHW (x 2^-fix_point)."""
        y0 = raw_outs[0].astype(np.float32) * self.out_scales[0]
        if self._out0_is_nhwc:
            return np.ascontiguousarray(np.transpose(y0, (0, 3, 1, 2)))
        return np.ascontiguousarray(y0)


class OnnxEdgeRunner(object):
    """ONNX Runtime runner tuned for EVK1000 ARM Cortex-A53 PS (VitisAI EP / ArmNN / 4-core CPUExecutionProvider)."""

    def __init__(self, onnx_path: Path, provider: str = "auto", threads: int = 0) -> None:
        import onnxruntime as ort  # type: ignore

        if not onnx_path.is_file():
            raise FileNotFoundError("ONNX model not found: {}".format(onnx_path))

        self.model_path = onnx_path
        self.runtime_version = "onnxruntime {}".format(ort.__version__)
        avail = ort.get_available_providers()
        req = provider.lower()

        if req == "vitisai":
            preferred = [p for p in ("VitisAIExecutionProvider", "CPUExecutionProvider") if p in avail]
            if "VitisAIExecutionProvider" not in avail:
                print(
                    "[WARNING] VitisAIExecutionProvider not in onnxruntime (available={}). Using ARM CPUExecutionProvider.".format(
                        avail
                    ),
                    flush=True,
                )
        elif req in ("cpu", "arm", "ps"):
            preferred = ["CPUExecutionProvider"]
        elif req == "cuda":
            preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        elif req == "trt":
            preferred = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        else:
            # auto: prefer Xilinx VitisAI EP / ARM accelerators on MPSoC, then GPU (if on PC), then ARM Cortex-A53 CPU
            priority = (
                "VitisAIExecutionProvider",
                "AclExecutionProvider",
                "ArmNNExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            )
            preferred = [p for p in priority if p in avail]

        if not preferred:
            preferred = avail or ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        # Tune thread pool for the 4x ARM Cortex-A53 cores on Zynq UltraScale+ XCZU4EV
        arch_mach = platform.machine().lower()
        if threads > 0:
            sess_opts.intra_op_num_threads = int(threads)
            sess_opts.inter_op_num_threads = 1
        elif "aarch64" in arch_mach or "arm" in arch_mach:
            sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 4))
            sess_opts.inter_op_num_threads = 1

        try:
            self.sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=preferred)
        except TypeError:
            self.sess = ort.InferenceSession(str(onnx_path), sess_opts)
            if hasattr(self.sess, "set_providers"):
                try:
                    self.sess.set_providers(preferred)
                except Exception:
                    pass

        active = (
            self.sess.get_providers()[0]
            if hasattr(self.sess, "get_providers") and self.sess.get_providers()
            else preferred[0]
        )
        self.active_provider = active
        self.backend_label = "VitisAI_ORT" if "VitisAI" in active else ("ORT_ARM_CPU" if ("aarch64" in arch_mach or "arm" in arch_mach) else "ORT")
        self.dpu_subgraph_count = None
        self.cpu_bridge_subgraphs = []  # type: List[str]
        self.dpu_hw_info = query_evk1000_dpu_info()

        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        in_shape = tuple(inp.shape)
        self.imgsz = int(in_shape[-1]) if isinstance(in_shape[-1], int) else 640
        self.output_shape_nchw = tuple(self.sess.get_outputs()[0].shape)
        self.input_fix_point = None
        self.output_fix_points = []  # type: List[int]

        thr_info = " (threads={})".format(sess_opts.intra_op_num_threads) if sess_opts.intra_op_num_threads > 0 else ""
        print(
            "[ORT Session] Model={} | Active Provider={}{} (available={})".format(
                onnx_path.name, self.active_provider, thr_info, avail
            ),
            flush=True,
        )

    def prepare_input(self, canvas_hwc_float01: np.ndarray) -> np.ndarray:
        """CPU pre-process: float32 HWC [0, 1] -> contiguous float32 NCHW (1, 3, H, W)."""
        return np.ascontiguousarray(np.transpose(canvas_hwc_float01, (2, 0, 1))[None, ...], dtype=np.float32)

    def run_prepared(self, prepared_nchw: np.ndarray) -> List[np.ndarray]:
        """Pure ONNX Runtime network execution."""
        return self.sess.run(None, {self.in_name: prepared_nchw})

    def postprocess_raw_to_nchw(self, raw_outs: List[np.ndarray]) -> np.ndarray:
        return raw_outs[0]


class Int8ArmPsRunner(object):
    """True Post-Training INT8 Fixed-Point ARM Cortex-A53 runner (mobilenet_int8_arm.npz, 499 KB).

    Implements the exact Vitis AI DPU power-of-two fixed-point quantization law (Slide 8):
        real_value = int8_integer * 2^(-fix_point),   int8_integer in [-128, 127]
    calibrated on 200 real xView 640x640 vehicle chips, using ONLY NumPy 1.21 + OpenCV 4.5 (zero onnxruntime!).
    """

    def __init__(self, npz_path: Path) -> None:
        if not npz_path.is_file():
            raise FileNotFoundError("INT8 ARM PS weights not found: {}".format(npz_path))

        self.model_path = npz_path
        data = np.load(str(npz_path), allow_pickle=False)
        if "__arch_json__" not in data.files:
            raise ValueError("'{}' is a dataset .npz, not an INT8 model weights .npz.".format(npz_path.name))

        arch_info = json.loads(str(data["__arch_json__"].item()))
        self.imgsz = int(arch_info.get("imgsz", 640))
        self.output_shape_nchw = tuple(int(d) for d in arch_info.get("output_shape_nchw", [1, 5, 80, 80]))
        self.in_dims = (1, self.imgsz, self.imgsz, 3)
        self.out_dims_nhwc = [(1, self.output_shape_nchw[2], self.output_shape_nchw[3], self.output_shape_nchw[1])]

        self.input_fix_point = int(arch_info.get("input_fix_point", 6))
        self.out_fp = int(arch_info.get("output_fix_point", 3))
        self.output_fix_points = [self.out_fp]
        self.in_scale = float(2.0 ** self.input_fix_point)
        self.out_scale = float(2.0 ** (-self.out_fp))
        self.add16_fp = int(arch_info["add16_fix_point"])
        self.add8_fp = int(arch_info["add8_fix_point"])
        self.stages = arch_info["stages"]  # type: Dict[str, List[str]]

        # Load INT8 weights (1 byte/weight) & pre-compute exact power-of-two dequantized views for SIMD filter2D/GEMM
        self.ops = {}  # type: Dict[str, Tuple[np.ndarray, np.ndarray, int, int, int, int, int]]
        for stage_keys in self.stages.values():
            for key in stage_keys:
                qm = data[key + "_qmeta"]
                stride, pad, groups, has_relu, w_fp, b_fp, a_fp = [int(v) for v in qm]
                w_int8 = data[key + "_w_int8"]  # stored on disk strictly as np.int8!
                b_int16 = data[key + "_b_int16"]
                w_deq = w_int8.astype(np.float32) * float(2.0 ** (-w_fp))
                b_deq = b_int16.astype(np.float32) * float(2.0 ** (-b_fp))
                self.ops[key] = (w_deq, b_deq, stride, pad, groups, has_relu, a_fp)

        self.backend_label = "INT8_ARM_PS"
        self.runtime_version = "INT8 Fixed-Point (OpenCV-SIMD + NumPy, 200-chip calibrated)"
        self.active_provider = "INT8_FixedPoint_ARM_PS (Cortex-A53, no ONNX needed)"
        self.dpu_subgraph_count = None
        self.cpu_bridge_subgraphs = []  # type: List[str]
        self.dpu_hw_info = query_evk1000_dpu_info()

        print(
            "INT8 input : {} INT8 fix_point={} (model={}, {:.1f} KB)".format(
                self.in_dims, self.input_fix_point, npz_path.name, npz_path.stat().st_size / 1024.0
            ),
            flush=True,
        )
        print("INT8 output: {} INT8 fix_point={}".format(self.out_dims_nhwc[0], self.out_fp), flush=True)

    @staticmethod
    def _quant_clamp_inplace(y: np.ndarray, fix_point: int) -> np.ndarray:
        """Exact in-place INT8 fixed-point activation quantization: clip(round(y * 2^fp), -128, 127) * 2^-fp."""
        s = float(2.0 ** fix_point)
        np.multiply(y, s, out=y)
        np.rint(y, out=y)
        np.clip(y, -128.0, 127.0, out=y)
        np.multiply(y, 1.0 / s, out=y)
        return y

    def _run_conv_int8(self, x: np.ndarray, key: str) -> np.ndarray:
        w, b, stride, pad, groups, has_relu, a_fp = self.ops[key]
        c_out, _, kh, kw = w.shape
        c_in, h, wi = x.shape

        if kh == 1 and kw == 1 and stride == 1 and groups == 1:
            y = (w.reshape(c_out, c_in) @ x.reshape(c_in, h * wi)).reshape(c_out, h, wi) + b[:, None, None]
        elif cv2 is not None and groups == c_in and kh == 3 and kw == 3 and pad == 1:
            oh, ow = h // stride, wi // stride
            y = np.empty((c_out, oh, ow), dtype=np.float32)
            if stride == 1:
                for c in range(c_out):
                    y[c] = cv2.filter2D(x[c], cv2.CV_32F, w[c, 0], borderType=cv2.BORDER_CONSTANT) + b[c]
            else:
                for c in range(c_out):
                    y[c] = cv2.filter2D(x[c], cv2.CV_32F, w[c, 0], borderType=cv2.BORDER_CONSTANT)[::stride, ::stride] + b[c]
        elif cv2 is not None and kh == 3 and kw == 3 and pad == 1:
            oh, ow = h // stride, wi // stride
            y = np.empty((c_out, oh, ow), dtype=np.float32)
            for oc in range(c_out):
                acc = cv2.filter2D(x[0], cv2.CV_32F, w[oc, 0], borderType=cv2.BORDER_CONSTANT)[::stride, ::stride]
                for ic in range(1, c_in):
                    acc += cv2.filter2D(x[ic], cv2.CV_32F, w[oc, ic], borderType=cv2.BORDER_CONSTANT)[::stride, ::stride]
                y[oc] = acc + b[oc]
        else:
            xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant") if pad > 0 else x
            oh = (h + 2 * pad - kh) // stride + 1
            ow = (wi + 2 * pad - kw) // stride + 1
            y = np.broadcast_to(b[:, None, None], (c_out, oh, ow)).copy()
            for dy in range(kh):
                for dx in range(kw):
                    y += w[:, 0, dy, dx][:, None, None] * xp[:, dy : dy + oh * stride : stride, dx : dx + ow * stride : stride]

        if has_relu:
            np.maximum(y, 0.0, out=y)
        return self._quant_clamp_inplace(y, a_fp)

    def _run_stage(self, x: np.ndarray, name: str) -> np.ndarray:
        for key in self.stages[name]:
            x = self._run_conv_int8(x, key)
        return x

    def prepare_input(self, canvas_hwc_float01: np.ndarray) -> np.ndarray:
        """Quantize float32 [0, 1] NHWC image to true INT8 NHWC (1, 640, 640, 3) at input_fix_point=6."""
        q = np.clip(np.rint(canvas_hwc_float01 * self.in_scale), -128.0, 127.0).astype(np.int8)
        return np.ascontiguousarray(q[None, ...])

    def run_prepared(self, prepared_int8_nhwc: np.ndarray) -> List[np.ndarray]:
        """Execute full INT8 fixed-point graph and return true INT8 NHWC (1, 80, 80, 5) output tensor."""
        x_hwc = prepared_int8_nhwc[0] if prepared_int8_nhwc.ndim == 4 else prepared_int8_nhwc
        x = np.ascontiguousarray(np.transpose(x_hwc.astype(np.float32) * (1.0 / self.in_scale), (2, 0, 1)))

        s8 = self._run_stage(x, "stage_s8")
        s16 = self._run_stage(s8, "stage_s16")
        s32 = self._run_stage(s16, "stage_s32")

        add16 = np.repeat(np.repeat(self._run_stage(s32, "lat32"), 2, axis=1), 2, axis=2) + self._run_stage(s16, "lat16")
        self._quant_clamp_inplace(add16, self.add16_fp)
        p16 = self._run_stage(add16, "fpn16")

        add8 = np.repeat(np.repeat(p16, 2, axis=1), 2, axis=2) + s8
        self._quant_clamp_inplace(add8, self.add8_fp)
        p8 = self._run_stage(add8, "fpn8")
        out_nchw = self._run_stage(p8, "det_head")

        # Return true INT8 NHWC (1, 80, 80, 5) tensor matching DPU .xmodel output layout!
        out_nhwc_int8 = np.clip(np.rint(np.transpose(out_nchw, (1, 2, 0)) * float(2.0 ** self.out_fp)), -128.0, 127.0).astype(np.int8)
        return [np.ascontiguousarray(out_nhwc_int8[None, ...])]

    def postprocess_raw_to_nchw(self, raw_outs: List[np.ndarray]) -> np.ndarray:
        """Dequantize INT8 NHWC (1, 80, 80, 5) -> float32 NCHW (1, 5, 80, 80) via 2^(-output_fix_point)."""
        y_float = raw_outs[0].astype(np.float32) * self.out_scale
        return np.ascontiguousarray(np.transpose(y_float, (0, 3, 1, 2)))


def _has_vitis_vart() -> bool:
    try:
        import vart  # type: ignore  # noqa: F401
        import xir  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _has_onnxruntime() -> bool:
    try:
        import onnxruntime  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _find_int8_arm_npz() -> List[Path]:
    cands = sorted(
        list(SCRIPT_DIR.glob("*int8*arm*.npz"))
        + list(SCRIPT_DIR.glob("*arm_ps*.npz"))
        + list((SCRIPT_DIR / "model").glob("*int8*arm*.npz")),
        key=lambda p: p.stat().st_mtime,
    )
    return cands


def resolve_default_model(provider: str) -> Path:
    """Auto-select INT8 .xmodel (DPU) -> INT8 .onnx (if ORT exists) -> INT8 mobilenet_int8_arm.npz (ARM Cortex-A53)."""
    req = provider.lower()
    xmodels = sorted(
        list(SCRIPT_DIR.glob("*.xmodel")) + list((SCRIPT_DIR / "model").glob("*.xmodel")),
        key=lambda p: p.stat().st_mtime,
    )
    onnxs = sorted(
        list(SCRIPT_DIR.glob("*.onnx")) + list((SCRIPT_DIR / "model").glob("*.onnx")),
        key=lambda p: p.stat().st_mtime,
    )
    arm_npzs = _find_int8_arm_npz()
    has_vart = _has_vitis_vart()
    has_ort = _has_onnxruntime()

    if req == "dpu":
        if not xmodels:
            raise FileNotFoundError(
                "Requested --provider dpu, but no '.xmodel' found in {}. "
                "Compile with 'bash scripts/build_xmodel_docker.sh' or run INT8 on ARM CPU with '--provider cpu'.".format(
                    SCRIPT_DIR
                )
            )
        return xmodels[-1]

    if req in ("cpu", "arm", "ps"):
        if onnxs and has_ort:
            return onnxs[-1]
        if arm_npzs:
            return arm_npzs[-1]
        if onnxs:
            return onnxs[-1]

    if xmodels and has_vart:
        return xmodels[-1]
    if arm_npzs and not has_ort:
        return arm_npzs[-1]
    if onnxs and has_ort:
        return onnxs[-1]
    if arm_npzs:
        return arm_npzs[-1]
    if xmodels:
        return xmodels[-1]
    if onnxs:
        return onnxs[-1]
    raise FileNotFoundError("No INT8 model (.xmodel, .onnx, or mobilenet_int8_arm.npz) found in {}.".format(SCRIPT_DIR))


def create_edge_runner(model_path: Path, provider: str = "auto", threads: int = 0) -> Any:
    """Instantiate VartDpuRunner (.xmodel), OnnxEdgeRunner (INT8 .onnx), or Int8ArmPsRunner (INT8 .npz on ARM PS)."""
    suffix = model_path.suffix.lower()
    req = provider.lower()

    if suffix == ".npz":
        return Int8ArmPsRunner(model_path)

    if suffix == ".xmodel" or req == "dpu":
        if suffix != ".xmodel":
            raise ValueError(
                "--provider dpu requires a compiled '.xmodel' file (got '{}'). "
                "Use '--provider cpu' to run INT8 on the EVK1000 ARM Cortex-A53 CPU.".format(model_path.name)
            )
        return VartDpuRunner(model_path)

    if _has_onnxruntime():
        return OnnxEdgeRunner(model_path, provider=provider, threads=threads)

    arm_npzs = _find_int8_arm_npz()
    if arm_npzs:
        print(
            "[Note] 'onnxruntime' is not installed on this EVK1000 -> running calibrated INT8 Fixed-Point model ({}) on ARM Cortex-A53!".format(
                arm_npzs[-1].name
            ),
            flush=True,
        )
        return Int8ArmPsRunner(arm_npzs[-1])

    raise RuntimeError(
        "Model '{}' requires 'onnxruntime' (not installed) and no 'mobilenet_int8_arm.npz' was found.".format(
            model_path.name
        )
    )


# ==============================================================================
# 4. EVK1000 PC <-> Board Self-Check (Slide 15, 26, 29)
# ==============================================================================

def save_pc_reference(runner: Any, ref_dir: Path, sample_image: Optional[Path] = None) -> None:
    """Save reference NHWC input & output tensors on PC so the EVK1000 board can verify bit/numerical parity."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    imgsz = runner.imgsz
    if sample_image is not None and sample_image.is_file():
        rgb, _ = load_raw_rgb_and_meta(sample_image)
        h, w = rgb.shape[:2]
        crop = rgb[: min(h, imgsz), : min(w, imgsz)]
        canvas = np.zeros((imgsz, imgsz, 3), dtype=np.float32)
        canvas[: crop.shape[0], : crop.shape[1], :] = crop.astype(np.float32) / 255.0
        src_name = sample_image.name
    else:
        rng = np.random.RandomState(42)
        canvas = rng.rand(imgsz, imgsz, 3).astype(np.float32)
        src_name = "synthetic_seed42"

    prep = runner.prepare_input(canvas)
    raw_outs = runner.run_prepared(prep)
    out_nchw = runner.postprocess_raw_to_nchw(raw_outs)

    np.save(str(ref_dir / "ref_input_float_nhwc.npy"), canvas)
    np.save(str(ref_dir / "ref_output_float_nchw.npy"), out_nchw.astype(np.float32))
    if isinstance(runner, (VartDpuRunner, Int8ArmPsRunner)):
        np.save(str(ref_dir / "ref_input_int8_nhwc.npy"), prep.copy())
        for idx_o, o_buf in enumerate(raw_outs):
            np.save(str(ref_dir / "ref_output{}_int8_nhwc.npy".format(idx_o)), o_buf.copy())

    info = {
        "model": runner.model_path.name,
        "provider": runner.active_provider,
        "imgsz": imgsz,
        "source": src_name,
        "num_output_values": int(out_nchw.size),
        "output_shape_nchw": [int(d) for d in out_nchw.shape],
    }
    (ref_dir / "reference_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(
        "[Reference Saved] {} ({} output values from {}) -> {}".format(
            runner.model_path.name, out_nchw.size, src_name, ref_dir
        ),
        flush=True,
    )


def run_board_self_check(runner: Any, ref_dir: Path) -> bool:
    """Compare board DPU / ARM ORT output against PC reference/ (Slide 15 & 29)."""
    int8_in_path = ref_dir / "ref_input_int8_nhwc.npy"
    float_in_path = ref_dir / "ref_input_float_nhwc.npy"

    # Case A: Bit-for-bit INT8 check (VartDpuRunner .xmodel or Int8ArmPsRunner mobilenet_int8_arm.npz)
    if isinstance(runner, (VartDpuRunner, Int8ArmPsRunner)) and int8_in_path.is_file():
        x_int8 = np.load(str(int8_in_path))
        raw_outs = runner.run_prepared(x_int8)
        all_ok = True
        for idx_o, got in enumerate(raw_outs):
            ref_p = ref_dir / "ref_output{}_int8_nhwc.npy".format(idx_o)
            if not ref_p.is_file():
                all_ok = False
                continue
            ref = np.load(str(ref_p))
            diff = np.abs(got.astype(np.int32) - ref.astype(np.int32))
            ident_pct = 100.0 * float(np.mean(diff == 0))
            max_d = int(np.max(diff))
            print(
                "output {}: {:.4f}% identical, largest difference {}".format(got.shape, ident_pct, max_d),
                flush=True,
            )
            if max_d != 0:
                all_ok = False
        if all_ok:
            print("SELF_CHECK = PASS (Board INT8 output matches the PC quantized INT8 model bit for bit)", flush=True)
        else:
            print("SELF_CHECK = DIFFERENT (INT8 outputs differ between PC and board)", flush=True)
        return all_ok

    # Case B: Float / dequantized output check across PC <-> EVK1000 Board (ORT or DPU vs PC float/INT8 ref)
    if not float_in_path.is_file():
        raise FileNotFoundError(
            "Reference folder '{}' not found. Run 'python3 inference.py --save-reference' on PC first.".format(
                float_in_path
            )
        )

    canvas = np.load(str(float_in_path)).astype(np.float32)
    ref_out = np.load(str(ref_dir / "ref_output_float_nchw.npy")).astype(np.float32)
    prep = runner.prepare_input(canvas)
    raw_outs = runner.run_prepared(prep)
    got_out = runner.postprocess_raw_to_nchw(raw_outs).astype(np.float32)

    if got_out.shape != ref_out.shape:
        print(
            "SELF_CHECK = DIFFERENT (shape mismatch: board={} vs reference={})".format(got_out.shape, ref_out.shape),
            flush=True,
        )
        return False

    abs_diff = np.abs(got_out - ref_out)
    max_diff = float(np.max(abs_diff))
    mean_diff = float(np.mean(abs_diff))
    exact_pct = 100.0 * float(np.mean(abs_diff <= 1e-5))
    tol = 0.50 if isinstance(runner, VartDpuRunner) else 1e-3  # DPU fix_point step can be 0.25 (2^-2)
    within_tol_pct = 100.0 * float(np.mean(abs_diff <= tol))

    print(
        "output {} ({} values): {:.4f}% bit-identical | {:.4f}% within tol={} | max_diff={:.6f} | mean_diff={:.6f}".format(
            got_out.shape, got_out.size, exact_pct, within_tol_pct, tol, max_diff, mean_diff
        ),
        flush=True,
    )
    passed = within_tol_pct >= 99.9
    if passed:
        print("SELF_CHECK = PASS (Board output matches PC reference)", flush=True)
    else:
        print("SELF_CHECK = DIFFERENT (Board output diverges from PC reference)", flush=True)
    return passed


# ==============================================================================
# 5. Pure-NumPy mAP@50 & mAP@50-95 + Dataset / .npz Discovery
# ==============================================================================

def _box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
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
    """Compute single-class COCO mAP@50 and mAP@50-95 in pure NumPy."""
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
    """Auto-discover local tif_test/images folder on EVK1000 board, or xView split inside Space_DP repo."""
    for local_sub in ("tif_test", "images", "test_images", "samples"):
        d = SCRIPT_DIR / local_sub
        if d.is_dir():
            imgs = [p for p in sorted(d.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
            if imgs:
                return (imgs[:max_samples] if max_samples and max_samples > 0 else imgs), False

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
# 6. Tiled Raw Satellite Inference, 4-Stage Timings & OpenCV Visualization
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
    runner: Any,
    rgb: np.ndarray,
    imgsz: int,
    head_kind: str,
    grid_scale: float,
    conf: float,
    iou: float,
    scales: Sequence[float],
    chip_forward_times_ms: List[float],
    max_det: int = 800,
) -> Tuple[np.ndarray, np.ndarray, float, Tuple[float, float, float], List[Dict[str, Any]]]:
    """Run single- or multi-scale tiled detection, separating (preprocess_ms, network_ms, postprocess_ms)."""
    h, w = rgb.shape[:2]
    if w < 10 or h < 10:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), 0.0, (0.0, 0.0, 0.0), []

    pad_val = 114.0 / 255.0 if head_kind == "yolo_det" else 0.0

    # Fast single-chip path
    if len(scales) == 1 and abs(scales[0] - 1.0) < 1e-6 and w <= imgsz and h <= imgsz:
        chip_specs = [{"chip_id": "r0_c0", "row": 0, "col": 0, "scale": 1.0, "xyxy_px": [0, 0, w, h]}]
        t_pre0 = time.perf_counter()
        if (w, h) == (imgsz, imgsz):
            canvas = rgb.astype(np.float32) * (1.0 / 255.0)
            pad_box = (0.0, 0.0, 1.0, 1.0)
        elif head_kind == "yolo_det":
            r = min(imgsz / float(w), imgsz / float(h))
            nw, nh = int(round(w * r)), int(round(h * r))
            left, top = int(round((imgsz - nw) / 2.0 - 0.1)), int(round((imgsz - nh) / 2.0 - 0.1))
            resized = resize_rgb(rgb, nw, nh)
            canvas = np.full((imgsz, imgsz, 3), pad_val, dtype=np.float32)
            canvas[top : top + nh, left : left + nw, :] = resized.astype(np.float32) * (1.0 / 255.0)
            pad_box = (left / float(imgsz), top / float(imgsz), nw / float(imgsz), nh / float(imgsz))
        else:
            canvas = np.zeros((imgsz, imgsz, 3), dtype=np.float32)
            canvas[:h, :w, :] = rgb.astype(np.float32) * (1.0 / 255.0)
            pad_box = (0.0, 0.0, w / float(imgsz), h / float(imgsz))
        prep = runner.prepare_input(canvas)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        t_net0 = time.perf_counter()
        raw_outs = runner.run_prepared(prep)
        net_ms = (time.perf_counter() - t_net0) * 1000.0
        chip_forward_times_ms.append(net_ms)

        t_post0 = time.perf_counter()
        raw = runner.postprocess_raw_to_nchw(raw_outs)
        if head_kind == "yolo_det":
            max_raw = float(raw[0, 4:].max()) if raw.shape[1] >= 5 else 0.0
            boxes, scores = decode_yolo_numpy(raw, imgsz=imgsz, conf_threshold=conf, iou_threshold=iou, max_det=max_det)
        else:
            max_raw = float(1.0 / (1.0 + np.exp(-np.clip(raw[0, 0].max(), -40.0, 40.0))))
            boxes, scores = decode_grid_numpy(raw, grid_scale=grid_scale, conf_threshold=conf, iou_threshold=iou, max_det=max_det)
        boxes = unpad_boxes(boxes, pad_box)
        post_ms = (time.perf_counter() - t_post0) * 1000.0
        return boxes, scores, max_raw, (pre_ms, net_ms, post_ms), chip_specs

    # Tiled / multi-scale path for raw large satellite scenes
    merged_boxes = []  # type: List[np.ndarray]
    merged_scores = []  # type: List[np.ndarray]
    chip_specs = []  # type: List[Dict[str, Any]]
    max_raw_conf = 0.0
    pre_ms_tot, net_ms_tot, post_ms_tot = 0.0, 0.0, 0.0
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

                t_pre0 = time.perf_counter()
                crop = rgb[y0:y1_c, x0:x1_c]
                if (cw, ch) != (nw, nh):
                    crop = resize_rgb(crop, nw, nh)
                canvas = np.full((imgsz, imgsz, 3), pad_val, dtype=np.float32)
                canvas[:nh, :nw, :] = crop.astype(np.float32) * (1.0 / 255.0)
                prep = runner.prepare_input(canvas)
                pre_ms_tot += (time.perf_counter() - t_pre0) * 1000.0

                t_net0 = time.perf_counter()
                raw_outs = runner.run_prepared(prep)
                dt_net = (time.perf_counter() - t_net0) * 1000.0
                chip_forward_times_ms.append(dt_net)
                net_ms_tot += dt_net

                t_post0 = time.perf_counter()
                raw = runner.postprocess_raw_to_nchw(raw_outs)
                if head_kind == "yolo_det":
                    tile_max = float(raw[0, 4:].max()) if raw.shape[1] >= 5 else 0.0
                    boxes, scores = decode_yolo_numpy(raw, imgsz=imgsz, conf_threshold=conf, iou_threshold=iou)
                else:
                    tile_max = float(1.0 / (1.0 + np.exp(-np.clip(raw[0, 0].max(), -40.0, 40.0))))
                    boxes, scores = decode_grid_numpy(raw, grid_scale=grid_scale, conf_threshold=conf, iou_threshold=iou)
                max_raw_conf = max(max_raw_conf, tile_max)

                if len(boxes) > 0:
                    cx_px = 0.5 * (boxes[:, 0] + boxes[:, 2]) * imgsz
                    cy_px = 0.5 * (boxes[:, 1] + boxes[:, 3]) * imgsz
                    valid = (cx_px < nw) & (cy_px < nh)
                    boxes, scores = boxes[valid], scores[valid]
                    if len(boxes) > 0:
                        eff_sx = nw / float(max(cw, 1))
                        eff_sy = nh / float(max(ch, 1))
                        b_img = boxes.copy()
                        b_img[:, [0, 2]] = np.clip(((boxes[:, [0, 2]] * imgsz) / eff_sx + x0) / float(w), 0.0, 1.0)
                        b_img[:, [1, 3]] = np.clip(((boxes[:, [1, 3]] * imgsz) / eff_sy + y0) / float(h), 0.0, 1.0)
                        non_empty = ((b_img[:, 2] - b_img[:, 0]) * w >= 2.0) & ((b_img[:, 3] - b_img[:, 1]) * h >= 2.0)
                        if np.any(non_empty):
                            merged_boxes.append(b_img[non_empty])
                            merged_scores.append(scores[non_empty])
                post_ms_tot += (time.perf_counter() - t_post0) * 1000.0

    t_nms0 = time.perf_counter()
    if not merged_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            max_raw_conf,
            (pre_ms_tot, net_ms_tot, post_ms_tot),
            chip_specs,
        )

    cat_boxes = np.concatenate(merged_boxes, axis=0)
    cat_scores = np.concatenate(merged_scores, axis=0)
    keep = numpy_nms(cat_boxes, cat_scores, iou_threshold=iou, max_det=max_det)
    post_ms_tot += (time.perf_counter() - t_nms0) * 1000.0
    return cat_boxes[keep], cat_scores[keep], max_raw_conf, (pre_ms_tot, net_ms_tot, post_ms_tot), chip_specs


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

    chip_bounds = np.array([s["xyxy_px"] for s in chip_specs], dtype=np.float32)
    chip_cx = 0.5 * (chip_bounds[:, 0] + chip_bounds[:, 2])
    chip_cy = 0.5 * (chip_bounds[:, 1] + chip_bounds[:, 3])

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
            rec["bbox_latlon"] = [
                min(tl_geo[0], br_geo[0]),
                min(tl_geo[1], br_geo[1]),
                max(tl_geo[0], br_geo[0]),
                max(tl_geo[1], br_geo[1]),
            ]
        positive.append(rec)
    return positive


def _draw_rect_rgb(canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int], thickness: int = 2) -> None:
    """Draw rectangle on RGB uint8 array using OpenCV (or pure-NumPy fallback if cv2 missing)."""
    if cv2 is not None:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        return
    h, w = canvas.shape[:2]
    xa, xb = max(0, min(w - 1, int(x1))), max(0, min(w - 1, int(x2)))
    ya, yb = max(0, min(h - 1, int(y1))), max(0, min(h - 1, int(y2)))
    if thickness < 0:
        canvas[ya : yb + 1, xa : xb + 1] = color
    else:
        t = max(1, thickness)
        canvas[ya : min(h, ya + t), xa : xb + 1] = color
        canvas[max(0, yb - t + 1) : yb + 1, xa : xb + 1] = color
        canvas[ya : yb + 1, xa : min(w, xa + t)] = color
        canvas[ya : yb + 1, max(0, xb - t + 1) : xb + 1] = color


def _draw_text_rgb(canvas: np.ndarray, text: str, x: int, y_top: int, color: Tuple[int, int, int], scale: float = 0.42) -> None:
    """Draw crisp label text on RGB uint8 array via OpenCV Hershey font."""
    if cv2 is not None:
        cv2.putText(
            canvas,
            text,
            (int(x), int(y_top + 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )


def save_visualization(
    rgb: np.ndarray,
    out_path: Path,
    boxes_norm: np.ndarray,
    scores: np.ndarray,
    positive_chips: Optional[List[Dict[str, Any]]] = None,
    total_chips: int = 1,
    cls_info: Optional[Tuple[int, float]] = None,
) -> Path:
    """Save PNG full-scene detections + zoomed positive chips using OpenCV/NumPy (previewable in EVK1000 Web SSH)."""
    # Default to .png (Slide 14 & 17: Web SSH Explorer opens .png previews directly in browser)
    if out_path.suffix.lower() in (".tif", ".tiff", ".bmp"):
        out_path = out_path.with_suffix(".png")

    vis = rgb.copy()
    h, w = vis.shape[:2]

    if cls_info is not None:
        pred_cls, prob = cls_info
        label = "{} ({:.1%})".format("VEHICLE" if pred_cls == 1 else "BACKGROUND", prob)
        color = (0, 220, 90) if pred_cls == 1 else (220, 80, 80)
        _draw_rect_rgb(vis, 4, 4, 250, 28, (0, 0, 0), thickness=-1)
        _draw_text_rgb(vis, label, 8, 8, color, scale=0.48)
        save_rgb_image(out_path, vis)
        return out_path

    # 1. Highlight detected positive chip positions [x0, y0, x1, y1] on multi-chip raw satellite scenes
    if positive_chips and total_chips > 1:
        for ch in positive_chips:
            cx0, cy0, cx1, cy1 = ch["chip_xyxy_px"]
            _draw_rect_rgb(vis, cx0, cy0, max(cx0 + 1, cx1 - 1), max(cy0 + 1, cy1 - 1), (0, 210, 255), thickness=2)
            badge = "{} [{},{}]: {} veh".format(ch["chip_id"], cx0, cy0, ch["num_vehicles"])
            bw_px = int(7.5 * len(badge)) + 10
            by0 = cy0 + 2 if cy0 + 20 < h else max(0, cy0 - 20)
            _draw_rect_rgb(vis, cx0 + 2, by0, min(w - 1, cx0 + bw_px), min(h - 1, by0 + 18), (0, 25, 45), thickness=-1)
            _draw_text_rgb(vis, badge, cx0 + 6, by0 + 2, (0, 235, 255), scale=0.42)

    # 2. Draw all detected vehicle bounding boxes
    line_w = max(2, min(4, max(w, h) // 600))
    for box, sc in zip(boxes_norm.tolist(), scores.tolist()):
        x1 = int(round(max(0.0, min(w - 1, box[0] * w))))
        y1 = int(round(max(0.0, min(h - 1, box[1] * h))))
        x2 = int(round(max(0.0, min(w - 1, box[2] * w))))
        y2 = int(round(max(0.0, min(h - 1, box[3] * h))))
        _draw_rect_rgb(vis, x1, y1, x2, y2, (0, 255, 100), thickness=line_w)
        _draw_text_rgb(vis, "{:.2f}".format(sc), x1 + 1, max(0, y1 - 14), (255, 230, 0), scale=0.38)

    save_rgb_image(out_path, vis)

    # 3. For tiled raw scenes with positive vehicle chips, save zoomed 1:1 positive chips + contact-sheet mosaic
    if positive_chips and total_chips > 1:
        chips_dir = out_path.parent / "chips"
        chips_dir.mkdir(parents=True, exist_ok=True)
        rendered_panels = []  # type: List[np.ndarray]
        sorted_pos = sorted(positive_chips, key=lambda c: (-c["num_vehicles"], c["row"], c["col"]))

        for ch in sorted_pos:
            cx0, cy0, cx1, cy1 = ch["chip_xyxy_px"]
            crop_vis = rgb[cy0:cy1, cx0:cx1].copy()
            ch_h, cw = crop_vis.shape[:2]
            for v in ch["vehicles"]:
                vx1, vy1, vx2, vy2 = [int(round(val)) for val in v["chip_xyxy_px"]]
                _draw_rect_rgb(crop_vis, vx1, vy1, vx2, vy2, (0, 255, 100), thickness=2)
                _draw_text_rgb(crop_vis, "{:.2f}".format(v["conf"]), vx1 + 1, max(0, vy1 - 14), (255, 230, 0), scale=0.38)

            geo_str = ""
            if "center_latlon" in ch:
                geo_str = " | ({:.4f},{:.4f})".format(ch["center_latlon"][0], ch["center_latlon"][1])
            hdr_text = "{} | px=[{}:{}, {}:{}]{} | {} veh (max {:.2f})".format(
                ch["chip_id"], cx0, cx1, cy0, cy1, geo_str, ch["num_vehicles"], ch["max_conf"]
            )
            pw_panel = max(cw, 420)
            panel = np.full((ch_h + 26, pw_panel, 3), (18, 24, 34), dtype=np.uint8)
            _draw_text_rgb(panel, hdr_text, 8, 5, (0, 235, 255), scale=0.40)
            panel[26 : 26 + ch_h, :cw] = crop_vis

            chip_file = chips_dir / "{}_{}_x{}_y{}.png".format(out_path.stem, ch["chip_id"], cx0, cy0)
            save_rgb_image(chip_file, panel)
            if len(rendered_panels) < 6:
                rendered_panels.append(panel)

        if rendered_panels:
            cols = min(3, len(rendered_panels))
            rows = (len(rendered_panels) + cols - 1) // cols
            pw = max(p.shape[1] for p in rendered_panels)
            ph = max(p.shape[0] for p in rendered_panels)
            pad = 8
            grid_img = np.full((rows * ph + (rows + 1) * pad, cols * pw + (cols + 1) * pad, 3), (10, 14, 20), dtype=np.uint8)
            for idx_p, p_img in enumerate(rendered_panels):
                r_i, c_i = idx_p // cols, idx_p % cols
                y_off = pad + r_i * (ph + pad)
                x_off = pad + c_i * (pw + pad)
                grid_img[y_off : y_off + p_img.shape[0], x_off : x_off + p_img.shape[1]] = p_img
            grid_path = out_path.parent / "{}_chips.png".format(out_path.stem)
            save_rgb_image(grid_path, grid_img)

    return out_path


# ==============================================================================
# 7. Unified EVK1000 Inference, 200-Run Benchmark & Report Writer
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


def _evaluate_npz_chips(
    runner: Any,
    npz_path: Path,
    head_kind: str,
    grid_scale: float,
    conf: float,
    iou: float,
    output_dir: Path,
    provider_req: str,
    warmup: int,
) -> Dict[str, Any]:
    """Run EVK1000 board benchmark + mAP on a packed .npz of normalised NHWC/NCHW test chips (Slide 26)."""
    data = np.load(str(npz_path), allow_pickle=True)
    chip_key = next((k for k in ("chips", "images", "x", "X", "inputs") if k in data.files), data.files[0])
    chips = data[chip_key]
    gt_key = next((k for k in ("boxes", "labels", "gt_boxes", "y") if k in data.files), None)
    raw_gts = data[gt_key] if gt_key is not None else None

    imgsz = runner.imgsz
    chip_times = []  # type: List[float]
    e2e_times = []  # type: List[float]
    all_boxes = []  # type: List[np.ndarray]
    all_scores = []  # type: List[np.ndarray]
    all_gts = []  # type: List[np.ndarray]
    total_dets = 0

    for i in range(len(chips)):
        t_e0 = time.perf_counter()
        arr = chips[i].astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
            arr = np.transpose(arr, (1, 2, 0))  # NCHW -> NHWC
        if arr.max() > 2.0:
            arr = arr * (1.0 / 255.0)
        prep = runner.prepare_input(arr)
        t_n0 = time.perf_counter()
        raw_outs = runner.run_prepared(prep)
        dt_net = (time.perf_counter() - t_n0) * 1000.0
        chip_times.append(dt_net)

        raw = runner.postprocess_raw_to_nchw(raw_outs)
        dec_thr = 0.01 if raw_gts is not None else conf
        if head_kind == "yolo_det":
            boxes, scores = decode_yolo_numpy(raw, imgsz=imgsz, conf_threshold=dec_thr, iou_threshold=iou)
        else:
            boxes, scores = decode_grid_numpy(raw, grid_scale=grid_scale, conf_threshold=dec_thr, iou_threshold=iou)
        e2e_times.append((time.perf_counter() - t_e0) * 1000.0)

        total_dets += int(np.sum(scores >= conf))
        all_boxes.append(boxes)
        all_scores.append(scores)
        if raw_gts is not None:
            g = np.asarray(raw_gts[i], dtype=np.float32)
            all_gts.append(g.reshape((-1, 4)) if g.size > 0 else np.zeros((0, 4), dtype=np.float32))

    metrics = _build_metrics_dict(
        runner=runner,
        head_kind=head_kind,
        provider_req=provider_req,
        mode="npz_chips_benchmark",
        warmup=warmup,
        scales_arg="1.0",
        conf=conf,
        iou=iou,
        num_images=len(chips),
        chip_times=chip_times,
        e2e_times=e2e_times,
        stage_times=None,
        total_dets=total_dets,
    )
    if all_gts:
        map_res = compute_map_numpy(all_boxes, all_scores, all_gts)
        metrics["labeled_images"] = len(all_gts)
        metrics["total_gt_boxes"] = map_res["total_gt"]
        metrics["map50"] = round(map_res["map50"], 5)
        metrics["map95"] = round(map_res["map95"], 5)

    _write_reports(output_dir, runner.model_path.stem, metrics, [])
    return metrics


def _build_metrics_dict(
    runner: Any,
    head_kind: str,
    provider_req: str,
    mode: str,
    warmup: int,
    scales_arg: str,
    conf: float,
    iou: float,
    num_images: int,
    chip_times: Sequence[float],
    e2e_times: Sequence[float],
    stage_times: Optional[Dict[str, List[float]]],
    total_dets: Optional[int],
) -> Dict[str, Any]:
    imgsz = runner.imgsz
    net_stats = _latency_stats(chip_times)
    e2e_stats = _latency_stats(e2e_times)
    metrics = {
        "model": runner.model_path.name,
        "model_path": str(runner.model_path),
        "head_kind": head_kind,
        "backend": runner.backend_label,
        "runtime_version": runner.runtime_version,
        "input_shape": list(runner.in_dims) if isinstance(runner, (VartDpuRunner, Int8ArmPsRunner)) else [1, 3, imgsz, imgsz],
        "output_shape_nchw": [int(d) if isinstance(d, int) else str(d) for d in runner.output_shape_nchw],
        "size_kb": round(runner.model_path.stat().st_size / 1024.0, 2),
        "hostname": socket.gethostname(),
        "platform": "{} ({})".format(platform.system(), platform.machine()),
        "python_version": platform.python_version(),
        "requested_provider": provider_req,
        "active_provider": runner.active_provider,
        "dpu_subgraph_count": runner.dpu_subgraph_count,
        "input_fix_point": runner.input_fix_point,
        "output_fix_points": runner.output_fix_points,
        "dpu_hw_info": runner.dpu_hw_info,
        "mode": mode,
        "warmup_runs": warmup,
        "scales": scales_arg,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "num_images": num_images,
        "num_forward_passes": len(chip_times),
        "network_per_chip": net_stats,
        "gpu_forward": net_stats,  # Backward-compatible key
        "end_to_end": e2e_stats,
    }  # type: Dict[str, Any]

    if stage_times is not None:
        metrics["stage_breakdown_per_image_ms"] = {
            "read_file_mean_ms": round(float(np.mean(stage_times["read"])) if stage_times["read"] else 0.0, 2),
            "preprocess_mean_ms": round(float(np.mean(stage_times["pre"])) if stage_times["pre"] else 0.0, 2),
            "network_mean_ms": round(float(np.mean(stage_times["net"])) if stage_times["net"] else 0.0, 2),
            "postprocess_mean_ms": round(float(np.mean(stage_times["post"])) if stage_times["post"] else 0.0, 2),
        }
    if total_dets is not None:
        metrics["total_vehicles_detected"] = int(total_dets)
        metrics["mean_vehicles_per_image"] = round(total_dets / float(max(1, num_images)), 2)
    return metrics


def run_inference_and_benchmark(
    model_path: Path,
    images: List[Path],
    npz_source: Optional[Path],
    raw_xview_filter: bool,
    labels_dir: Optional[Path],
    output_dir: Path,
    conf: float,
    iou: float,
    scales_arg: str,
    provider: str,
    threads: int,
    warmup: int,
    benchmark_only_iters: int,
    fallback_benchmark_iters: int,
    save_vis: bool,
    max_vis: int,
) -> Dict[str, Any]:
    """Run EVK1000 warmup (default 10), pure DPU/ORT benchmark or full raw satellite pipeline."""
    runner = create_edge_runner(model_path, provider=provider, threads=threads)
    imgsz = runner.imgsz
    head_kind, grid_scale = detect_head_kind(runner.output_shape_nchw, imgsz)

    # 1. Warmup passes (Slide 29: 10 warm-ups before timing)
    dummy_hwc = np.random.RandomState(0).rand(imgsz, imgsz, 3).astype(np.float32)
    dummy_prep = runner.prepare_input(dummy_hwc)
    for _ in range(max(1, warmup)):
        runner.run_prepared(dummy_prep)

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = runner.model_path.stem
    vis_dir = (output_dir / "predictions") if save_vis else None

    # 2A. Explicit '--benchmark N' pure accelerator benchmark (Slide 20 & 29: feeds 1 tensor N times, times nothing else)
    if benchmark_only_iters > 0 or (not images and npz_source is None):
        n_iters = benchmark_only_iters if benchmark_only_iters > 0 else max(10, fallback_benchmark_iters)
        chip_times = []  # type: List[float]
        for _ in range(n_iters):
            t0 = time.perf_counter()
            runner.run_prepared(dummy_prep)
            chip_times.append((time.perf_counter() - t0) * 1000.0)

        stats = _latency_stats(chip_times)
        print(
            "{} only: {:.2f} ms per chip, {:.1f} FPS ({} runs, warmup={})".format(
                runner.backend_label, stats["mean_ms"], stats["fps"], n_iters, warmup
            ),
            flush=True,
        )
        metrics = _build_metrics_dict(
            runner=runner,
            head_kind=head_kind,
            provider_req=provider,
            mode="pure_accelerator_benchmark",
            warmup=warmup,
            scales_arg=scales_arg,
            conf=conf,
            iou=iou,
            num_images=0,
            chip_times=chip_times,
            e2e_times=chip_times,
            stage_times=None,
            total_dets=None,
        )
        _write_reports(output_dir, tag, metrics, [])
        return metrics

    # 2B. Packed .npz 200-chip benchmark + metric (Slide 26)
    if npz_source is not None:
        return _evaluate_npz_chips(
            runner=runner,
            npz_path=npz_source,
            head_kind=head_kind,
            grid_scale=grid_scale,
            conf=conf,
            iou=iou,
            output_dir=output_dir,
            provider_req=provider,
            warmup=warmup,
        )

    # 2C. Full image / raw GeoTIFF pipeline with 4-stage timings + positive chip locator + PNG display
    print(
        "[Inference] Model={} ({}, {}x{}, scales={}) | Images={} | conf>={:.2f}".format(
            runner.model_path.name, head_kind, imgsz, imgsz, scales_arg, len(images), conf
        ),
        flush=True,
    )

    chip_forward_times_ms = []  # type: List[float]
    e2e_times_ms = []  # type: List[float]
    stage_times = {"read": [], "pre": [], "net": [], "post": []}  # type: Dict[str, List[float]]
    predictions_records = []  # type: List[Dict[str, Any]]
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
        t_r0 = time.perf_counter()
        rgb, meta = load_raw_rgb_and_meta(img_path)
        read_ms = (time.perf_counter() - t_r0) * 1000.0
        h, w = rgb.shape[:2]

        if head_kind == "classifier":
            t_p0 = time.perf_counter()
            resized = resize_rgb(rgb, imgsz, imgsz)
            prep = runner.prepare_input(resized.astype(np.float32) * (1.0 / 255.0))
            pre_ms = (time.perf_counter() - t_p0) * 1000.0

            t_n0 = time.perf_counter()
            raw_outs = runner.run_prepared(prep)
            net_ms = (time.perf_counter() - t_n0) * 1000.0
            chip_forward_times_ms.append(net_ms)

            t_po0 = time.perf_counter()
            raw = runner.postprocess_raw_to_nchw(raw_outs)
            logits = raw[0]
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            pred_cls = int(np.argmax(probs))
            p_veh = float(probs[1])
            post_ms = (time.perf_counter() - t_po0) * 1000.0
            e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0

            e2e_times_ms.append(e2e_ms)
            stage_times["read"].append(read_ms)
            stage_times["pre"].append(pre_ms)
            stage_times["net"].append(net_ms)
            stage_times["post"].append(post_ms)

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
                    "read_ms": round(read_ms, 2),
                    "preprocess_ms": round(pre_ms, 2),
                    "forward_ms": round(net_ms, 2),
                    "postprocess_ms": round(post_ms, 2),
                    "e2e_ms": round(e2e_ms, 2),
                }
            )
            if vis_dir is not None and (max_vis <= 0 or idx < max_vis):
                save_visualization(rgb, vis_dir / "{}_{}".format(tag, img_path.name), np.empty((0, 4)), np.empty((0,)), cls_info=(pred_cls, p_veh))
            continue

        scales = parse_scales(scales_arg, w, h, imgsz=imgsz, native_xview=raw_xview_filter, gsd_m=meta.get("gsd_m"))
        decode_thr = eval_conf if has_gt else conf

        boxes_all, scores_all, max_raw, (pre_ms, net_ms, post_ms), chip_specs = infer_image_tiled(
            runner=runner,
            rgb=rgb,
            imgsz=imgsz,
            head_kind=head_kind,
            grid_scale=grid_scale,
            conf=decode_thr,
            iou=iou,
            scales=scales,
            chip_forward_times_ms=chip_forward_times_ms,
        )
        e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
        if w >= 10 and h >= 10:
            e2e_times_ms.append(e2e_ms)
            stage_times["read"].append(read_ms)
            stage_times["pre"].append(pre_ms)
            stage_times["net"].append(net_ms)
            stage_times["post"].append(post_ms)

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
                "read_ms": round(read_ms, 2),
                "preprocess_ms": round(pre_ms, 2),
                "forward_ms": round(net_ms, 2),
                "postprocess_ms": round(post_ms, 2),
                "e2e_ms": round(e2e_ms, 2),
                "positive_chips": positive_chips,
                "detections": boxes_px,
            }
        )

        saved_vis_path = None  # type: Optional[Path]
        if vis_dir is not None and (max_vis <= 0 or idx < max_vis):
            saved_vis_path = save_visualization(
                rgb,
                vis_dir / "{}_{}".format(tag, img_path.name),
                boxes_c,
                scores_c,
                positive_chips=positive_chips,
                total_chips=len(chip_specs),
            )

        if len(images) <= 25 or (idx + 1) % max(1, len(images) // 10) == 0 or (idx + 1) == len(images):
            info = "max_conf={:.2f}".format(scores_c[0]) if n_veh > 0 else "max_raw={:.2f}".format(max_raw)
            gsd_tag = ", {}bit, GSD={:.2f}m".format(meta.get("bit_depth", 8), meta["gsd_m"]) if meta.get("gsd_m") else ""
            chip_tag = " across {}/{} chips".format(len(positive_chips), len(chip_specs)) if len(chip_specs) > 1 else ""
            print(
                "  [{}/{}] {:<34} ({}x{}{}) -> {:3d} vehicles{} ({})".format(
                    idx + 1, len(images), img_path.name, w, h, gsd_tag, n_veh, chip_tag, info
                ),
                flush=True,
            )
            # EVK1000 4-stage timing line (matches Slide 16, 18, 20)
            print(
                "      time: read file {:.1f} ms | pre-process {:.1f} ms | {} {:.1f} ms ({:.2f} ms/chip) | post-process {:.1f} ms".format(
                    read_ms, pre_ms, runner.backend_label, net_ms, net_ms / float(max(1, len(chip_specs))), post_ms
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
            if saved_vis_path is not None and len(images) <= 10:
                print("      saved {}".format(saved_vis_path), flush=True)

    metrics = _build_metrics_dict(
        runner=runner,
        head_kind=head_kind,
        provider_req=provider,
        mode="image_inference_benchmark",
        warmup=warmup,
        scales_arg=scales_arg,
        conf=conf,
        iou=iou,
        num_images=len(images),
        chip_times=chip_forward_times_ms,
        e2e_times=e2e_times_ms,
        stage_times=stage_times,
        total_dets=total_dets_conf,
    )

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
    """Save JSON predictions, CSV per-image & positive-chip tables, JSON benchmark metrics, and TXT summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_json = output_dir / "benchmark_metrics.json"
    summary_txt = output_dir / "benchmark_summary.txt"
    preds_json = output_dir / "predictions.json"
    preds_csv = output_dir / "predictions_summary.csv"
    chips_csv = output_dir / "positive_chips.csv"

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
                    "read_ms",
                    "preprocess_ms",
                    "network_ms",
                    "postprocess_ms",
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
                        rec.get("read_ms", 0.0),
                        rec.get("preprocess_ms", 0.0),
                        rec["forward_ms"],
                        rec.get("postprocess_ms", 0.0),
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

    net = metrics["network_per_chip"]
    e2e = metrics["end_to_end"]
    lines = [
        "======================================================================",
        " Space_DP EVK1000 MPSoC (DPU / ARM Cortex-A53) Benchmark & Predictions",
        "======================================================================",
        " Host / Board     : {} | {} | Python {} | {}".format(
            metrics["hostname"], metrics["platform"], metrics["python_version"], metrics["runtime_version"]
        ),
        " Active Provider  : {} (requested: {})".format(metrics["active_provider"], metrics["requested_provider"]),
        " Model            : {} ({:.1f} KB | head={} | out_nchw={})".format(
            metrics["model"], metrics["size_kb"], metrics["head_kind"], metrics["output_shape_nchw"]
        ),
    ]
    if metrics.get("dpu_subgraph_count") is not None:
        lines.append(
            " DPU Subgraphs    : {} | fix_point in={} out={}".format(
                metrics["dpu_subgraph_count"], metrics["input_fix_point"], metrics["output_fix_points"]
            )
        )
    lines.extend(
        [
            " Images / Chips   : {} images ({} chip forward passes, warmup={})".format(
                metrics["num_images"], metrics["num_forward_passes"], metrics["warmup_runs"]
            ),
            "----------------------------------------------------------------------",
            " {:<16} (per 640x640 chip) : {:7.2f} ms mean | {:7.2f} ms median | {:7.2f} ms p95 | {:6.2f} FPS".format(
                metrics["backend"], net["mean_ms"], net["median_ms"], net["p95_ms"], net["fps"]
            ),
            " End-to-End (per input image)        : {:7.2f} ms mean | {:7.2f} ms median | {:7.2f} ms p95 | {:6.2f} FPS".format(
                e2e["mean_ms"], e2e["median_ms"], e2e["p95_ms"], e2e["fps"]
            ),
        ]
    )
    if "stage_breakdown_per_image_ms" in metrics:
        sb = metrics["stage_breakdown_per_image_ms"]
        lines.append(
            " 4-Stage Mean     : read {:.1f} ms | pre-process {:.1f} ms | {} {:.1f} ms | post-process {:.1f} ms".format(
                sb["read_file_mean_ms"], sb["preprocess_mean_ms"], metrics["backend"], sb["network_mean_ms"], sb["postprocess_mean_ms"]
            )
        )
    if "total_vehicles_detected" in metrics:
        lines.append(
            " Detections (conf>={:.2f})             : {} vehicles total ({:.2f} vehicles/img)".format(
                metrics.get("conf_threshold", 0.25),
                metrics["total_vehicles_detected"],
                metrics["mean_vehicles_per_image"],
            )
        )
    if "map50" in metrics:
        lines.append(
            " Accuracy ({} labeled imgs)          : mAP@50 = {:.2%} | mAP@50-95 = {:.2%} (GT boxes={})".format(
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
        lines.append("   - Visual PNGs  : {}".format(vis_dir))
    lines.append("======================================================================")

    report_str = "\n".join(lines) + "\n"
    summary_txt.write_text(report_str, encoding="utf-8")
    print("\n" + report_str, flush=True)


def print_comparison(res1: Dict[str, Any], res2: Dict[str, Any]) -> None:
    f1, f2 = res1["network_per_chip"], res2["network_per_chip"]
    ratio_sz = res1["size_kb"] / max(res2["size_kb"], 1e-6)
    speedup = f1["mean_ms"] / max(f2["mean_ms"], 1e-6)
    print("=== Side-by-Side Model / Provider Comparison (Slide 26 Row) ===")
    print(
        "  1) {:<26} [{}] | {:8.1f} KB | {:6.2f} ms/chip ({:6.2f} FPS)".format(
            res1["model"], res1["backend"], res1["size_kb"], f1["mean_ms"], f1["fps"]
        )
        + (" | mAP50={:.2%} mAP95={:.2%}".format(res1["map50"], res1["map95"]) if "map50" in res1 else "")
    )
    print(
        "  2) {:<26} [{}] | {:8.1f} KB | {:6.2f} ms/chip ({:6.2f} FPS)".format(
            res2["model"], res2["backend"], res2["size_kb"], f2["mean_ms"], f2["fps"]
        )
        + (" | mAP50={:.2%} mAP95={:.2%}".format(res2["map50"], res2["map95"]) if "map50" in res2 else "")
    )
    print("  Size ratio: {:.2f}x | Per-chip speedup (1 vs 2): {:.2f}x\n".format(ratio_sz, speedup))


def collect_source_inputs(source: Path, max_samples: Optional[int]) -> Tuple[List[Path], Optional[Path]]:
    if source.is_file():
        if source.suffix.lower() == ".npz":
            return [], source
        return [source], None
    if source.is_dir():
        imgs = [p for p in sorted(source.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        return (imgs[:max_samples] if (max_samples and max_samples > 0) else imgs), None
    raise FileNotFoundError("Source path not found: {}".format(source))


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone EVK1000 MPSoC (Vitis AI DPU + ARM CPU) Inference & Benchmark")
    parser.add_argument(
        "--model",
        "-m",
        dest="model",
        type=str,
        default=None,
        help="Path to .xmodel (DPU), .onnx (ARM ORT), or mobilenet_arm_ps.npz (ARM OpenCV+NumPy)",
    )
    parser.add_argument(
        "--onnx",
        nargs="?",
        const="__AUTO_ONNX__",
        default=None,
        metavar="PATH",
        help="Run FP32 ONNX model on the board ARM CPU (CPUExecutionProvider, or OpenCV+NumPy fallback if ORT absent)",
    )
    parser.add_argument(
        "--compare-model",
        "--compare-onnx",
        dest="compare_model",
        type=str,
        default=None,
        help="Optional 2nd model (.xmodel, .onnx, or .npz) for DPU vs ARM CPU comparison",
    )
    parser.add_argument("--source", "-s", type=str, default=None, help="Image file, folder (e.g. ./tif_test), or 200-chip .npz")
    parser.add_argument("--labels-dir", dest="labels_dir", type=str, default=None, help="Optional directory of YOLO .txt labels for mAP")
    parser.add_argument("--raw-xview-labels", dest="raw_xview_labels", action="store_true", help="Filter raw 60-class xView .txt labels to 15 road vehicles")
    parser.add_argument("--output-dir", "-o", type=str, default=str(SCRIPT_DIR / "results"), help="Output directory (default: export_onnx/results)")
    parser.add_argument("--reference-dir", dest="reference_dir", type=str, default=str(SCRIPT_DIR / "reference"), help="Reference directory for --self-check")
    parser.add_argument("--save-reference", dest="save_reference", action="store_true", help="Generate PC reference/ tensors for EVK1000 --self-check")
    parser.add_argument("--self-check", dest="self_check", action="store_true", help="Verify EVK1000 DPU/ARM output against PC reference/ (Slide 15)")
    parser.add_argument("--benchmark", type=int, default=0, help="Run N pure DPU/CPU passes after warm-up (e.g. --benchmark 100)")
    parser.add_argument("--scales", type=str, default="auto", help="Scales: 'auto' (physical 0.30m GSD on GeoTIFFs) or '1.0'")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="xView split when running inside repo without --source")
    parser.add_argument("--max-samples", "--limit", dest="max_samples", type=int, default=200, help="Max images/tiles to process (0 = all)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "dpu", "vitisai", "cpu", "arm", "ps", "cuda", "trt"],
        help="Execution provider: 'auto' (DPU .xmodel -> ARM CPUExecutionProvider -> ARM OpenCV+NumPy), 'dpu', or 'cpu'",
    )
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for ONNX Runtime (0 = auto: 4 on EVK1000 Cortex-A53)")
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up runs before timing (default: 3)")
    parser.add_argument("--benchmark-iters", dest="benchmark_iters", type=int, default=50, help="Fallback pure benchmark runs if no images exist")
    parser.add_argument("--no-vis", dest="no_vis", action="store_true", help="Disable saving PNG visualizations")
    parser.add_argument("--max-vis", dest="max_vis", type=int, default=50, help="Max annotated PNG images to save (0 = save all)")
    args = parser.parse_args()

    provider_eff = args.provider
    if args.onnx is not None:
        provider_eff = "cpu"
        if args.onnx == "__AUTO_ONNX__":
            onnxs = sorted(list(SCRIPT_DIR.glob("*.onnx")) + list((SCRIPT_DIR / "model").glob("*.onnx")), key=lambda p: p.stat().st_mtime)
            model_path = onnxs[-1].resolve() if onnxs else resolve_default_model("cpu")
        else:
            model_path = Path(args.onnx).resolve()
    elif args.model:
        model_path = Path(args.model).resolve()
    else:
        model_path = resolve_default_model(provider_eff)

    out_dir = Path(args.output_dir).resolve()
    ref_dir = Path(args.reference_dir).resolve()
    labels_dir = Path(args.labels_dir).resolve() if args.labels_dir else None

    if args.save_reference or args.self_check:
        runner = create_edge_runner(model_path, provider=provider_eff, threads=args.threads)
        if args.save_reference:
            imgs_ref, _ = discover_default_images(args.split, 1)
            sample_img = Path(args.source).resolve() if (args.source and Path(args.source).is_file()) else (imgs_ref[0] if imgs_ref else None)
            save_pc_reference(runner, ref_dir, sample_image=sample_img)
        if args.self_check:
            ok = run_board_self_check(runner, ref_dir)
            if not ok:
                raise SystemExit(1)
        return

    npz_source = None  # type: Optional[Path]
    if args.benchmark > 0:
        images, raw_xview_filter = [], False
    elif args.source:
        images, npz_source = collect_source_inputs(Path(args.source).resolve(), args.max_samples)
        raw_xview_filter = bool(args.raw_xview_labels)
    else:
        images, raw_xview_filter = discover_default_images(args.split, args.max_samples)
        if args.raw_xview_labels:
            raw_xview_filter = True

    res1 = run_inference_and_benchmark(
        model_path=model_path,
        images=images,
        npz_source=npz_source,
        raw_xview_filter=raw_xview_filter,
        labels_dir=labels_dir,
        output_dir=out_dir,
        conf=args.conf,
        iou=args.iou,
        scales_arg=args.scales,
        provider=provider_eff,
        threads=args.threads,
        warmup=args.warmup,
        benchmark_only_iters=args.benchmark,
        fallback_benchmark_iters=args.benchmark_iters,
        save_vis=not args.no_vis,
        max_vis=args.max_vis,
    )

    if args.compare_model:
        cmp_path = Path(args.compare_model).resolve()
        cmp_prov = "cpu" if (cmp_path.suffix.lower() == ".onnx" and args.provider == "dpu") else args.provider
        res2 = run_inference_and_benchmark(
            model_path=cmp_path,
            images=images,
            npz_source=npz_source,
            raw_xview_filter=raw_xview_filter,
            labels_dir=labels_dir,
            output_dir=out_dir,
            conf=args.conf,
            iou=args.iou,
            scales_arg=args.scales,
            provider=cmp_prov,
            threads=args.threads,
            warmup=args.warmup,
            benchmark_only_iters=args.benchmark,
            fallback_benchmark_iters=args.benchmark_iters,
            save_vis=not args.no_vis,
            max_vis=args.max_vis,
        )
        print_comparison(res1, res2)


if __name__ == "__main__":
    main()
