"""Dataset loading, scene-level splitting, chipping, and YOLO conversion.

This module owns:
1. Scene-level train/validation/test splitting to prevent spatial data leakage.
2. The PyTorch ChipDataset for feeding chips to CNN models.
3. Chipping pipelines for large satellite rasters and oriented bounding boxes.
4. YOLO-format conversion utilities for Ultralytics YOLOv8 training.
"""

from collections import Counter
import glob
import os
from pathlib import Path
import re
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset


DEFAULT_DOTA_CLASSES: List[str] = [
    "baseball-diamond",
    "basketball-court",
    "bridge",
    "ground-track-field",
    "harbor",
    "helicopter",
    "large-vehicle",
    "plane",
    "roundabout",
    "ship",
    "small-vehicle",
    "soccer-ball-field",
    "storage-tank",
    "swimming-pool",
    "tennis-court",
    "background",
]


# ==============================================================================
# 1. Scene-Level Split Logic (Prevents spatial data leakage)
# ==============================================================================

def extract_scene_id(filename: Union[str, Path]) -> str:
    """Extract the parent scene ID from a raw image or chip filename.

    Example:
        'P0000.png' -> 'P0000'
        'P0000_x1228_y1842.png' -> 'P0000'
        'P2185_x-25_y0.png' -> 'P2185'

    Args:
        filename: File path or name of the image/chip.

    Returns:
        str: Extracted base scene ID.
    """
    stem = Path(filename).stem
    # Match everything before the coordinate suffix if it's a chip
    match = re.match(r"^(P\d+|[A-Za-z0-9_-]+?)(?:_x-?\d+_y-?\d+)?$", stem)
    if match:
        return match.group(1)
    return stem.split("_x")[0]


def partition_scenes_by_id(
    scene_ids: Sequence[str],
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Partition unique scenes into disjoint train, val, and test splits.

    Crucial for Earth Observation: all chips from the same scene stay strictly
    within the same split to avoid spatial autocorrelation leakage.

    Args:
        scene_ids: List of unique scene IDs.
        val_ratio: Proportion of scenes to allocate to validation.
        test_ratio: Proportion of scenes to allocate to test.
        seed: Random seed for deterministic partitioning.

    Returns:
        Dict[str, List[str]]: Mapping from 'train', 'val', 'test' to lists of scene IDs.
    """
    unique_scenes = sorted(list(set(scene_ids)))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_scenes).tolist()

    n_total = len(shuffled)
    n_test = int(n_total * test_ratio)
    n_val = int(n_total * val_ratio)

    test_scenes = shuffled[:n_test]
    val_scenes = shuffled[n_test : n_test + n_val]
    train_scenes = shuffled[n_test + n_val :]

    return {
        "train": sorted(train_scenes),
        "val": sorted(val_scenes),
        "test": sorted(test_scenes),
    }


def load_local_split(
    split_folder: Union[str, Path],
    sequence_name: str,
    type_img: str = "Chips",
    type_label: str = "Chips_label_",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load matched image and annotation paths for a specific split sequence.

    Args:
        split_folder: Root folder containing the sequence subdirectories.
        sequence_name: Name of the split ('training', 'validation', 'test').
        type_img: Folder prefix for images ('Chips' or 'Images').
        type_label: Folder prefix for labels ('Chips_label_' or 'labelTxt-').

    Returns:
        Tuple[np.ndarray, np.ndarray]: Arrays of sorted image paths and label paths.
    """
    split_path = Path(split_folder)
    image_dir = split_path / sequence_name / f"{type_img}_{sequence_name}"
    label_dir = split_path / sequence_name / f"{type_label}{sequence_name}"

    if not image_dir.exists() or not label_dir.exists():
        return np.array([], dtype=object), np.array([], dtype=object)

    image_files = sorted(list(image_dir.iterdir()))
    label_files = sorted(list(label_dir.iterdir()))

    images = [str(p) for p in image_files if p.is_file()]
    labels = [str(p) for p in label_files if p.is_file()]

    return np.array(images), np.array(labels)


# ==============================================================================
# 2. PyTorch ChipDataset
# ==============================================================================

class ChipDataset(Dataset):
    """PyTorch Dataset for cropped satellite image chips and classification labels.

    Handles on-the-fly raster loading, zero-padding for border chips,
    normalization, and class mapping configured via dictionary or YAML.
    """

    def __init__(
        self,
        chip_paths: Sequence[Union[str, Path]],
        label_paths: Sequence[Union[str, Path]],
        class_selected: str = "large-vehicle",
        tensor_size: Tuple[int, int] = (256, 256),
        classes: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the ChipDataset.

        Args:
            chip_paths: Sequence of file paths to chip images.
            label_paths: Sequence of file paths to chip annotation texts.
            class_selected: Target class name of interest (e.g., 'large-vehicle').
            tensor_size: Output (H, W) tuple to pad/crop to. Defaults to (256, 256).
            classes: Vocabulary of classes. Defaults to DOTA 16 classes.
            config: Optional global configuration dictionary. Overrides defaults if given.
        """
        self.chip_paths = [str(p) for p in chip_paths]
        self.label_paths = [str(p) for p in label_paths]

        # Use config overrides if provided
        if config and "dataset" in config:
            ds_cfg = config["dataset"]
            self.class_selected = ds_cfg.get("class_selected", class_selected)
            self.tensor_size = tuple(ds_cfg.get("tensor_size", tensor_size))
            self.classes = list(ds_cfg.get("classes", classes or DEFAULT_DOTA_CLASSES))
            self.normalization_factor = float(ds_cfg.get("normalization_factor", 255.0))
        else:
            self.class_selected = class_selected
            self.tensor_size = tensor_size
            self.classes = list(classes or DEFAULT_DOTA_CLASSES)
            self.normalization_factor = 255.0

        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.target_idx = self.class_to_idx.get(self.class_selected, 0)

    def __len__(self) -> int:
        return len(self.chip_paths)

    def get_index(self, class_name: str) -> int:
        """Map a class name to its integer index.

        Args:
            class_name: Name of the class string.

        Returns:
            int: Corresponding integer label index.
        """
        return self.class_to_idx.get(class_name, 0)

    def get_label(self, index: int) -> int:
        """Extract the representative class index from an annotation file.

        Args:
            index: Dataset index.

        Returns:
            int: Integer class label index for the chip.
        """
        label_path = self.label_paths[index]
        classes_in_chip: List[int] = []

        if Path(label_path).is_file():
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 9 and parts[0] != "none":
                        class_name = parts[8]
                        # If a single class is prioritized, check matching
                        if class_name == self.class_selected:
                            return self.target_idx
                        idx = self.get_index(class_name)
                        classes_in_chip.append(idx)

        if classes_in_chip:
            # NOTE: Returns the most frequent class if multiple objects exist in chip
            return Counter(classes_in_chip).most_common(1)[0][0]

        # Default to background class index (or 0)
        return self.class_to_idx.get("background", 0)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load, pad, normalize, and return an image chip and its label.

        Args:
            index: Item index.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (X_tensor, y_tensor) with shapes
            (3, H, W) and ().
        """
        path = self.chip_paths[index]
        with rasterio.open(path) as src:
            chip = src.read()
            chip = chip[:3, :, :]  # Ensure RGB 3-channel input

        # Pad border chips with zeros to enforce exact tensor_size
        c, h, w = chip.shape
        target_h, target_w = self.tensor_size
        if (h, w) != (target_h, target_w):
            padded = np.zeros((c, target_h, target_w), dtype=chip.dtype)
            pad_h = min(h, target_h)
            pad_w = min(w, target_w)
            padded[:, :pad_h, :pad_w] = chip[:, :pad_h, :pad_w]
            chip = padded

        chip = chip.astype(np.float32) / self.normalization_factor
        x_tensor = torch.tensor(chip, dtype=torch.float32)
        y_tensor = torch.tensor(self.get_label(index), dtype=torch.long)

        return x_tensor, y_tensor


# ==============================================================================
# 3. Satellite Image Chipping Pipeline
# ==============================================================================

def _to_rgb_uint8(chip: np.ndarray) -> np.ndarray:
    """Convert a (C, H, W) raster array into an (H, W, 3) uint8 RGB array without colormaps."""
    chip_t = np.transpose(chip, (1, 2, 0))
    channels = chip_t.shape[2]
    if channels == 1:
        rgb = np.repeat(chip_t, 3, axis=2)
    elif channels == 2:
        rgb = np.repeat(chip_t[:, :, :1], 3, axis=2)
    else:
        rgb = chip_t[:, :, :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def _get_image_size(img_path: Path, default_size: int = 256) -> Tuple[int, int]:
    """Read actual (width, height) of an image file quickly via PNG header or PIL."""
    try:
        with open(img_path, "rb") as f:
            head = f.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
            w, h = struct.unpack(">II", head[16:24])
            return int(w), int(h)
        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return default_size, default_size


def chip_maker(
    png_path: Union[str, Path],
    root_dir: Union[str, Path],
    chip_size: int = 512,
    overlap: float = 0.4,
    phase: str = "training",
) -> None:
    """Slice a large raster/image into smaller RGB chips with spatial overlap.

    Args:
        png_path: Path to the high-resolution source image.
        root_dir: Destination root dataset directory.
        chip_size: Pixel dimensions of each square chip. Defaults to 512.
        overlap: Overlap fraction between consecutive chips [0.0, 1.0).
        phase: Split name ('training' or 'validation').
    """
    stride = int(chip_size * (1 - overlap))
    outdir = Path(root_dir) / phase / f"Chips_{phase}"
    outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(png_path).stem

    with rasterio.open(png_path) as src:
        w, h = src.width, src.height
        if w <= chip_size and h <= chip_size:
            chip = src.read()
            save_chip = _to_rgb_uint8(chip)
            Image.fromarray(save_chip, mode="RGB").save(outdir / f"{stem}_x0_y0.png")
            return

        for x in range(0, w, stride):
            for y in range(0, h, stride):
                x0 = min(x, max(0, w - chip_size))
                y0 = min(y, max(0, h - chip_size))
                window = Window(col_off=x0, row_off=y0, width=chip_size, height=chip_size)
                chip = src.read(window=window)

                save_chip = _to_rgb_uint8(chip)
                chip_name = f"{stem}_x{x0}_y{y0}.png"
                Image.fromarray(save_chip, mode="RGB").save(outdir / chip_name)


def bbox_chipping(
    png_path: Union[str, Path],
    txt_path: Union[str, Path],
    root_dir: Union[str, Path],
    chip_size: int = 512,
    phase: str = "training",
) -> None:
    """Map full-scene DOTA bounding boxes onto corresponding chipped image files.

    Args:
        png_path: Path to the raw full-scene image.
        txt_path: Path to the raw full-scene label text.
        root_dir: Destination root dataset directory.
        chip_size: Dimensions of the chips.
        phase: Split name ('training' or 'validation').
    """
    from src.utils import get_bbox

    outdir_txt = Path(root_dir) / phase / f"Chips_label_{phase}"
    outdir_chips = Path(root_dir) / phase / f"Chips_{phase}"
    outdir_txt.mkdir(parents=True, exist_ok=True)

    stem_txt = Path(txt_path).stem
    stem_png = Path(png_path).stem
    chips = sorted(list(outdir_chips.glob(f"{stem_png}*")))

    bboxes, classes = get_bbox(txt_path)
    pattern = r"_x(-?\d+)_y(-?\d+)"

    for chip in chips:
        match = re.search(pattern, chip.name)
        if not match:
            continue
        x0, y0 = int(match.group(1)), int(match.group(2))
        bbox_chip = []

        for box, cls_name in zip(bboxes, classes):
            # Check if all four polygon vertices lie inside this chip window
            pts_x = box[0::2]
            pts_y = box[1::2]
            in_window = all(x0 <= px <= x0 + chip_size and y0 <= py <= y0 + chip_size for px, py in zip(pts_x, pts_y))

            if in_window:
                shifted = [f"{px - x0:.1f} {py - y0:.1f}" for px, py in zip(pts_x, pts_y)]
                bbox_chip.append((" ".join(shifted), cls_name))

        out_txt_file = outdir_txt / f"{stem_txt}_x{x0}_y{y0}.txt"
        with open(out_txt_file, "w", encoding="utf-8") as f:
            if bbox_chip:
                for line_str, cls_name in bbox_chip:
                    f.write(f"{line_str}\t{cls_name}\n")
            else:
                f.write("none none none none none none none none background\n")


# ==============================================================================
# 4. YOLOv8 Format Converter
# ==============================================================================

def dota_to_yolo_bbox(pts: Sequence[float], img_w: int = 512, img_h: int = 512) -> Tuple[float, float, float, float]:
    """Convert an 8-point polygon [x1, y1, ..., x4, y4] to YOLO (xc, yc, w, h).

    Args:
        pts: Eight coordinates of the quadrilateral polygon.
        img_w: Width of the image chip. Defaults to 512.
        img_h: Height of the image chip. Defaults to 512.

    Returns:
        Tuple[float, float, float, float]: Normalized (x_center, y_center, width, height) in [0, 1].
    """
    xs = pts[0::2]
    ys = pts[1::2]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    w = max_x - min_x
    h = max_y - min_y
    xc = min_x + w / 2.0
    yc = min_y + h / 2.0

    return (
        max(0.0, min(1.0, xc / img_w)),
        max(0.0, min(1.0, yc / img_h)),
        max(0.0, min(1.0, w / img_w)),
        max(0.0, min(1.0, h / img_h)),
    )


def export_chips_to_yolo_format(
    dataset_root: Union[str, Path],
    output_dir: Union[str, Path],
    target_classes: Optional[List[str]] = None,
    img_size: int = 256,
    target_class_weight: Union[float, int, Dict[str, float]] = 1.0,
) -> Path:
    """Convert chipped DOTA annotations into a standard YOLOv8 dataset directory.

    Reads actual pixel dimensions of each chip image so bounding boxes are
    always normalized accurately, and writes a weighted `train.txt` manifest
    when `target_class_weight > 1` to counter empty-chip imbalance.

    Args:
        dataset_root: Root directory of DOTA chips (containing training/validation).
        output_dir: Destination directory for the YOLO dataset.
        target_classes: Classes to include. Defaults to ['large-vehicle', 'small-vehicle'].
        img_size: Fallback chip dimension if image header cannot be read. Defaults to 256.
        target_class_weight: Sampling weight (repeat factor) for chips containing
            any of the target classes, or a dict mapping class names to weights.

    Returns:
        Path: Path to the generated data.yaml dataset specification file.
    """
    root = Path(dataset_root)
    out = Path(output_dir)
    targets = target_classes or ["large-vehicle", "small-vehicle"]
    class_map = {name: idx for idx, name in enumerate(targets)}

    if isinstance(target_class_weight, dict):
        cls_weights = {name: float(target_class_weight.get(name, 1.0)) for name in targets}
    else:
        w_val = float(target_class_weight)
        cls_weights = {name: w_val for name in targets}

    # Remove stale Ultralytics label caches before regenerating
    for cache_file in out.rglob("*.cache"):
        cache_file.unlink(missing_ok=True)

    train_manifest_entries: List[str] = []

    for split in ["training", "validation"]:
        yolo_split = "train" if split == "training" else "val"
        img_out = out / "images" / yolo_split
        lbl_out = out / "labels" / yolo_split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        chips_dir = root / split / f"Chips_{split}"
        labels_dir = root / split / f"Chips_label_{split}"

        if not chips_dir.exists() or not labels_dir.exists():
            continue

        for label_file in sorted(labels_dir.glob("*.txt")):
            src_img = chips_dir / f"{label_file.stem}.png"
            if not src_img.exists():
                continue

            img_w, img_h = _get_image_size(src_img, default_size=img_size)
            yolo_lines = []
            chip_weight = 1.0

            with open(label_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 9 and parts[0] != "none":
                        cls_name = parts[8]
                        if cls_name in class_map:
                            pts = [float(x) for x in parts[:8]]
                            xc, yc, w, h = dota_to_yolo_bbox(pts, img_w=img_w, img_h=img_h)
                            yolo_lines.append(f"{class_map[cls_name]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                            chip_weight = max(chip_weight, cls_weights.get(cls_name, 1.0))

            # Write YOLO label file
            with open(lbl_out / label_file.name, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

            # Symlink corresponding chip image
            dest_img = img_out / src_img.name
            if not dest_img.exists():
                os.symlink(src_img.resolve(), dest_img)

            if yolo_split == "train":
                repeat_count = max(1, int(round(chip_weight))) if yolo_lines else 1
                rel_img_path = f"./images/train/{src_img.name}"
                train_manifest_entries.extend([rel_img_path] * repeat_count)

    train_ref = "images/train"
    if train_manifest_entries:
        train_txt_path = out / "train.txt"
        with open(train_txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(train_manifest_entries) + "\n")
        train_ref = "train.txt"

    # Generate data.yaml for YOLOv8
    yaml_content = f"""# YOLOv8 Dataset Configuration - Space_DP Vehicles
path: {out.resolve()}
train: {train_ref}
val: images/val

names:
"""
    for idx, name in enumerate(targets):
        yaml_content += f"  {idx}: {name}\n"

    data_yaml_path = out / "data.yaml"
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    return data_yaml_path
