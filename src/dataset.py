"""Dataset loaders for Kaggle xView (primary) and DOTA chips (legacy)."""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import rasterio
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
# 1. Kaggle xView Unified Vehicle Dataset (0 = background, 1 = vehicle)
# ==============================================================================

def get_xview_vehicle_ids(data_config: Dict[str, Any]) -> set[int]:
    """Return the set of original xView class IDs collapsed into the single `vehicle` class."""
    cls_map = data_config.get("vehicle_classes") or data_config.get("truck_classes") or {}
    return {int(cid) for cid in cls_map}


def resolve_xview_root(data_config: Dict[str, Any], project_root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the local Kaggle xView directory from xview_yolo.yaml."""
    xview_root = Path(data_config.get("path", "DATASET_MIDTERM/kaggle/input/xview-yolo-dataset"))
    if not xview_root.is_absolute():
        base = Path(project_root) if project_root else Path.cwd()
        xview_root = (base / xview_root).resolve()
    if not xview_root.is_dir():
        raise FileNotFoundError(f"xView dataset directory not found: {xview_root}")
    return xview_root


def resolve_xview_image_path(entry: str, xview_root: Path) -> Path:
    """Map a manifest path (e.g. /kaggle/input/xview-yolo-dataset/images/...) to local disk."""
    p = Path(entry.strip())
    if p.is_absolute():
        parts = p.parts
        rel = Path(*parts[parts.index(xview_root.name) + 1 :]) if xview_root.name in parts else Path(*parts[-2:])
    else:
        rel = p
    return (xview_root / rel).resolve()


def load_xview_split(
    data_config: Dict[str, Any],
    split: str = "train",
    project_root: Optional[Union[str, Path]] = None,
    max_samples: Optional[int] = None,
) -> Tuple[List[Path], List[int]]:
    """Load xView image paths and unified binary vehicle labels (0=background, 1=vehicle)."""
    xview_root = resolve_xview_root(data_config, project_root=project_root)
    manifest = data_config.get(split)
    if not manifest:
        raise ValueError(f"Split '{split}' not defined in xView data config.")

    manifest_path = Path(manifest) if Path(manifest).is_absolute() else xview_root / manifest
    if not manifest_path.is_file():
        raise FileNotFoundError(f"xView {split} manifest not found: {manifest_path}")

    vehicle_ids = get_xview_vehicle_ids(data_config)
    image_paths: List[Path] = []
    labels: List[int] = []

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry:
            continue
        img_path = resolve_xview_image_path(entry, xview_root)
        txt_path = img_path.with_suffix(".txt")
        if not img_path.is_file():
            continue

        has_vehicle = 0
        if txt_path.is_file():
            for row in txt_path.read_text(encoding="utf-8").splitlines():
                vals = row.split()
                if len(vals) == 5 and int(vals[0]) in vehicle_ids:
                    has_vehicle = 1
                    break

        image_paths.append(img_path)
        labels.append(has_vehicle)
        if max_samples is not None and len(image_paths) >= max_samples:
            break

    return image_paths, labels


class XViewVehicleDataset(Dataset):
    """PyTorch Dataset returning 640x640 RGB [0, 1] tensors and binary vehicle labels from Kaggle xView.

    Border tiles smaller than `img_size` are zero-padded to preserve native satellite GSD scale.
    """

    def __init__(
        self,
        image_paths: Sequence[Union[str, Path]],
        labels: Sequence[int],
        img_size: Union[int, Tuple[int, int]] = 640,
        augment: bool = False,
    ) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        self.labels = [int(y) for y in labels]
        self.img_size = (img_size, img_size) if isinstance(img_size, int) else (int(img_size[0]), int(img_size[1]))
        self.augment = bool(augment)
        self.target_idx = 1  # 1 = vehicle, 0 = background

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        target_h, target_w = self.img_size
        with Image.open(self.image_paths[index]) as img:
            img = img.convert("RGB")
            w, h = img.size
            if (h, w) == (target_h, target_w):
                arr = np.asarray(img, dtype=np.float32) / 255.0
            elif h <= target_h and w <= target_w:
                canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
                canvas[:h, :w, :] = np.asarray(img, dtype=np.float32) / 255.0
                arr = canvas
            else:
                img = img.resize((target_w, target_h), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0

        x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        if self.augment:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[1])
            k_rot = int(torch.randint(0, 4, (1,)).item())
            if k_rot > 0 and target_h == target_w:
                x = torch.rot90(x, k=k_rot, dims=[1, 2])
        y = torch.tensor(self.labels[index], dtype=torch.long)
        return x, y


XViewTruckDataset = XViewVehicleDataset


def load_xview_detection_split(
    data_config: Dict[str, Any],
    split: str = "train",
    project_root: Optional[Union[str, Path]] = None,
    max_samples: Optional[int] = None,
    min_box_norm: float = 0.0,
) -> Tuple[List[Path], List[np.ndarray]]:
    """Load xView image paths and normalized [x1, y1, x2, y2] vehicle boxes per image."""
    xview_root = resolve_xview_root(data_config, project_root=project_root)
    manifest = data_config.get(split)
    if not manifest:
        raise ValueError(f"Split '{split}' not defined in xView data config.")

    manifest_path = Path(manifest) if Path(manifest).is_absolute() else xview_root / manifest
    if not manifest_path.is_file():
        raise FileNotFoundError(f"xView {split} manifest not found: {manifest_path}")

    vehicle_ids = get_xview_vehicle_ids(data_config)
    image_paths: List[Path] = []
    boxes_list: List[np.ndarray] = []

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry:
            continue
        img_path = resolve_xview_image_path(entry, xview_root)
        if not img_path.is_file():
            continue

        txt_path = img_path.with_suffix(".txt")
        boxes = []
        if txt_path.is_file():
            for row in txt_path.read_text(encoding="utf-8").splitlines():
                vals = row.split()
                if len(vals) == 5 and int(vals[0]) in vehicle_ids:
                    xc, yc, bw, bh = map(float, vals[1:])
                    x1 = max(0.0, min(1.0, xc - bw / 2.0))
                    y1 = max(0.0, min(1.0, yc - bh / 2.0))
                    x2 = max(0.0, min(1.0, xc + bw / 2.0))
                    y2 = max(0.0, min(1.0, yc + bh / 2.0))
                    if (x2 - x1) > min_box_norm and (y2 - y1) > min_box_norm:
                        boxes.append([x1, y1, x2, y2])

        image_paths.append(img_path)
        boxes_list.append(np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32))
        if max_samples is not None and len(image_paths) >= max_samples:
            break

    return image_paths, boxes_list


def _augment_nadir_boxes(
    x: torch.Tensor,
    boxes: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless nadir satellite D4 augmentations (H/V flips + 90-deg rotations) + mild radiometric jitter."""
    # 1. Horizontal flip (x -> 1 - x)
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[2])
        if boxes.numel() > 0:
            x1 = 1.0 - boxes[:, 2]
            x2 = 1.0 - boxes[:, 0]
            boxes[:, 0], boxes[:, 2] = x1, x2

    # 2. Vertical flip (y -> 1 - y)
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[1])
        if boxes.numel() > 0:
            y1 = 1.0 - boxes[:, 3]
            y2 = 1.0 - boxes[:, 1]
            boxes[:, 1], boxes[:, 3] = y1, y2

    # 3. Exact 90/180/270 degree rotation (CCW: torch.rot90 on [H, W] dims=[1, 2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x = torch.rot90(x, k=k, dims=[1, 2])
        if boxes.numel() > 0:
            x1, y1, x2, y2 = boxes[:, 0].clone(), boxes[:, 1].clone(), boxes[:, 2].clone(), boxes[:, 3].clone()
            if k == 1:  # (x, y) -> (y, 1 - x)
                boxes = torch.stack([y1, 1.0 - x2, y2, 1.0 - x1], dim=1)
            elif k == 2:  # (x, y) -> (1 - x, 1 - y)
                boxes = torch.stack([1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1], dim=1)
            elif k == 3:  # (x, y) -> (1 - y, x)
                boxes = torch.stack([1.0 - y2, x1, 1.0 - y1, x2], dim=1)

    # 4. Mild brightness/contrast jitter (sensor exposure invariance)
    if torch.rand(1).item() < 0.5:
        gain = 0.88 + 0.24 * torch.rand(1).item()
        bias = -0.04 + 0.08 * torch.rand(1).item()
        x = (x * gain + bias).clamp_(0.0, 1.0)

    return x.contiguous(), boxes


class XViewDetectionDataset(Dataset):
    """PyTorch Dataset returning 640x640 RGB [0, 1] tensors and aligned [N, 4] xyxy boxes in [0, 1]."""

    def __init__(
        self,
        image_paths: Sequence[Union[str, Path]],
        boxes_list: Sequence[np.ndarray],
        img_size: int = 640,
        augment: bool = False,
        min_box_px: float = 0.0,
    ) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        self.boxes_list = list(boxes_list)
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self.min_box_px = float(min_box_px)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.img_size
        boxes = self.boxes_list[index].copy()

        with Image.open(self.image_paths[index]) as img:
            img = img.convert("RGB")
            w, h = img.size
            if w < 10 or h < 10:
                arr = np.zeros((s, s, 3), dtype=np.float32)
                boxes = np.zeros((0, 4), dtype=np.float32)
            elif (h, w) == (s, s):
                arr = np.asarray(img, dtype=np.float32) / 255.0
            elif h <= s and w <= s:
                canvas = np.zeros((s, s, 3), dtype=np.float32)
                canvas[:h, :w, :] = np.asarray(img, dtype=np.float32) / 255.0
                arr = canvas
                if len(boxes) > 0:
                    boxes[:, [0, 2]] *= w / float(s)
                    boxes[:, [1, 3]] *= h / float(s)
            else:
                img = img.resize((s, s), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0

        if self.min_box_px > 0.0 and len(boxes) > 0:
            min_norm = self.min_box_px / float(s)
            keep = ((boxes[:, 2] - boxes[:, 0]) >= min_norm) & ((boxes[:, 3] - boxes[:, 1]) >= min_norm)
            boxes = boxes[keep]

        x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        y = torch.from_numpy(boxes)
        if self.augment:
            x, y = _augment_nadir_boxes(x, y)
        return x, y


def xview_detection_collate(batch: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Collate function stacking images (B, 3, H, W) while keeping variable-length box lists."""
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return images, targets


# ==============================================================================
# 2. Legacy DOTA Chip Dataset (kept for notebooks)
# ==============================================================================

def load_local_split(
    split_folder: Union[str, Path],
    sequence_name: str,
    type_img: str = "Chips",
    type_label: str = "Chips_label_",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load sorted image and annotation paths for a local DOTA chip split."""
    split_path = Path(split_folder)
    image_dir = split_path / sequence_name / f"{type_img}_{sequence_name}"
    label_dir = split_path / sequence_name / f"{type_label}{sequence_name}"

    if not image_dir.exists() or not label_dir.exists():
        return np.array([], dtype=object), np.array([], dtype=object)

    images = [str(p) for p in sorted(image_dir.iterdir()) if p.is_file()]
    labels = [str(p) for p in sorted(label_dir.iterdir()) if p.is_file()]
    return np.array(images), np.array(labels)


class ChipDataset(Dataset):
    """PyTorch Dataset for DOTA satellite chips and classification labels."""

    def __init__(
        self,
        chip_paths: Sequence[Union[str, Path]],
        label_paths: Sequence[Union[str, Path]],
        class_selected: str = "large-vehicle",
        tensor_size: Tuple[int, int] = (256, 256),
        classes: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.chip_paths = [str(p) for p in chip_paths]
        self.label_paths = [str(p) for p in label_paths]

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
        return self.class_to_idx.get(class_name, 0)

    def get_label(self, index: int) -> int:
        label_path = self.label_paths[index]
        classes_in_chip: List[int] = []

        if Path(label_path).is_file():
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 9 and parts[0] != "none":
                        class_name = parts[8]
                        if class_name == self.class_selected:
                            return self.target_idx
                        classes_in_chip.append(self.get_index(class_name))

        if classes_in_chip:
            return Counter(classes_in_chip).most_common(1)[0][0]
        return self.class_to_idx.get("background", 0)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        with rasterio.open(self.chip_paths[index]) as src:
            chip = src.read()[:3, :, :]

        c, h, w = chip.shape
        target_h, target_w = self.tensor_size
        if (h, w) != (target_h, target_w):
            padded = np.zeros((c, target_h, target_w), dtype=chip.dtype)
            pad_h, pad_w = min(h, target_h), min(w, target_w)
            padded[:, :pad_h, :pad_w] = chip[:, :pad_h, :pad_w]
            chip = padded

        x_tensor = torch.tensor(chip.astype(np.float32) / self.normalization_factor, dtype=torch.float32)
        y_tensor = torch.tensor(self.get_label(index), dtype=torch.long)
        return x_tensor, y_tensor
