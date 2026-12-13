"""Separated training engines for YOLOv8, MobileNet, and ViT on Kaggle xView (640x640, single `vehicle` class)."""

import hashlib
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import warnings

from rasterio.errors import NotGeoreferencedWarning
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.config import load_config
from src.dataset import (
    XViewDetectionDataset,
    XViewVehicleDataset,
    get_xview_vehicle_ids,
    load_xview_detection_split,
    load_xview_split,
    resolve_xview_image_path,
    resolve_xview_root,
    xview_detection_collate,
)
from src.distillation import evaluate_model, evaluate_vit_detector
from src.models import YOLOv8Detector, build_model, compute_vit_detection_loss
from src.utils import (
    compute_balanced_class_weights,
    compute_classification_metrics,
    create_run_dir,
    get_device,
    plot_training_history,
    save_checkpoint,
    seed_everything,
)

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


# ==============================================================================
# Shared Helpers (xView 640x640 DataLoaders + Simple Classification Loop)
# ==============================================================================

def _get_xview_config(config: Dict[str, Any], data_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if data_config is not None:
        return data_config
    yaml_path = config.get("xview", {}).get("data_yaml") or config.get("model", {}).get("yolov8", {}).get("yolo_data_yaml", "config/xview_yolo.yaml")
    return load_config(yaml_path)


def _make_xview_loaders(
    config: Dict[str, Any],
    data_config: Dict[str, Any],
    img_size: int,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = True,
    max_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, List[int]]:
    root = config.get("_project_root")
    train_paths, train_labels = load_xview_split(data_config, "train", project_root=root, max_samples=max_samples)
    val_paths, val_labels = load_xview_split(data_config, "val", project_root=root, max_samples=max_samples)

    train_pos = sum(train_labels)
    val_pos = sum(val_labels)
    print(
        f"[xView] Train: {len(train_paths)} imgs ({train_pos} vehicles, {train_pos / max(1, len(train_paths)):.1%}) | "
        f"Val: {len(val_paths)} imgs ({val_pos} vehicles, {val_pos / max(1, len(val_paths)):.1%}) | chip={img_size}x{img_size}"
    )

    train_loader = DataLoader(
        XViewVehicleDataset(train_paths, train_labels, img_size=img_size, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        XViewVehicleDataset(val_paths, val_labels, img_size=img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, train_labels


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    target_class_idx: int = 1,
) -> Tuple[float, Dict[str, float]]:
    """Run one training epoch and return (mean_loss, metrics)."""
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []
    n_batches = len(dataloader)
    log_every = max(1, n_batches // 5)

    for step, (x_batch, y_batch) in enumerate(dataloader, start=1):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        output = model(x_batch)
        loss = loss_fn(output, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)
        all_preds.append(output.argmax(dim=1).detach().cpu())
        all_targets.append(y_batch.detach().cpu())

        if step % log_every == 0 or step == n_batches:
            print(f"  [batch {step}/{n_batches}] loss={loss.item():.4f}", flush=True)

    n_samples = len(dataloader.dataset)
    mean_loss = total_loss / n_samples if n_samples > 0 else 0.0
    cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
    cat_targets = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)
    return mean_loss, compute_classification_metrics(cat_preds, cat_targets, target_class_idx)


def _run_classification_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    patience: int,
    checkpoints_dir: Path,
    outputs_dir: Path,
    config: Dict[str, Any],
    tag: str,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> Dict[str, Any]:
    history: Dict[str, List[float]] = {k: [] for k in ("train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1")}
    best_val_loss = float("inf")
    wait = 0

    for epoch in range(1, epochs + 1):
        train_loss, tm = train_one_epoch(model, train_loader, loss_fn, optimizer, device, target_class_idx=1)
        vm = evaluate_model(model, val_loader, device, target_class_idx=1, loss_fn=loss_fn)
        val_loss = vm["loss"]
        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(tm["accuracy"])
        history["train_f1"].append(tm["f1"])
        history["val_loss"].append(val_loss)
        history["val_acc"].append(vm["accuracy"])
        history["val_f1"].append(vm["f1"])

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            wait = 0
        else:
            wait += 1

        print(
            f"[{tag}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {tm['accuracy']:.2%} F1: {tm['f1']:.2%} | "
            f"Val Loss: {val_loss:.4f} Acc: {vm['accuracy']:.2%} F1: {vm['f1']:.2%} IoU: {vm['iou']:.2%}"
        )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            {
                "train_loss": train_loss,
                "train_acc": tm["accuracy"],
                "train_f1": tm["f1"],
                "val_loss": val_loss,
                "val_acc": vm["accuracy"],
                "val_f1": vm["f1"],
                "val_iou": vm["iou"],
            },
            checkpoints_dir,
            config=config,
            is_best=is_best,
        )

        if patience > 0 and wait >= patience:
            print(f"[{tag}] Early stopping at epoch {epoch}.")
            break

    plot_training_history(history, save_path=checkpoints_dir / "training_curves.png", show_plot=False)
    return {
        "checkpoints_dir": str(checkpoints_dir),
        "best_checkpoint": str(checkpoints_dir / "best.pt"),
        "best_val_loss": best_val_loss,
        "history": history,
    }


# ==============================================================================
# 1. Dedicated Training: YOLOv8 Detector (xView @ 640x640, single `vehicle` class)
# ==============================================================================

def train_yolo(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    epochs: Optional[int] = None,
    max_samples: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train YOLOv8 / YOLOv8-P2 object detector on Kaggle xView unified `vehicle` annotations."""
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    data_config = _get_xview_config(config, data_config)
    yolo_cfg = config.get("model", {}).get("yolov8", {})
    train_cfg = config.get("training", {}).get("yolov8", config.get("training", {}))
    paths_cfg = config.get("paths", {})
    default_img_size = int(config.get("xview", {}).get("img_size", 640))
    min_train_px = float(config.get("xview", {}).get("min_train_box_px", 2.0))
    min_train_norm = min_train_px / float(default_img_size)
    max_train_boxes = int(config.get("xview", {}).get("max_train_boxes_per_chip", 350))

    checkpoints_dir = Path(save_dir) if save_dir else Path(paths_cfg.get("checkpoints_dir", "checkpoints"))
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    xview_root = resolve_xview_root(data_config, project_root=config.get("_project_root"))
    vehicle_ids = get_xview_vehicle_ids(data_config)

    root_tag = hashlib.sha1(
        f"{xview_root}:{sorted(vehicle_ids)}:{max_samples}:{min_train_px}:{max_train_boxes}".encode("utf-8")
    ).hexdigest()[:10]
    prepared_root = Path(tempfile.gettempdir()) / f"space_dp_xview_vehicles_{root_tag}"
    prepared_root.mkdir(parents=True, exist_ok=True)

    resolved_data: Dict[str, Any] = {"path": str(prepared_root), "nc": 1, "names": {0: "vehicle"}}
    vehicle_counts = {s: 0 for s in ("train", "val", "test")}
    train_img_total, train_img_pos = 0, 0

    for split in ("train", "val", "test"):
        manifest = data_config.get(split)
        if not manifest:
            continue
        manifest_path = Path(manifest) if Path(manifest).is_absolute() else xview_root / manifest
        image_dir, label_dir = prepared_root / "images" / split, prepared_root / "labels" / split
        shutil.rmtree(image_dir, ignore_errors=True)
        shutil.rmtree(label_dir, ignore_errors=True)
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        kept_imgs = 0
        for entry in manifest_path.read_text(encoding="utf-8").splitlines():
            if not entry.strip():
                continue
            image_path = resolve_xview_image_path(entry, xview_root)
            source_label = image_path.with_suffix(".txt")
            filtered = []
            for line in source_label.read_text(encoding="utf-8").splitlines():
                vals = line.split()
                if len(vals) == 5 and int(vals[0]) in vehicle_ids:
                    bw, bh = float(vals[3]), float(vals[4])
                    if split == "train" and (bw < min_train_norm or bh < min_train_norm):
                        continue
                    filtered.append("0 " + " ".join(f"{float(v):.8f}" for v in vals[1:]))
            if split == "train" and max_train_boxes > 0 and len(filtered) > max_train_boxes:
                continue
            vehicle_counts[split] += len(filtered)
            if split == "train":
                train_img_total += 1
                train_img_pos += int(len(filtered) > 0)

            local_img = image_dir / image_path.name
            if not local_img.exists():
                local_img.symlink_to(image_path)
            (label_dir / f"{image_path.stem}.txt").write_text("\n".join(filtered) + ("\n" if filtered else ""), encoding="utf-8")
            kept_imgs += 1
            if max_samples is not None and kept_imgs >= max_samples:
                break

        resolved_data[split] = f"images/{split}"

    data_yaml_path = prepared_root / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(resolved_data, sort_keys=False), encoding="utf-8")

    # Compute coherent classification loss gain from vehicle appearance rate when set to "auto"
    cls_cfg = yolo_cfg.get("cls_loss_weight", "auto")
    if str(cls_cfg).lower() == "auto":
        cls_loss_weight = round(train_img_total / (2.0 * max(1, train_img_pos)), 3)
    else:
        cls_loss_weight = float(cls_cfg)

    imgsz = int(yolo_cfg.get("imgsz", default_img_size))
    arch_yaml = yolo_cfg.get("arch_yaml")
    model_name = yolo_cfg.get("model_name", "yolov8s.pt")
    print(
        f"[YOLOv8] arch={arch_yaml or model_name} (weights={model_name}) | class='vehicle' ({len(vehicle_ids)} subtypes) | "
        f"imgsz={imgsz} | train pos={train_img_pos}/{train_img_total} ({train_img_pos / max(1, train_img_total):.1%}) | "
        f"cls_loss_weight={cls_loss_weight}"
    )

    detector = YOLOv8Detector(
        model_name=model_name,
        arch_yaml=arch_yaml,
        conf_threshold=float(yolo_cfg.get("conf_threshold", 0.25)),
        iou_threshold=float(yolo_cfg.get("iou_threshold", 0.45)),
        target_classes=["vehicle"],
    )

    dev_cfg = str(config.get("system", {}).get("device", "cuda")).lower()
    device = "cpu" if dev_cfg == "cpu" else (dev_cfg.split(":", 1)[1] if ":" in dev_cfg else "0") if dev_cfg.startswith("cuda") else dev_cfg
    base_run_name = str(yolo_cfg.get("run_name", "yolov8_vehicle"))
    run_dir = create_run_dir(checkpoints_dir, base_run_name)
    print(f"[YOLOv8] Run directory: {run_dir}")

    results = detector.train(
        data_yaml=data_yaml_path,
        device=device,
        epochs=int(epochs if epochs is not None else train_cfg.get("epochs", 30)),
        imgsz=imgsz,
        batch=int(train_cfg.get("batch_size", 4)),
        workers=int(train_cfg.get("num_workers", 2)),
        optimizer=str(train_cfg.get("optimizer", "AdamW")),
        lr0=float(train_cfg.get("learning_rate", 1e-3)),
        warmup_bias_lr=float(train_cfg.get("warmup_bias_lr", 0.0)),
        cos_lr=True,
        weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
        patience=int(train_cfg.get("patience", 8)),
        project=str(checkpoints_dir),
        name=run_dir.name,
        mosaic=float(yolo_cfg.get("mosaic", 0.0)),
        scale=float(yolo_cfg.get("scale", 0.20)),
        fliplr=float(yolo_cfg.get("fliplr", 0.5)),
        flipud=float(yolo_cfg.get("flipud", 0.5)),
        hsv_h=float(yolo_cfg.get("hsv_h", 0.0)),
        hsv_s=float(yolo_cfg.get("hsv_s", 0.1)),
        hsv_v=float(yolo_cfg.get("hsv_v", 0.15)),
        cls=cls_loss_weight,
        exist_ok=True,
    )
    return {
        "results": results,
        "data_yaml": str(data_yaml_path),
        "checkpoints_dir": str(run_dir),
        "best_checkpoint": str(run_dir / "weights" / "best.pt"),
        "vehicle_boxes": vehicle_counts,
        "cls_loss_weight": cls_loss_weight,
    }


# ==============================================================================
# 2. Dedicated Training: MobileNet CNN (xView @ 640x640)
# ==============================================================================

def train_mobilenet(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    max_samples: Optional[int] = None,
    epochs: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train MobileNet CNN baseline on Kaggle xView unified vehicle classification."""
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))
    data_config = _get_xview_config(config, data_config)

    cfg = config.get("training", {}).get("mobilenet", {})
    paths_cfg = config.get("paths", {})
    img_size = int(cfg.get("img_size", config.get("xview", {}).get("img_size", 640)))
    batch_size = int(cfg.get("batch_size", 8))
    lr = float(cfg.get("learning_rate", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    n_epochs = int(epochs if epochs is not None else cfg.get("epochs", 15))
    patience = int(cfg.get("patience", 5))
    run_name = str(cfg.get("run_name", "mobilenet_xview"))

    train_loader, val_loader, train_labels = _make_xview_loaders(
        config,
        data_config,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=int(cfg.get("num_workers", 2)),
        max_samples=max_samples,
    )

    model = build_model(config, device=device, model_type="mobilenet")
    class_weights = compute_balanced_class_weights(train_labels, device, override=cfg.get("class_weight", "auto"))
    print(
        f"[MobileNet] Device={device} | Params={sum(p.numel() for p in model.parameters()):,} | "
        f"loss_weights=[bg={class_weights[0]:.3f}, vehicle={class_weights[1]:.3f}] | lr={lr} | epochs={n_epochs}"
    )

    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    base_ckpt_dir = Path(save_dir) if save_dir else Path(paths_cfg.get("checkpoints_dir", "checkpoints"))
    ckpt_dir = create_run_dir(base_ckpt_dir, run_name)
    out_dir = Path(paths_cfg.get("outputs_dir", "outputs"))
    print(f"[MobileNet] Run directory: {ckpt_dir}")

    return _run_classification_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        epochs=n_epochs,
        patience=patience,
        checkpoints_dir=ckpt_dir,
        outputs_dir=out_dir,
        config=config,
        tag=ckpt_dir.name,
    )


# ==============================================================================
# 3. Dedicated Training: ViT (DINOv2 Teacher or Compact ViT Student @ 640x640)
# ==============================================================================

def train_vit(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    role: str = "teacher",
    max_samples: Optional[int] = None,
    epochs: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train/fine-tune ViT bbox detector (DINOv2 with last 3 blocks unfrozen, or TinyViT) with mAP50/mAP95."""
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))
    data_config = _get_xview_config(config, data_config)
    root = config.get("_project_root")

    model_type = "vit_teacher" if role == "teacher" else "vit_student"
    cfg = config.get("training", {}).get(model_type, {})
    paths_cfg = config.get("paths", {})

    img_size = int(cfg.get("img_size", config.get("xview", {}).get("img_size", 640)))
    min_train_px = float(config.get("xview", {}).get("min_train_box_px", 2.0))
    batch_size = int(cfg.get("batch_size", 8))
    lr = float(cfg.get("learning_rate", 5e-4 if role == "teacher" else 1e-3))
    backbone_lr = float(cfg.get("backbone_lr", lr * 0.05))
    warmup_epochs = int(cfg.get("warmup_epochs", 1))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    n_epochs = int(epochs if epochs is not None else cfg.get("epochs", 25))
    patience = int(cfg.get("patience", 6))
    run_name = str(cfg.get("run_name", f"{model_type}_xview"))
    num_workers = int(cfg.get("num_workers", 2))

    train_paths, train_boxes = load_xview_detection_split(data_config, "train", project_root=root, max_samples=max_samples)
    val_paths, val_boxes = load_xview_detection_split(data_config, "val", project_root=root, max_samples=max_samples)
    n_train_boxes = sum(len(b) for b in train_boxes)
    n_val_boxes = sum(len(b) for b in val_boxes)
    print(
        f"[xView Det] Train: {len(train_paths)} imgs ({n_train_boxes} boxes, D4-aug=True, min_px={min_train_px}) | "
        f"Val: {len(val_paths)} imgs ({n_val_boxes} boxes) | chip={img_size}x{img_size}",
        flush=True,
    )

    train_loader = DataLoader(
        XViewDetectionDataset(train_paths, train_boxes, img_size=img_size, augment=True, min_box_px=min_train_px),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=xview_detection_collate,
    )
    val_loader = DataLoader(
        XViewDetectionDataset(val_paths, val_boxes, img_size=img_size, augment=False, min_box_px=0.0),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=xview_detection_collate,
    )

    model = build_model(config, device=device, model_type=model_type)
    trainable = [p for p in model.parameters() if p.requires_grad]
    unfrozen = getattr(model, "unfreeze_last_blocks", 0)
    if hasattr(model, "parameter_groups"):
        param_groups = model.parameter_groups(backbone_lr=backbone_lr, head_lr=lr)
        lr_info = f"backbone_lr={backbone_lr}, head_lr={lr}"
    else:
        param_groups = trainable
        lr_info = f"lr={lr}"

    print(
        f"[{model_type}] Device={device} | Params={sum(p.numel() for p in model.parameters()):,} "
        f"(trainable={sum(p.numel() for p in trainable):,}, unfrozen_blocks={unfrozen}) | {lr_info} | epochs={n_epochs}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    if n_epochs > warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, total_iters=warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs - warmup_epochs), eta_min=1e-6)
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs), eta_min=1e-6)

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    grid_scale = float(getattr(model, "grid_scale", 1.0))

    base_ckpt_dir = Path(save_dir) if save_dir else Path(paths_cfg.get("checkpoints_dir", "checkpoints"))
    ckpt_dir = create_run_dir(base_ckpt_dir, run_name)
    print(f"[{model_type}] Run directory: {ckpt_dir}", flush=True)

    history: Dict[str, List[float]] = {k: [] for k in ("train_loss", "val_loss", "map50", "map95")}
    best_score = (-1.0, -1.0, float("-inf"))
    best_val_loss = float("inf")
    wait = 0
    n_batches = len(train_loader)
    log_every = max(1, n_batches // 5)

    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        did_step = False
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred_map = model(images)
            # Compute CIoU + Varifocal loss strictly in float32 to prevent fp16 underflow on small boxes
            loss, parts = compute_vit_detection_loss(pred_map.float(), targets, grid_scale=grid_scale)

            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                did_step = True

            running_loss += float(loss.item()) * images.size(0)
            if step % log_every == 0 or step == n_batches:
                print(
                    f"  [batch {step}/{n_batches}] loss={loss.item():.4f} "
                    f"(obj={parts['loss_obj']:.3f}, box={parts['loss_box']:.3f})",
                    flush=True,
                )

        train_loss = running_loss / max(1, len(train_loader.dataset))
        vm = evaluate_vit_detector(model, val_loader, device)
        if did_step:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(vm["loss"])
        history["map50"].append(vm["map50"])
        history["map95"].append(vm["map95"])

        score = (vm["map95"], vm["map50"], -vm["loss"])
        is_best = score > best_score
        if is_best:
            best_score = score
            best_val_loss = vm["loss"]
            wait = 0
        else:
            wait += 1

        print(
            f"[{ckpt_dir.name}] Epoch {epoch:02d}/{n_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {vm['loss']:.4f} | "
            f"mAP50: {vm['map50']:.2%} | mAP95: {vm['map95']:.2%}",
            flush=True,
        )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            {"train_loss": train_loss, "val_loss": vm["loss"], "map50": vm["map50"], "map95": vm["map95"]},
            ckpt_dir,
            config=config,
            is_best=is_best,
        )

        if patience > 0 and wait >= patience:
            print(f"[{ckpt_dir.name}] Early stopping at epoch {epoch}.")
            break

    plot_training_history(history, save_path=ckpt_dir / "training_curves.png", show_plot=False)
    return {
        "checkpoints_dir": str(ckpt_dir),
        "best_checkpoint": str(ckpt_dir / "best.pt"),
        "best_val_loss": best_val_loss,
        "history": history,
    }


# ==============================================================================
# 4. Dispatcher
# ==============================================================================

def train_model(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    model_type: Optional[str] = None,
    max_samples: Optional[int] = None,
    epochs: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Dispatch training to train_yolo, train_mobilenet, or train_vit."""
    m_type = (model_type or config.get("model", {}).get("type", "yolov8")).lower()
    if m_type in ("yolov8", "yolo"):
        return train_yolo(config, data_config=data_config, epochs=epochs, max_samples=max_samples, save_dir=save_dir)
    if m_type == "mobilenet":
        return train_mobilenet(config, data_config=data_config, max_samples=max_samples, epochs=epochs, save_dir=save_dir)
    if m_type in ("vit_teacher", "dino", "dinov2"):
        return train_vit(config, data_config=data_config, role="teacher", max_samples=max_samples, epochs=epochs, save_dir=save_dir)
    if m_type in ("vit_student", "vit", "tiny_vit"):
        return train_vit(config, data_config=data_config, role="student", max_samples=max_samples, epochs=epochs, save_dir=save_dir)
    raise ValueError(f"Unknown model_type for training: {m_type}")
