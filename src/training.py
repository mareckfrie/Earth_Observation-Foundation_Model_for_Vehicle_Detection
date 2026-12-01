"""Training and validation engines for MobileNet and YOLOv8 models.

All hyperparameters, loss weights, early stopping, and directory paths
are dynamically parameterized by config.yaml.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset import ChipDataset, export_chips_to_yolo_format, load_local_split
from src.models import MobileNet, YOLOv8Detector, build_model
from src.utils import (
    compute_classification_metrics,
    get_device,
    plot_training_history,
    save_checkpoint,
    seed_everything,
)
import warnings
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

def build_loss_function(config: Dict[str, Any], device: torch.device) -> nn.Module:
    """Build loss function with optional class weighting from config.

    Args:
        config: Project configuration dictionary.
        device: Active PyTorch compute device.

    Returns:
        nn.Module: Configured CrossEntropyLoss module.
    """
    train_cfg = config.get("training", {})
    loss_cfg = train_cfg.get("loss", {})
    ds_cfg = config.get("dataset", {})

    num_classes = ds_cfg.get("num_classes", 16)
    target_class = ds_cfg.get("class_selected", "large-vehicle")
    classes = ds_cfg.get("classes", [])

    if loss_cfg.get("weighted", False):
        weights = torch.ones(num_classes, device=device)
        target_weight = float(loss_cfg.get("target_weight", ds_cfg.get("target_weight", 7.0)))
        chosen_classes = loss_cfg.get("target_classes") or ds_cfg.get("target_classes") or [target_class]
        for cls_name in chosen_classes:
            if cls_name in classes:
                target_idx = classes.index(cls_name)
                weights[target_idx] = target_weight
        loss_fn = nn.CrossEntropyLoss(weight=weights)
    else:
        loss_fn = nn.CrossEntropyLoss()

    return loss_fn


def build_optimizer(model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
    """Instantiate optimizer specified by configuration.

    Args:
        model: PyTorch model whose parameters are to be optimized.
        config: Project configuration dictionary.

    Returns:
        torch.optim.Optimizer: Configured optimizer instance.
    """
    opt_cfg = config.get("training", {}).get("optimizer", {})
    name = opt_cfg.get("name", "Adam").lower()
    lr = float(config.get("training", {}).get("learning_rate", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0))

    if name == "adam":
        betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
        eps = float(opt_cfg.get("eps", 1e-8))
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
    elif name == "sgd":
        momentum = float(opt_cfg.get("momentum", 0.9))
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    target_class_idx: int,
) -> Tuple[float, Dict[str, float]]:
    """Execute one full training epoch.

    Args:
        model: PyTorch model.
        dataloader: Training DataLoader.
        loss_fn: Loss function module.
        optimizer: Optimizer instance.
        device: Active PyTorch compute device.
        target_class_idx: Integer index of target detection class.

    Returns:
        Tuple[float, Dict[str, float]]: (mean_epoch_loss, metrics_dict).
    """
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        output = model(x_batch)
        loss = loss_fn(output, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)
        preds = output.argmax(dim=1)
        all_preds.append(preds.detach().cpu())
        all_targets.append(y_batch.detach().cpu())

    n_samples = len(dataloader.dataset)
    mean_loss = total_loss / n_samples if n_samples > 0 else 0.0

    cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
    cat_targets = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)
    metrics = compute_classification_metrics(cat_preds, cat_targets, target_class_idx)

    return mean_loss, metrics


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    target_class_idx: int,
) -> Tuple[float, Dict[str, float]]:
    """Execute validation over the dataloader without gradients.

    Args:
        model: PyTorch model.
        dataloader: Validation DataLoader.
        loss_fn: Loss function module.
        device: Active compute device.
        target_class_idx: Integer index of target detection class.

    Returns:
        Tuple[float, Dict[str, float]]: (mean_val_loss, val_metrics_dict).
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            output = model(x_batch)
            loss = loss_fn(output, y_batch)

            total_loss += loss.item() * x_batch.size(0)
            preds = output.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(y_batch.cpu())

    n_samples = len(dataloader.dataset)
    mean_loss = total_loss / n_samples if n_samples > 0 else 0.0

    cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
    cat_targets = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)
    metrics = compute_classification_metrics(cat_preds, cat_targets, target_class_idx)

    return mean_loss, metrics


def train_model(config: Dict[str, Any]) -> Dict[str, Any]:
    """Orchestrate end-to-end training driven entirely by the YAML configuration.

    Args:
        config: Complete configuration dictionary from load_config().

    Returns:
        Dict[str, Any]: Summary containing training history, best metrics, and paths.
    """
    # 1. Seeding and device
    seed = int(config.get("system", {}).get("seed", 42))
    seed_everything(seed)
    device = get_device(config.get("system", {}).get("device", "cuda"))
    print(f"[Space_DP] Using compute device: {device}")

    # Check model selection
    model_type = config.get("model", {}).get("type", "mobilenet").lower()
    if model_type in ("yolov8", "yolo"):
        return train_yolo(config)

    # 2. Paths and Directories
    paths_cfg = config.get("paths", {})
    dataset_root = paths_cfg.get("dataset_root", "DATASET_MIDTERM")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoints_dir = Path(paths_cfg.get("checkpoints_dir", "checkpoints")) / f"run_{timestamp}"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = Path(paths_cfg.get("outputs_dir", "outputs"))
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 3. Data Loading
    splits_cfg = paths_cfg.get("splits", {})
    train_split_name = splits_cfg.get("train", {}).get("sequence_name", "training")
    val_split_name = splits_cfg.get("val", {}).get("sequence_name", "validation")
    img_type = splits_cfg.get("train", {}).get("img_type", "Chips")
    lbl_type = splits_cfg.get("train", {}).get("label_type", "Chips_label_")

    x_train, y_train = load_local_split(dataset_root, train_split_name, type_img=img_type, type_label=lbl_type)
    x_val, y_val = load_local_split(dataset_root, val_split_name, type_img=img_type, type_label=lbl_type)

    print(f"[Space_DP] Dataset root: {dataset_root}")
    print(f"[Space_DP] Loaded {len(x_train):,} training chips | {len(x_val):,} validation chips")

    train_dataset = ChipDataset(x_train, y_train, config=config)
    val_dataset = ChipDataset(x_val, y_val, config=config) if len(x_val) > 0 else None

    dl_cfg = config.get("training", {}).get("dataloader", {})
    batch_size = int(config.get("training", {}).get("batch_size", 16))
    num_workers = int(dl_cfg.get("num_workers", 2))
    pin_memory = bool(dl_cfg.get("pin_memory", True))

    sampler = None
    shuffle_train = bool(dl_cfg.get("shuffle_train", True))
    if dl_cfg.get("weighted_sampler", False) and len(train_dataset) > 0:
        ds_cfg = config.get("dataset", {})
        chosen_classes = set(ds_cfg.get("target_classes") or [ds_cfg.get("class_selected", "large-vehicle")])
        target_w = float(ds_cfg.get("target_weight", 7.0))
        chosen_indices = {train_dataset.class_to_idx[c] for c in chosen_classes if c in train_dataset.class_to_idx}
        sample_weights = [
            target_w if train_dataset.get_label(i) in chosen_indices else 1.0
            for i in range(len(train_dataset))
        ]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle_train = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        if val_dataset is not None
        else None
    )

    # 4. Model, Loss, Optimizer
    model = build_model(config, device=device)
    loss_fn = build_loss_function(config, device=device)
    optimizer = build_optimizer(model, config)
    target_idx = train_dataset.target_idx

    epochs = int(config.get("training", {}).get("epochs", 30))
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "train_precision": [],
        "train_recall": [],
        "train_iou": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    early_cfg = config.get("training", {}).get("early_stopping", {})
    patience = int(early_cfg.get("patience", 10))
    early_stopping_counter = 0

    print(f"[Space_DP] Starting training for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device, target_idx
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_metrics["accuracy"])
        history["train_precision"].append(train_metrics["precision"])
        history["train_recall"].append(train_metrics["recall"])
        history["train_iou"].append(train_metrics["iou"])
        history["train_f1"].append(train_metrics["f1"])

        val_loss_str = "N/A"
        is_best = False

        if val_loader:
            val_loss, val_metrics = validate_one_epoch(
                model, val_loader, loss_fn, device, target_idx
            )
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_metrics["accuracy"])
            val_loss_str = f"{val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.2%}"

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                is_best = True
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Acc: {train_metrics['accuracy']:.2%} | "
            f"Prec: {train_metrics['precision']:.2%} | "
            f"Rec: {train_metrics['recall']:.2%} | "
            f"F1: {train_metrics['f1']:.2%} | "
            f"Val Loss: {val_loss_str}"
        )

        # Save checkpoint
        save_metrics = {
            "train_loss": train_loss,
            "train_acc": train_metrics["accuracy"],
            "train_f1": train_metrics["f1"],
            "val_loss": best_val_loss if val_loader else 0.0,
        }
        save_checkpoint(
            model,
            optimizer,
            epoch,
            save_metrics,
            checkpoints_dir,
            config=config,
            is_best=is_best,
        )

        if early_cfg.get("enabled", False) and early_stopping_counter >= patience:
            print(f"[Space_DP] Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    # Save training curves
    plot_file = outputs_dir / f"training_curves_{timestamp}.png"
    plot_training_history(history, save_path=plot_file)

    return {
        "checkpoints_dir": str(checkpoints_dir),
        "history": history,
        "best_val_loss": best_val_loss,
    }


def train_yolo(config: Dict[str, Any]) -> Dict[str, Any]:
    """Train YOLOv8 on chipped satellite imagery using YAML configuration."""
    yolo_cfg = config.get("model", {}).get("yolov8", {})
    ds_cfg = config.get("dataset", {})
    paths_cfg = config.get("paths", {})
    dataset_root = paths_cfg.get("dataset_root", "DATASET_MIDTERM")
    yolo_export_dir = config.get("preprocessing", {}).get("yolo_export_dir", f"{dataset_root}/yolo_dataset")

    target_classes = yolo_cfg.get("target_classes", ds_cfg.get("target_classes", ["large-vehicle", "small-vehicle"]))
    target_class_weight = yolo_cfg.get("target_class_weight", ds_cfg.get("target_weight", 7.0))
    imgsz = int(yolo_cfg.get("imgsz", 256))

    # Export dataset to YOLO format if needed (or when weighted train.txt is missing / forced)
    data_yaml_path = Path(yolo_export_dir) / "data.yaml"
    train_manifest_path = Path(yolo_export_dir) / "train.txt"
    force_export = bool(yolo_cfg.get("force_export", False))
    if force_export or not data_yaml_path.exists() or not train_manifest_path.exists():
        print(f"[Space_DP] Generating YOLOv8 dataset format at: {yolo_export_dir} (class weight={target_class_weight})")
        data_yaml_path = export_chips_to_yolo_format(
            dataset_root=dataset_root,
            output_dir=yolo_export_dir,
            target_classes=target_classes,
            img_size=imgsz,
            target_class_weight=target_class_weight,
        )

    detector = YOLOv8Detector(
        model_name=yolo_cfg.get("model_name", "yolov8n.pt"),
        conf_threshold=float(yolo_cfg.get("conf_threshold", 0.25)),
        iou_threshold=float(yolo_cfg.get("iou_threshold", 0.45)),
        target_classes=target_classes,
    )

    train_cfg = config.get("training", {})
    opt_cfg = train_cfg.get("optimizer", {})
    early_cfg = train_cfg.get("early_stopping", {})

    epochs = int(train_cfg.get("epochs", 50))
    batch = int(train_cfg.get("batch_size", 16))
    lr0 = float(opt_cfg.get("lr", train_cfg.get("learning_rate", 0.001)))
    optimizer_name = str(opt_cfg.get("name", "AdamW"))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0005))
    patience = int(early_cfg.get("patience", 6)) if early_cfg.get("enabled", True) else 0
    checkpoints_dir = paths_cfg.get("checkpoints_dir", "checkpoints")
    run_name = str(yolo_cfg.get("run_name", "yolov8_vehicle_run_v2"))

    # Augmentation controls from config (preserve satellite colors & avoid mosaic splitting)
    mosaic = float(yolo_cfg.get("mosaic", 0.0))
    flipud = float(yolo_cfg.get("flipud", 0.0))
    hsv_h = float(yolo_cfg.get("hsv_h", 0.0))
    hsv_s = float(yolo_cfg.get("hsv_s", 0.0))
    hsv_v = float(yolo_cfg.get("hsv_v", 0.0))

    print(
        f"[Space_DP] Starting YOLOv8 training ({epochs} epochs, imgsz={imgsz}, batch={batch}, "
        f"optimizer={optimizer_name}, lr0={lr0}, flipud={flipud}, mosaic={mosaic}, "
        f"class_weight={target_class_weight}, run={run_name})..."
    )
    results = detector.train(
        data_yaml=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        optimizer=optimizer_name,
        lr0=lr0,
        weight_decay=weight_decay,
        patience=patience,
        project=checkpoints_dir,
        name=run_name,
        mosaic=mosaic,
        flipud=flipud,
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        exist_ok=True,
    )
    return {"results": results, "data_yaml": str(data_yaml_path), "checkpoints_dir": f"{checkpoints_dir}/{run_name}"}
