"""Knowledge distillation pipelines (YOLO->MobileNet and DINOv2->ViT Student) on Kaggle xView @ 640x640."""

import copy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import load_config
from src.dataset import (
    XViewDetectionDataset,
    XViewVehicleDataset,
    load_xview_detection_split,
    load_xview_split,
    xview_detection_collate,
)
from src.models import (
    YOLOv8Detector,
    _decode_grid_xyxy,
    build_model,
    compute_vit_detection_loss,
    decode_vit_boxes,
)
from src.utils import (
    compute_balanced_class_weights,
    compute_classification_metrics,
    compute_detection_map,
    create_run_dir,
    export_onnx,
    find_latest_checkpoint,
    get_device,
    load_weights,
    seed_everything,
)


def _resolve_teacher_path(path_str: Optional[str], root: Path, checkpoints_dir: Path, pattern: str) -> Optional[Path]:
    if not path_str or str(path_str).lower() == "auto":
        return find_latest_checkpoint(checkpoints_dir, pattern)
    p = Path(path_str)
    return p if p.is_absolute() else (root / p).resolve()


def _make_xview_distill_loaders(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]],
    img_size: int,
    batch_size: int,
    num_workers: int = 2,
    max_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, List[int]]:
    if data_config is None:
        yaml_path = config.get("xview", {}).get("data_yaml") or config.get("model", {}).get("yolov8", {}).get("yolo_data_yaml", "config/xview_yolo.yaml")
        data_config = load_config(yaml_path)

    root = config.get("_project_root")
    train_paths, train_labels = load_xview_split(data_config, "train", project_root=root, max_samples=max_samples)
    val_paths, val_labels = load_xview_split(data_config, "val", project_root=root, max_samples=max_samples)

    train_loader = DataLoader(
        XViewVehicleDataset(train_paths, train_labels, img_size=img_size, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        XViewVehicleDataset(val_paths, val_labels, img_size=img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    train_pos = sum(train_labels)
    print(
        f"[Distill xView] Train: {len(train_paths)} imgs ({train_pos} vehicles, {train_pos / max(1, len(train_paths)):.1%}) | "
        f"Val: {len(val_paths)} imgs | chip={img_size}x{img_size}"
    )
    return train_loader, val_loader, train_labels


# ==============================================================================
# 1. Core Classification Distillation Loop (YOLO -> MobileNet)
# ==============================================================================

def knowledge_distillation(
    teacher_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    student: nn.Module,
    train_loader: DataLoader,
    learning_rate: float,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    epochs: int,
    class_weights: Optional[torch.Tensor] = None,
    target_class_idx: int = 1,
    val_loader: Optional[DataLoader] = None,
    run_dir: Optional[Path] = None,
    img_size: int = 640,
    onnx_filename: str = "student_best.onnx",
    config: Optional[Dict[str, Any]] = None,
    tag: str = "Distill",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train a classifier student via KL soft-logit distillation + balanced CE, saving best.pt & ONNX."""
    ce_loss = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=1e-4)

    student = student.to(device)
    best_state = copy.deepcopy(student.state_dict())
    best_epoch = 1
    best_score = (-1.0, float("-inf"))
    best_metrics: Dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        all_preds, all_targets = [], []

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.no_grad():
                teacher_logits = teacher_logits_fn(inputs)
            student_logits = student(inputs)

            soft_targets = F.softmax(teacher_logits / T, dim=-1)
            soft_prob = F.log_softmax(student_logits / T, dim=-1)
            soft_loss = F.kl_div(soft_prob, soft_targets, reduction="batchmean") * (T ** 2)
            hard_loss = ce_loss(student_logits, labels)
            loss = soft_target_loss_weight * soft_loss + ce_loss_weight * hard_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            all_preds.append(student_logits.argmax(dim=1).detach().cpu())
            all_targets.append(labels.detach().cpu())

        cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
        cat_targets = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)
        tm = compute_classification_metrics(cat_preds, cat_targets, target_class_idx)
        tm["loss"] = running_loss / max(1, len(train_loader))

        if val_loader is not None and len(val_loader.dataset) > 0:
            vm = evaluate_model(student, val_loader, device, target_class_idx=target_class_idx, loss_fn=ce_loss)
            score = (vm["f1"], -vm["loss"])
            print(
                f"[{tag}] Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {tm['loss']:.4f} F1: {tm['f1']:.2%} | "
                f"Val Loss: {vm['loss']:.4f} Acc: {vm['accuracy']:.2%} F1: {vm['f1']:.2%} IoU: {vm['iou']:.2%}",
                flush=True,
            )
            current_metrics = vm
        else:
            score = (tm["f1"], -tm["loss"])
            print(f"[{tag}] Epoch {epoch:02d}/{epochs:02d} | Loss: {tm['loss']:.4f} Acc: {tm['accuracy']:.2%} F1: {tm['f1']:.2%}", flush=True)
            current_metrics = tm

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(student.state_dict())
            best_metrics = current_metrics

    student.load_state_dict(best_state)
    best_metrics = dict(best_metrics)
    best_metrics["best_epoch"] = best_epoch

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        pt_path = run_dir / "best.pt"
        torch.save(
            {"best_epoch": best_epoch, "model_state_dict": student.state_dict(), "config": config, "metrics": best_metrics},
            pt_path,
        )
        print(f"[{tag}] Saved best epoch ({best_epoch}/{epochs}) to: {pt_path} ({pt_path.stat().st_size / 1024:.1f} KB)")

        onnx_path = export_onnx(student, run_dir / onnx_filename, imgsz=img_size)
        best_metrics["best_checkpoint"] = str(pt_path)
        best_metrics["onnx_path"] = str(onnx_path)
        best_metrics["run_dir"] = str(run_dir)

    return student, best_metrics


def evaluate_yolo_detector(
    teacher: YOLOv8Detector,
    dataloader: DataLoader,
    device: torch.device,
    imgsz: int = 640,
    conf_threshold: float = 0.01,
) -> Dict[str, float]:
    """Evaluate YOLOv8 teacher on a detection DataLoader and return mAP50 and mAP95."""
    all_pred_boxes: List[torch.Tensor] = []
    all_pred_scores: List[torch.Tensor] = []
    all_gt_boxes: List[torch.Tensor] = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            boxes_b, scores_b = teacher.predict_boxes(images, imgsz=imgsz, conf_threshold=conf_threshold)
            all_pred_boxes.extend(boxes_b)
            all_pred_scores.extend(scores_b)
            all_gt_boxes.extend(targets)

    map_metrics = compute_detection_map(all_pred_boxes, all_pred_scores, all_gt_boxes)
    return {"loss": 0.0, "map50": map_metrics["map50"], "map95": map_metrics["map95"]}


# ==============================================================================
# 2. Pipeline 1: YOLOv8 Teacher -> MobileNet Bbox Student (mAP50 & mAP95)
# ==============================================================================

def distill_yolo_to_mobilenet(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    max_samples: Optional[int] = None,
    epochs: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Distill YOLOv8 bbox teacher into MobileNet Stride-8 FPN bbox detector, reporting mAP50/mAP95 & exporting ONNX."""
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))
    root = Path(config.get("_project_root", "."))
    checkpoints_dir = Path(config.get("paths", {}).get("checkpoints_dir", "checkpoints"))
    default_img_size = int(config.get("xview", {}).get("img_size", 640))

    dcfg = config.get("distillation", {}).get("yolo_to_mobilenet", {})
    teacher_weights = _resolve_teacher_path(
        dcfg.get("teacher_weights", "auto"),
        root,
        checkpoints_dir,
        pattern="yolov8_vehicle*/weights/best.pt",
    )
    if teacher_weights is None or not teacher_weights.is_file():
        raise FileNotFoundError(
            f"YOLOv8 teacher weights not found ({teacher_weights}). Train YOLOv8 first with `scripts/train.py --model yolov8`."
        )

    yolo_imgsz = int(dcfg.get("teacher_img_size", default_img_size))
    student_img_size = int(dcfg.get("student_img_size", default_img_size))
    batch_size = int(dcfg.get("batch_size", 8))
    n_epochs = int(epochs if epochs is not None else dcfg.get("epochs", 20))
    lr = float(dcfg.get("learning_rate", 1e-3))
    temp = float(dcfg.get("temperature", 2.0))
    soft_w = float(dcfg.get("soft_target_loss_weight", 0.5))
    hard_w = float(dcfg.get("ce_loss_weight", 0.5))
    run_name = str(dcfg.get("run_name", "cnn_from_yolov8"))
    onnx_filename = str(dcfg.get("onnx_filename", "student_best.onnx"))

    run_dir = create_run_dir(save_dir or checkpoints_dir, run_name)
    print(f"[YOLO->MobileNet] Run directory: {run_dir}", flush=True)
    print(f"[YOLO->MobileNet] Loading YOLOv8 bbox teacher from: {teacher_weights} (imgsz={yolo_imgsz})", flush=True)

    teacher = YOLOv8Detector(model_name=str(teacher_weights))
    student = build_model(config, device=device, model_type="mobilenet")
    print(f"[YOLO->MobileNet] Student params={sum(p.numel() for p in student.parameters()):,}", flush=True)

    if data_config is None:
        yaml_path = config.get("xview", {}).get("data_yaml") or config.get("model", {}).get("yolov8", {}).get("yolo_data_yaml", "config/xview_yolo.yaml")
        data_config = load_config(yaml_path)

    train_paths, train_boxes = load_xview_detection_split(data_config, "train", project_root=root, max_samples=max_samples)
    val_paths, val_boxes = load_xview_detection_split(data_config, "val", project_root=root, max_samples=max_samples)
    num_workers = int(dcfg.get("num_workers", 2))
    min_train_px = float(config.get("xview", {}).get("min_train_box_px", 2.0))

    train_loader = DataLoader(
        XViewDetectionDataset(train_paths, train_boxes, img_size=student_img_size, augment=True, min_box_px=min_train_px),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=xview_detection_collate,
    )
    val_loader = DataLoader(
        XViewDetectionDataset(val_paths, val_boxes, img_size=student_img_size, augment=False, min_box_px=0.0),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=xview_detection_collate,
    )
    print(f"[YOLO->MobileNet] Train: {len(train_paths)} imgs | Val: {len(val_paths)} imgs | chip={student_img_size}x{student_img_size}", flush=True)

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    student_grid_scale = float(getattr(student, "grid_scale", 1.0))

    best_state = copy.deepcopy(student.state_dict())
    best_epoch = 1
    best_score = (-1.0, -1.0, float("-inf"))
    best_metrics: Dict[str, Any] = {}
    n_batches = len(train_loader)
    log_every = max(1, n_batches // 5)

    for epoch in range(1, n_epochs + 1):
        student.train()
        running_loss = 0.0
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                s_map_amp = student(images)
            s_map = s_map_amp.float()

            with torch.no_grad():
                t_logit, t_prob, t_boxes = teacher.predict_grid_targets(
                    images, target_hw=s_map.shape[-2:], imgsz=yolo_imgsz
                )

            gt_loss, _ = compute_vit_detection_loss(s_map, targets, grid_scale=student_grid_scale)

            fg_weight = torch.where(t_prob > 0.05, t_prob, t_prob.pow(2.0) * 0.5)
            t_soft = torch.sigmoid(t_logit / temp)
            obj_distill = (
                (F.binary_cross_entropy_with_logits(s_map[:, 0] / temp, t_soft, reduction="none") * fg_weight).sum()
                / fg_weight.sum().clamp(min=1.0)
            ) * (temp ** 2)

            _, s_boxes = _decode_grid_xyxy(s_map, grid_scale=student_grid_scale)
            w_box = t_prob.reshape(s_map.size(0), -1, 1)
            box_distill = (F.smooth_l1_loss(s_boxes, t_boxes, reduction="none") * w_box).sum() / w_box.sum().clamp(min=1.0)

            loss = hard_w * gt_loss + soft_w * (obj_distill + 5.0 * box_distill)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            if step % log_every == 0 or step == n_batches:
                print(
                    f"  [batch {step}/{n_batches}] loss={loss.item():.4f} "
                    f"(gt={gt_loss.item():.3f}, obj_kd={obj_distill.item():.3f}, box_kd={box_distill.item():.3f})",
                    flush=True,
                )

        scheduler.step()

        train_loss = running_loss / max(1, n_batches)
        vm = evaluate_vit_detector(student, val_loader, device)
        print(
            f"[YOLO->MobileNet] Epoch {epoch:02d}/{n_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {vm['loss']:.4f} | "
            f"mAP50: {vm['map50']:.2%} | mAP95: {vm['map95']:.2%}",
            flush=True,
        )

        score = (vm["map95"], vm["map50"], -vm["loss"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(student.state_dict())
            best_metrics = vm

    student.load_state_dict(best_state)
    best_metrics = dict(best_metrics)
    best_metrics["best_epoch"] = best_epoch

    pt_path = run_dir / "best.pt"
    torch.save(
        {"best_epoch": best_epoch, "model_state_dict": student.state_dict(), "config": config, "metrics": best_metrics},
        pt_path,
    )
    print(f"[YOLO->MobileNet] Saved best epoch ({best_epoch}/{n_epochs}) to: {pt_path} ({pt_path.stat().st_size / 1024:.1f} KB)")
    onnx_path = export_onnx(student, run_dir / onnx_filename, imgsz=student_img_size)
    best_metrics["best_checkpoint"] = str(pt_path)
    best_metrics["onnx_path"] = str(onnx_path)
    best_metrics["run_dir"] = str(run_dir)

    t_val = evaluate_yolo_detector(teacher, val_loader, device, imgsz=yolo_imgsz)
    s_val = best_metrics
    t_params = sum(p.numel() for p in teacher.model.model.parameters())
    t_summary = f"{t_params:,} (~{t_params / 1024:.0f} KB INT8)"
    print(f"\n{'Metric':<12} | {'YOLOv8 Teacher':<24} | {'MobileNet Student':<24} | {'Diff':<12}")
    print("-" * 80)
    for k in ("map50", "map95"):
        v1, v2 = t_val[k], s_val[k]
        print(f"{k.upper():<12} | {v1:<24.2%} | {v2:<24.2%} | {v2 - v1:+.2%}")
    print(f"{'PARAMS':<12} | {t_summary:<24} | {_param_summary(student):<24} |")
    print("-" * 80 + "\n")

    return student, best_metrics


# ==============================================================================
# 3. Pipeline 2: DINOv2 Detector -> ViT Detector Student (mAP50 & mAP95)
# ==============================================================================

def evaluate_vit_detector(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    conf_threshold: float = 0.01,
) -> Dict[str, float]:
    """Evaluate a ViT bbox detector on a DataLoader and return loss, mAP50, and mAP95."""
    model.eval()
    grid_scale = float(getattr(model, "grid_scale", 1.0))
    total_loss = 0.0
    all_pred_boxes: List[torch.Tensor] = []
    all_pred_scores: List[torch.Tensor] = []
    all_gt_boxes: List[torch.Tensor] = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            pred_map = model(images)
            loss, _ = compute_vit_detection_loss(pred_map, targets, grid_scale=grid_scale)
            total_loss += float(loss.item()) * images.size(0)

            boxes_b, scores_b = decode_vit_boxes(pred_map, grid_scale=grid_scale, conf_threshold=conf_threshold)
            all_pred_boxes.extend(boxes_b)
            all_pred_scores.extend(scores_b)
            all_gt_boxes.extend(targets)

    map_metrics = compute_detection_map(all_pred_boxes, all_pred_scores, all_gt_boxes)
    n_samples = len(dataloader.dataset)
    return {
        "loss": total_loss / n_samples if n_samples > 0 else 0.0,
        "map50": map_metrics["map50"],
        "map95": map_metrics["map95"],
    }


def _align_teacher_map(teacher_map: torch.Tensor, target_hw: Tuple[int, int], grid_scale: float) -> torch.Tensor:
    """Crop padded teacher margin if needed and resize dense map to student's grid (H_g, W_g)."""
    if grid_scale < 1.0:
        h_t, w_t = teacher_map.shape[-2:]
        keep_h = max(1, int(round(h_t * grid_scale)))
        keep_w = max(1, int(round(w_t * grid_scale)))
        teacher_map = teacher_map[:, :, :keep_h, :keep_w]
    if teacher_map.shape[-2:] != target_hw:
        teacher_map = F.interpolate(teacher_map, size=target_hw, mode="bilinear", align_corners=False)
    return teacher_map


def distill_dino_to_student(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    max_samples: Optional[int] = None,
    epochs: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Distill DINOv2 bbox teacher into compact ViT detector, reporting mAP50/mAP95 & exporting ONNX."""
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))
    root = Path(config.get("_project_root", "."))
    checkpoints_dir = Path(config.get("paths", {}).get("checkpoints_dir", "checkpoints"))
    default_img_size = int(config.get("xview", {}).get("img_size", 640))

    dcfg = config.get("distillation", {}).get("dino_to_student", {})
    student_img_size = int(dcfg.get("student_img_size", default_img_size))
    batch_size = int(dcfg.get("batch_size", 8))
    n_epochs = int(epochs if epochs is not None else dcfg.get("epochs", 15))
    lr = float(dcfg.get("learning_rate", 1e-3))
    temp = float(dcfg.get("temperature", 4.0))
    soft_w = float(dcfg.get("soft_target_loss_weight", 0.5))
    hard_w = float(dcfg.get("ce_loss_weight", 0.5))
    run_name = str(dcfg.get("run_name", "vit_from_foundation"))
    onnx_filename = str(dcfg.get("onnx_filename", "student_best.onnx"))

    run_dir = create_run_dir(save_dir or checkpoints_dir, run_name)
    print(f"[DINO->Student] Run directory: {run_dir}")

    teacher = build_model(config, device=device, model_type="vit_teacher")
    search_root = save_dir if (save_dir and find_latest_checkpoint(save_dir, "vit_teacher_xview*/best.pt")) else checkpoints_dir
    teacher_weights = _resolve_teacher_path(
        dcfg.get("teacher_weights", "auto"),
        root,
        search_root,
        pattern="vit_teacher_xview*/best.pt",
    )
    if teacher_weights and teacher_weights.is_file():
        ckpt = torch.load(teacher_weights, map_location=device, weights_only=True)
        sd = ckpt.get("model_state_dict", ckpt)
        if set(sd.keys()) == set(teacher.state_dict().keys()):
            teacher.load_state_dict(sd)
            teacher.to(device).eval()
            print(f"[DINO->Student] Loaded fine-tuned DINOv2 teacher from: {teacher_weights}")
        else:
            print(f"[DINO->Student] WARNING: Ignoring incompatible checkpoint ({teacher_weights}); using fresh DINOv2Detector.")
    else:
        print(
            "[DINO->Student] WARNING: No fine-tuned DINOv2 checkpoint found under checkpoints/vit_teacher_xview*/best.pt. "
            "Run `python scripts/train.py --model vit_teacher` first."
        )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = build_model(config, device=device, model_type="vit_student")
    print(f"[DINO->Student] Student params={sum(p.numel() for p in student.parameters()):,}")

    if data_config is None:
        yaml_path = config.get("xview", {}).get("data_yaml") or config.get("model", {}).get("yolov8", {}).get("yolo_data_yaml", "config/xview_yolo.yaml")
        data_config = load_config(yaml_path)

    train_paths, train_boxes = load_xview_detection_split(data_config, "train", project_root=root, max_samples=max_samples)
    val_paths, val_boxes = load_xview_detection_split(data_config, "val", project_root=root, max_samples=max_samples)
    num_workers = int(dcfg.get("num_workers", 2))
    min_train_px = float(config.get("xview", {}).get("min_train_box_px", 2.0))

    train_loader = DataLoader(
        XViewDetectionDataset(train_paths, train_boxes, img_size=student_img_size, augment=True, min_box_px=min_train_px),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=xview_detection_collate,
    )
    val_loader = DataLoader(
        XViewDetectionDataset(val_paths, val_boxes, img_size=student_img_size, augment=False, min_box_px=0.0),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=xview_detection_collate,
    )
    print(f"[DINO->Student] Train: {len(train_paths)} imgs | Val: {len(val_paths)} imgs | chip={student_img_size}x{student_img_size}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs), eta_min=1e-6)
    teacher_grid_scale = float(getattr(teacher, "grid_scale", 1.0))
    student_grid_scale = float(getattr(student, "grid_scale", 1.0))

    best_state = copy.deepcopy(student.state_dict())
    best_epoch = 1
    best_score = (-1.0, -1.0, float("-inf"))
    best_metrics: Dict[str, Any] = {}
    n_batches = len(train_loader)
    log_every = max(1, n_batches // 5)

    for epoch in range(1, n_epochs + 1):
        student.train()
        running_loss = 0.0
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device)
            optimizer.zero_grad()

            s_map = student(images).float()
            with torch.no_grad():
                t_map = _align_teacher_map(teacher(images).float(), s_map.shape[-2:], teacher_grid_scale)

            gt_loss, _ = compute_vit_detection_loss(s_map, targets, grid_scale=student_grid_scale)

            # Foreground-focused objectness + decoded-box distillation (normalized by foreground mass)
            t_prob = torch.sigmoid(t_map[:, 0])
            fg_weight = torch.where(t_prob > 0.05, t_prob, t_prob.pow(2.0) * 0.5)
            t_soft = torch.sigmoid(t_map[:, 0] / temp)
            obj_distill = (
                (F.binary_cross_entropy_with_logits(s_map[:, 0] / temp, t_soft, reduction="none") * fg_weight).sum()
                / fg_weight.sum().clamp(min=1.0)
            ) * (temp ** 2)

            _, s_boxes = _decode_grid_xyxy(s_map, grid_scale=student_grid_scale)
            _, t_boxes = _decode_grid_xyxy(t_map, grid_scale=1.0)
            w_box = t_prob.reshape(s_map.size(0), -1, 1)
            box_distill = (F.smooth_l1_loss(s_boxes, t_boxes, reduction="none") * w_box).sum() / w_box.sum().clamp(min=1.0)

            loss = hard_w * gt_loss + soft_w * (obj_distill + 5.0 * box_distill)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0)
            optimizer.step()
            running_loss += float(loss.item())
            if step % log_every == 0 or step == n_batches:
                print(
                    f"  [batch {step}/{n_batches}] loss={loss.item():.4f} "
                    f"(gt={gt_loss.item():.3f}, obj_kd={obj_distill.item():.3f}, box_kd={box_distill.item():.3f})",
                    flush=True,
                )

        scheduler.step()

        train_loss = running_loss / max(1, len(train_loader))
        vm = evaluate_vit_detector(student, val_loader, device)
        print(
            f"[DINO->Student] Epoch {epoch:02d}/{n_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {vm['loss']:.4f} | "
            f"mAP50: {vm['map50']:.2%} | mAP95: {vm['map95']:.2%}",
            flush=True,
        )

        score = (vm["map95"], vm["map50"], -vm["loss"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(student.state_dict())
            best_metrics = vm

    student.load_state_dict(best_state)
    best_metrics = dict(best_metrics)
    best_metrics["best_epoch"] = best_epoch

    pt_path = run_dir / "best.pt"
    torch.save(
        {"best_epoch": best_epoch, "model_state_dict": student.state_dict(), "config": config, "metrics": best_metrics},
        pt_path,
    )
    print(f"[DINO->Student] Saved best epoch ({best_epoch}/{n_epochs}) to: {pt_path} ({pt_path.stat().st_size / 1024:.1f} KB)")
    onnx_path = export_onnx(student, run_dir / onnx_filename, imgsz=student_img_size)
    best_metrics["best_checkpoint"] = str(pt_path)
    best_metrics["onnx_path"] = str(onnx_path)
    best_metrics["run_dir"] = str(run_dir)

    t_val = evaluate_vit_detector(teacher, val_loader, device)
    s_val = best_metrics
    print(f"\n{'Metric':<12} | {'DINOv2 Teacher':<24} | {'ViT Student':<24} | {'Diff':<12}")
    print("-" * 80)
    for k, label in (("loss", "LOSS"), ("map50", "MAP50"), ("map95", "MAP95")):
        v1, v2 = t_val[k], s_val[k]
        fmt = (lambda v: f"{v:.4f}") if k == "loss" else (lambda v: f"{v:.2%}")
        diff = f"{v2 - v1:+.4f}" if k == "loss" else f"{v2 - v1:+.2%}"
        print(f"{label:<12} | {fmt(v1):<24} | {fmt(v2):<24} | {diff:<12}")
    print(f"{'PARAMS':<12} | {_param_summary(teacher):<24} | {_param_summary(student):<24} |")
    print("-" * 80 + "\n")

    return student, best_metrics


# ==============================================================================
# 4. Evaluation & Side-by-Side Comparison (Classification Models)
# ==============================================================================

def evaluate_model(
    model: Union[nn.Module, Callable[[torch.Tensor], torch.Tensor]],
    dataloader: DataLoader,
    device: torch.device,
    target_class_idx: int = 1,
    loss_fn: Optional[nn.Module] = None,
) -> Dict[str, float]:
    """Evaluate a PyTorch classifier or logits callable on a DataLoader."""
    if isinstance(model, nn.Module):
        model.eval()
    criterion = loss_fn or nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            all_preds.append(outputs.argmax(dim=1).cpu())
            all_targets.append(labels.cpu())

    cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
    cat_targets = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)
    metrics = compute_classification_metrics(cat_preds, cat_targets, target_class_idx)
    n_samples = len(dataloader.dataset)
    metrics["loss"] = total_loss / n_samples if n_samples > 0 else 0.0
    return metrics


def _param_summary(model: Any) -> str:
    if not isinstance(model, nn.Module):
        return "N/A"
    n = sum(p.numel() for p in model.parameters())
    return f"{n:,} (~{n / 1024.0:.0f} KB INT8)"


def compare_models(
    model1: Union[nn.Module, Callable[[torch.Tensor], torch.Tensor]],
    model2: Union[nn.Module, Callable[[torch.Tensor], torch.Tensor]],
    val_loader: DataLoader,
    device: Optional[torch.device] = None,
    target_class_idx: int = 1,
    model1_name: str = "Model 1",
    model2_name: str = "Model 2",
) -> Dict[str, Dict[str, float]]:
    """Compare two classifiers side-by-side on the same validation DataLoader."""
    device = device or get_device()
    if isinstance(model1, nn.Module):
        model1 = model1.to(device)
    if isinstance(model2, nn.Module):
        model2 = model2.to(device)

    res1 = evaluate_model(model1, val_loader, device, target_class_idx)
    res2 = evaluate_model(model2, val_loader, device, target_class_idx)

    print(f"\n{'Metric':<12} | {model1_name:<22} | {model2_name:<22} | {'Diff':<12}")
    print("-" * 76)
    for k in ("loss", "accuracy", "precision", "recall", "iou", "f1"):
        v1, v2 = res1.get(k, 0.0), res2.get(k, 0.0)
        fmt = (lambda v: f"{v:.4f}") if k == "loss" else (lambda v: f"{v:.2%}")
        diff = f"{v2 - v1:+.4f}" if k == "loss" else f"{v2 - v1:+.2%}"
        print(f"{k.upper():<12} | {fmt(v1):<22} | {fmt(v2):<22} | {diff:<12}")
    print(f"{'PARAMS':<12} | {_param_summary(model1):<22} | {_param_summary(model2):<22} |")
    print("-" * 76 + "\n")

    return {model1_name: res1, model2_name: res2}
