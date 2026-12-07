"""Knowledge distillation pipelines (YOLO->MobileNet and DINOv2->ViT Student) on Kaggle xView @ 640x640."""

import copy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import load_config
from src.dataset import XViewVehicleDataset, load_xview_split
from src.models import YOLOv8Detector, build_model
from src.utils import (
    compute_balanced_class_weights,
    compute_classification_metrics,
    create_run_dir,
    export_onnx,
    find_latest_checkpoint,
    get_device,
    load_weights,
    seed_everything,
)


def _resolve_teacher_path(path_or_auto: Optional[str], root: Path, checkpoints_dir: Path, pattern: str) -> Optional[Path]:
    if not path_or_auto or str(path_or_auto).lower() == "auto":
        return find_latest_checkpoint(checkpoints_dir, pattern)
    p = Path(path_or_auto)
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
        XViewVehicleDataset(train_paths, train_labels, img_size=img_size),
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
# 1. Core Knowledge Distillation Loop (Saves New Run + Exports Best Epoch to ONNX)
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
    """Train a student model via KL soft-logit distillation + balanced CE, saving best.pt & ONNX."""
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
                f"Val Loss: {vm['loss']:.4f} Acc: {vm['accuracy']:.2%} F1: {vm['f1']:.2%} IoU: {vm['iou']:.2%}"
            )
            current_metrics = vm
        else:
            score = (tm["f1"], -tm["loss"])
            print(f"[{tag}] Epoch {epoch:02d}/{epochs:02d} | Loss: {tm['loss']:.4f} Acc: {tm['accuracy']:.2%} F1: {tm['f1']:.2%}")
            current_metrics = tm

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(student.state_dict())
            best_metrics = current_metrics

    # Restore exact best epoch weights before saving & ONNX export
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


# ==============================================================================
# 2. Pipeline 1: YOLOv8 Teacher -> MobileNet Student (Kaggle xView @ 640x640)
# ==============================================================================

def distill_yolo_to_mobilenet(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    max_samples: Optional[int] = None,
    epochs: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Distill a trained YOLOv8 vehicle detector into a MobileNet CNN and export best epoch to ONNX."""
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
    n_epochs = int(epochs if epochs is not None else dcfg.get("epochs", 15))
    run_name = str(dcfg.get("run_name", "cnn_from_yolov8"))
    onnx_filename = str(dcfg.get("onnx_filename", "student_best.onnx"))

    run_dir = create_run_dir(save_dir or checkpoints_dir, run_name)
    print(f"[YOLO->MobileNet] Run directory: {run_dir}")
    print(f"[YOLO->MobileNet] Loading YOLOv8 teacher from: {teacher_weights} (imgsz={yolo_imgsz})")

    teacher = YOLOv8Detector(model_name=str(teacher_weights))
    student = build_model(config, device=device, model_type="mobilenet")

    train_loader, val_loader, train_labels = _make_xview_distill_loaders(
        config,
        data_config,
        img_size=student_img_size,
        batch_size=batch_size,
        num_workers=int(dcfg.get("num_workers", 2)),
        max_samples=max_samples,
    )
    class_weights = compute_balanced_class_weights(train_labels, device, override=dcfg.get("class_weight", "auto"))
    print(
        f"[YOLO->MobileNet] Student params={sum(p.numel() for p in student.parameters()):,} | "
        f"loss_weights=[bg={class_weights[0]:.3f}, vehicle={class_weights[1]:.3f}]"
    )

    teacher_logits_fn = lambda x: teacher.predict_vehicle_logits(x, imgsz=yolo_imgsz)

    student, metrics = knowledge_distillation(
        teacher_logits_fn=teacher_logits_fn,
        student=student,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=float(dcfg.get("learning_rate", 1e-3)),
        T=float(dcfg.get("temperature", 4.0)),
        soft_target_loss_weight=float(dcfg.get("soft_target_loss_weight", 0.5)),
        ce_loss_weight=float(dcfg.get("ce_loss_weight", 0.5)),
        class_weights=class_weights,
        device=device,
        epochs=n_epochs,
        target_class_idx=1,
        run_dir=run_dir,
        img_size=student_img_size,
        onnx_filename=onnx_filename,
        config=config,
        tag="YOLO->MobileNet",
    )

    compare_models(
        model1=teacher_logits_fn,
        model2=student,
        val_loader=val_loader,
        device=device,
        target_class_idx=1,
        model1_name="YOLOv8 Teacher",
        model2_name="MobileNet Student",
    )
    return student, metrics


# ==============================================================================
# 3. Pipeline 2: DINOv2 Teacher -> ViT Student (Kaggle xView @ 640x640)
# ==============================================================================

def distill_dino_to_student(
    config: Dict[str, Any],
    data_config: Optional[Dict[str, Any]] = None,
    max_samples: Optional[int] = None,
    epochs: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Distill a DINOv2 teacher into a compact ViT student and export best epoch to ONNX."""
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))
    root = Path(config.get("_project_root", "."))
    checkpoints_dir = Path(config.get("paths", {}).get("checkpoints_dir", "checkpoints"))
    default_img_size = int(config.get("xview", {}).get("img_size", 640))

    dcfg = config.get("distillation", {}).get("dino_to_student", {})
    student_img_size = int(dcfg.get("student_img_size", default_img_size))
    batch_size = int(dcfg.get("batch_size", 8))
    n_epochs = int(epochs if epochs is not None else dcfg.get("epochs", 15))
    run_name = str(dcfg.get("run_name", "vit_from_foundation"))
    onnx_filename = str(dcfg.get("onnx_filename", "student_best.onnx"))

    run_dir = create_run_dir(save_dir or checkpoints_dir, run_name)
    print(f"[DINO->Student] Run directory: {run_dir}")

    teacher = build_model(config, device=device, model_type="vit_teacher")
    teacher_weights = _resolve_teacher_path(
        dcfg.get("teacher_weights", "auto"),
        root,
        checkpoints_dir,
        pattern="vit_teacher_xview*/best.pt",
    )
    if teacher_weights and teacher_weights.is_file():
        teacher = load_weights(teacher, teacher_weights, device=device)
        print(f"[DINO->Student] Loaded fine-tuned DINOv2 teacher from: {teacher_weights}")
    else:
        print(
            "[DINO->Student] WARNING: No fine-tuned DINOv2 checkpoint found under checkpoints/vit_teacher_xview*/best.pt. "
            "Run `python scripts/train.py --model vit_teacher` first for an adapted teacher head."
        )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = build_model(config, device=device, model_type="vit_student")

    train_loader, val_loader, train_labels = _make_xview_distill_loaders(
        config,
        data_config,
        img_size=student_img_size,
        batch_size=batch_size,
        num_workers=int(dcfg.get("num_workers", 2)),
        max_samples=max_samples,
    )
    class_weights = compute_balanced_class_weights(train_labels, device, override=dcfg.get("class_weight", "auto"))
    print(
        f"[DINO->Student] Student params={sum(p.numel() for p in student.parameters()):,} | "
        f"loss_weights=[bg={class_weights[0]:.3f}, vehicle={class_weights[1]:.3f}]"
    )

    student, metrics = knowledge_distillation(
        teacher_logits_fn=teacher,
        student=student,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=float(dcfg.get("learning_rate", 1e-3)),
        T=float(dcfg.get("temperature", 4.0)),
        soft_target_loss_weight=float(dcfg.get("soft_target_loss_weight", 0.5)),
        ce_loss_weight=float(dcfg.get("ce_loss_weight", 0.5)),
        class_weights=class_weights,
        device=device,
        epochs=n_epochs,
        target_class_idx=1,
        run_dir=run_dir,
        img_size=student_img_size,
        onnx_filename=onnx_filename,
        config=config,
        tag="DINO->Student",
    )

    compare_models(
        model1=teacher,
        model2=student,
        val_loader=val_loader,
        device=device,
        target_class_idx=1,
        model1_name="DINOv2 Teacher",
        model2_name="ViT Student",
    )
    return student, metrics


# ==============================================================================
# 4. Evaluation & Side-by-Side Comparison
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
    """Compare two models side-by-side on the same validation DataLoader."""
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
