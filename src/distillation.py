"""Knowledge Distillation module for Earth Observation models.

Includes:
1. knowledge_distillation: Distillation training loop matching Hinton-style soft targets.
2. distill_model: Simple pipeline driven by config.yaml, saving the distilled student.
3. evaluate_model & compare_models: Side-by-side comparison using declared metrics.
4. ChannelWiseDistillationLoss & LogitDistillationLoss: Feature and logit distillation losses.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import ChipDataset, load_local_split
from src.models import MobileNet
from src.utils import compute_classification_metrics


# ==============================================================================
# 1. Core Distillation Function (User Style)
# ==============================================================================

def knowledge_distillation(
    teacher: nn.Module,
    student: nn.Module,
    train_loader: DataLoader,
    learning_rate: float,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    epochs: int,
    target_class_idx: int,
) -> Dict[str, Any]:
    """Execute knowledge distillation from teacher to student model.

    Args:
        teacher: Trained teacher model (evaluated in eval mode).
        student: Student model to train.
        train_loader: DataLoader for training chips.
        learning_rate: Optimizer learning rate.
        T: Distillation temperature.
        soft_target_loss_weight: Weight for soft targets KL divergence loss.
        ce_loss_weight: Weight for hard label CrossEntropy loss.
        device: Active PyTorch compute device.
        epochs: Number of training epochs.
        target_class_idx: Integer index of target vehicle class.

    Returns:
        Dict[str, Any]: Metrics computed over the final epoch.
    """
    ce_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate)

    teacher = teacher.to(device)
    student = student.to(device)
    teacher.eval()   # Teacher set to evaluation mode (frozen)
    student.train()  # Student set to train mode

    metrics: Dict[str, Any] = {}

    for epoch in range(epochs):
        running_loss = 0.0
        total_loss = 0.0
        all_preds, all_targets = [], []

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            # Forward pass with teacher (no gradients)
            with torch.no_grad():
                teacher_logits = teacher(inputs)

            student_logits = student(inputs)

            # Soft targets distillation loss (Hinton et al.)
            soft_targets = F.softmax(teacher_logits / T, dim=-1)
            soft_prob = F.log_softmax(student_logits / T, dim=-1)
            soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size(0) * (T ** 2)

            # True label loss
            label_loss = ce_loss(student_logits, labels)

            # Weighted sum of losses
            loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            total_loss += loss.item() * labels.size(0)

            # Accumulate predictions for epoch metrics
            preds = student_logits.argmax(dim=1)
            all_preds.append(preds.detach().cpu())
            all_targets.append(labels.detach().cpu())

        cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
        cat_targets = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)
        metrics = compute_classification_metrics(cat_preds, cat_targets, target_class_idx)
        epoch_loss = running_loss / len(train_loader) if len(train_loader) > 0 else 0.0
        metrics["loss"] = epoch_loss

        print(
            f"Epoch {epoch+1:02d}/{epochs:02d} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Acc: {metrics['accuracy']:.2%} | "
            f"Prec: {metrics['precision']:.2%} | "
            f"Rec: {metrics['recall']:.2%} | "
            f"IoU: {metrics['iou']:.2%} | "
            f"F1: {metrics['f1']:.2%}"
        )

    return metrics


# ==============================================================================
# 2. Simple Distill Model Pipeline
# ==============================================================================

def distill_model(
    config: Dict[str, Any],
    teacher: Optional[nn.Module] = None,
    student: Optional[nn.Module] = None,
    train_loader: Optional[DataLoader] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Execute knowledge distillation driven by YAML config and save the distilled student.

    Args:
        config: Full configuration dictionary from load_config().
        teacher: Optional pre-instantiated teacher model.
        student: Optional pre-instantiated student model.
        train_loader: Optional DataLoader override.

    Returns:
        Tuple[nn.Module, Dict[str, Any]]: (trained_student_model, final_metrics).
    """
    # 1. Device and hyperparameters
    dev_str = config.get("system", {}).get("device", "cuda")
    device = torch.device(dev_str if torch.cuda.is_available() and dev_str == "cuda" else "cpu")

    dist_cfg = config.get("distillation", {})
    train_cfg = config.get("training", {})
    ds_cfg = config.get("dataset", {})
    paths_cfg = config.get("paths", {})

    epochs = int(dist_cfg.get("epochs", train_cfg.get("epochs", 30)))
    lr = float(dist_cfg.get("learning_rate", train_cfg.get("learning_rate", 1e-3)))
    t_temp = float(dist_cfg.get("temperature", 4.0))
    soft_weight = float(dist_cfg.get("soft_target_loss_weight", 0.5))
    ce_weight = float(dist_cfg.get("ce_loss_weight", 0.5))

    classes = ds_cfg.get("classes", [])
    target_class = ds_cfg.get("class_selected", "large-vehicle")
    target_idx = classes.index(target_class) if target_class in classes else 6
    num_classes = int(ds_cfg.get("num_classes", len(classes) if classes else 16))

    # 2. Setup Student
    mb_cfg = config.get("model", {}).get("mobilenet", {})
    in_channels = int(mb_cfg.get("in_channels", ds_cfg.get("in_channels", 3)))
    dropout = float(mb_cfg.get("dropout", 0.3))
    root = Path(config.get("_project_root", "."))

    if student is None:
        student = MobileNet(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
        student_weights = dist_cfg.get("student", {}).get("weights")
        if student_weights:
            s_path = Path(student_weights)
            if not s_path.is_absolute():
                s_path = root / s_path
            if s_path.is_file():
                state = torch.load(s_path, map_location=device, weights_only=True)
                student.load_state_dict(state.get("model_state_dict", state))
                print(f"[Distill] Poids initiaux du Student chargés depuis: {s_path}")
    student = student.to(device)

    # 3. Setup Teacher
    if teacher is None:
        teacher = MobileNet(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
        teacher_weights = dist_cfg.get("teacher", {}).get("weights") or "checkpoints/best.pt"
        teacher_path = Path(teacher_weights)
        if not teacher_path.is_absolute():
            teacher_path = root / teacher_path
        if teacher_path.is_file():
            state = torch.load(teacher_path, map_location=device, weights_only=True)
            teacher.load_state_dict(state.get("model_state_dict", state))
            print(f"[Distill] Poids du Teacher chargés depuis: {teacher_path}")
        else:
            print(f"[Distill] Aucun checkpoint teacher trouvé ({teacher_path}), utilisation de MobileNet initialisé.")
    teacher = teacher.to(device)

    # 4. DataLoader
    if train_loader is None:
        dataset_root = paths_cfg.get("dataset_root", "DATASET_MIDTERM")
        train_split = paths_cfg.get("splits", {}).get("train", {})
        seq_name = train_split.get("sequence_name", "training")
        img_type = train_split.get("img_type", "Chips")
        lbl_type = train_split.get("label_type", "Chips_label_")
        x_train, y_train = load_local_split(dataset_root, sequence_name=seq_name, type_img=img_type, type_label=lbl_type)
        train_dataset = ChipDataset(x_train, y_train, config=config)
        dl_cfg = train_cfg.get("dataloader", {})
        batch_size = int(train_cfg.get("batch_size", 16))
        num_workers = int(dl_cfg.get("num_workers", 2))
        pin_memory = bool(dl_cfg.get("pin_memory", True))
        shuffle_train = bool(dl_cfg.get("shuffle_train", True))
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    print(f"[Distill] Démarrage distillation ({epochs} epochs, T={t_temp}, lr={lr})...")

    # 5. Execute distillation
    metrics = knowledge_distillation(
        teacher=teacher,
        student=student,
        train_loader=train_loader,
        learning_rate=lr,
        T=t_temp,
        soft_target_loss_weight=soft_weight,
        ce_loss_weight=ce_weight,
        device=device,
        epochs=epochs,
        target_class_idx=target_idx,
    )

    # 6. Save distilled student checkpoint
    checkpoints_dir = Path(paths_cfg.get("checkpoints_dir", "checkpoints"))
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    save_filename = str(dist_cfg.get("save_filename", "student_distilled.pt"))
    save_path = checkpoints_dir / save_filename
    torch.save({
        "model_state_dict": student.state_dict(),
        "config": config,
        "metrics": metrics,
    }, save_path)
    print(f"[Distill] Student distillé enregistré avec succès dans: {save_path}")

    return student, metrics


# ==============================================================================
# 3. Model Comparison Tool 
# ==============================================================================

def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    target_class_idx: int = 6,
) -> Dict[str, float]:
    """Evaluate a single model on a dataloader using all declared metrics.

    Args:
        model: PyTorch model.
        dataloader: Evaluation DataLoader.
        device: Compute device.
        target_class_idx: Target vehicle class index.

    Returns:
        Dict[str, float]: Metrics dictionary with loss, accuracy, precision, recall, iou, f1.
    """
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            all_preds.append(outputs.argmax(dim=1).cpu())
            all_targets.append(labels.cpu())

    cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
    cat_targets = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)

    metrics = compute_classification_metrics(cat_preds, cat_targets, target_class_idx)
    n_samples = len(dataloader.dataset)
    metrics["loss"] = total_loss / n_samples if n_samples > 0 else 0.0
    return metrics


def compare_models(
    model1: nn.Module,
    model2: nn.Module,
    val_loader: DataLoader,
    device: Optional[torch.device] = None,
    target_class_idx: Optional[int] = None,
    config: Optional[Dict[str, Any]] = None,
    model1_name: str = "Teacher",
    model2_name: str = "Student Distillé",
) -> Dict[str, Dict[str, float]]:
    """Compare two models side-by-side according to the declared metrics.

    Args:
        model1: First model (e.g. Teacher or Baseline Student).
        model2: Second model (e.g. Distilled Student).
        val_loader: DataLoader for validation/test chips.
        device: Optional device override.
        target_class_idx: Integer index of target vehicle class.
        config: Optional configuration dictionary to extract target_class_idx.
        model1_name: Display label for first model.
        model2_name: Display label for second model.

    Returns:
        Dict[str, Dict[str, float]]: Dictionary with metrics for both models.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if target_class_idx is None:
        if config is not None:
            ds_cfg = config.get("dataset", {})
            classes = ds_cfg.get("classes", [])
            target_class = ds_cfg.get("class_selected", "large-vehicle")
            target_class_idx = classes.index(target_class) if target_class in classes else 6
        else:
            target_class_idx = 6

    model1 = model1.to(device)
    model2 = model2.to(device)

    print("\n" + "=" * 75)
    print(f"       COMPARAISON : {model1_name} vs {model2_name}")
    print("=" * 75)

    res1 = evaluate_model(model1, val_loader, device, target_class_idx)
    res2 = evaluate_model(model2, val_loader, device, target_class_idx)

    print(f"{'Métrique':<15} | {model1_name:<20} | {model2_name:<20} | {'Diff (M2 - M1)':<15}")
    print("-" * 75)

    for k in ["loss", "accuracy", "precision", "recall", "iou", "f1"]:
        v1 = res1.get(k, 0.0)
        v2 = res2.get(k, 0.0)
        diff = v2 - v1

        if k == "loss":
            fmt1, fmt2 = f"{v1:.4f}", f"{v2:.4f}"
            fmt_d = f"{diff:+.4f}"
        else:
            fmt1, fmt2 = f"{v1:.2%}", f"{v2:.2%}"
            fmt_d = f"{diff:+.2%}"

        print(f"{k.upper():<15} | {fmt1:<20} | {fmt2:<20} | {fmt_d:<15}")

    print("=" * 75 + "\n")

    return {
        model1_name: res1,
        model2_name: res2,
    }


# ==============================================================================
# 4. Feature & Channel-Wise Distillation Losses (CWD)
# ==============================================================================

class ChannelWiseDistillationLoss(nn.Module):
    """Channel-Wise Distillation (CWD) loss for dense visual feature maps."""

    def __init__(self, temperature: float = 4.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        if student_feat.shape[2:] != teacher_feat.shape[2:]:
            student_feat = F.interpolate(
                student_feat,
                size=teacher_feat.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        n, c, h, w = student_feat.shape
        s_flat = student_feat.view(n * c, -1) / self.temperature
        t_flat = teacher_feat.view(n * c, -1) / self.temperature

        s_prob = F.log_softmax(s_flat, dim=1)
        t_prob = F.softmax(t_flat, dim=1)

        loss = F.kl_div(s_prob, t_prob, reduction="batchmean") * (self.temperature ** 2)
        return loss / (n * c)


class LogitDistillationLoss(nn.Module):
    """Hinton-style logit distillation using Kullback-Leibler divergence."""

    def __init__(self, temperature: float = 4.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        s_log_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        t_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        return F.kl_div(s_log_soft, t_soft, reduction="batchmean") * (self.temperature ** 2)


class CombinedDistillationLoss(nn.Module):
    """Combines CrossEntropy task loss with CWD and Logit distillation losses."""

    def __init__(
        self,
        task_loss_fn: nn.Module,
        temperature: float = 4.0,
        alpha: float = 0.5,
        cwd_weight: float = 1.0,
        logit_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.task_loss_fn = task_loss_fn
        self.alpha = alpha
        self.cwd_weight = cwd_weight
        self.logit_weight = logit_weight
        self.cwd_loss_fn = ChannelWiseDistillationLoss(temperature=temperature)
        self.logit_loss_fn = LogitDistillationLoss(temperature=temperature)

    def forward(
        self,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        student_features: Optional[torch.Tensor] = None,
        teacher_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        task_loss = self.task_loss_fn(student_logits, targets)
        loss_dict = {"task_loss": task_loss.item()}
        dist_loss = torch.tensor(0.0, device=student_logits.device)

        if teacher_logits is not None:
            l_logit = self.logit_loss_fn(student_logits, teacher_logits)
            dist_loss = dist_loss + self.logit_weight * l_logit
            loss_dict["logit_dist_loss"] = l_logit.item()

        if student_features is not None and teacher_features is not None:
            l_cwd = self.cwd_loss_fn(student_features, teacher_features)
            dist_loss = dist_loss + self.cwd_weight * l_cwd
            loss_dict["cwd_loss"] = l_cwd.item()

        total_loss = (1.0 - self.alpha) * task_loss + self.alpha * dist_loss
        loss_dict["total_loss"] = total_loss.item()
        return total_loss, loss_dict
