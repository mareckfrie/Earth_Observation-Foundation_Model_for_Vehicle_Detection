"""Knowledge distillation & comparison CLI entry point for Space_DP.

Usage:
    python scripts/distill.py --config config/config.yaml
"""

import argparse
from pathlib import Path
import sys

from torch.utils.data import DataLoader

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.dataset import ChipDataset, load_local_split
from src.distillation import compare_models, distill_model
from src.models import MobileNet
from src.utils import get_device, load_weights, seed_everything


def _resolve_optional_path(path_str: str | None, project_root: Path) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Space_DP Model Distillation Script")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.get("system", {}).get("seed", 42)))
    device = get_device(config.get("system", {}).get("device", "cuda"))
    project_root = Path(config.get("_project_root", REPO_ROOT))

    paths_cfg = config.get("paths", {})
    splits_cfg = paths_cfg.get("splits", {})
    ds_cfg = config.get("dataset", {})
    train_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})
    dl_cfg = train_cfg.get("dataloader", {})
    mb_cfg = config.get("model", {}).get("mobilenet", {})
    dist_cfg = config.get("distillation", {})

    # 1. DataLoaders driven by config
    dataset_root = paths_cfg.get("dataset_root", "DATASET_MIDTERM")
    train_split = splits_cfg.get("train", {})
    val_split = splits_cfg.get("val", {})

    x_train, y_train = load_local_split(
        dataset_root,
        sequence_name=train_split.get("sequence_name", "training"),
        type_img=train_split.get("img_type", "Chips"),
        type_label=train_split.get("label_type", "Chips_label_"),
    )
    x_val, y_val = load_local_split(
        dataset_root,
        sequence_name=val_split.get("sequence_name", "validation"),
        type_img=val_split.get("img_type", "Chips"),
        type_label=val_split.get("label_type", "Chips_label_"),
    )

    num_workers = int(dl_cfg.get("num_workers", 2))
    pin_memory = bool(dl_cfg.get("pin_memory", True))

    train_dataset = ChipDataset(x_train, y_train, config=config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg.get("batch_size", 16)),
        shuffle=bool(dl_cfg.get("shuffle_train", True)),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_dataset = ChipDataset(x_val, y_val, config=config) if len(x_val) > 0 else None
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=int(eval_cfg.get("batch_size", train_cfg.get("batch_size", 16))),
            shuffle=bool(dl_cfg.get("shuffle_val", False)),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        if val_dataset is not None
        else None
    )

    # 2. Teacher & Student instantiated from config
    num_classes = int(mb_cfg.get("num_classes", ds_cfg.get("num_classes", 16)))
    in_channels = int(mb_cfg.get("in_channels", ds_cfg.get("in_channels", 3)))
    dropout = float(mb_cfg.get("dropout", 0.3))

    teacher_cfg = dist_cfg.get("teacher", {})
    student_cfg = dist_cfg.get("student", {})

    teacher = MobileNet(num_classes=num_classes, in_channels=in_channels, dropout=dropout).to(device)
    teacher_weights = _resolve_optional_path(teacher_cfg.get("weights"), project_root)
    if teacher_weights and teacher_weights.is_file():
        teacher = load_weights(teacher, teacher_weights, device=device)
        print(f"[Distill CLI] Teacher chargé depuis: {teacher_weights}")
    else:
        print(f"[Distill CLI] Aucun poids Teacher trouvé ({teacher_weights}), utilisation du modèle initialisé.")

    student = MobileNet(num_classes=num_classes, in_channels=in_channels, dropout=dropout).to(device)
    student_weights = _resolve_optional_path(student_cfg.get("weights"), project_root)
    if student_weights and student_weights.is_file():
        student = load_weights(student, student_weights, device=device)
        print(f"[Distill CLI] Student initial chargé depuis: {student_weights}")

    # 3. Distillation training & save
    student_distilled, _ = distill_model(
        config=config,
        teacher=teacher,
        student=student,
        train_loader=train_loader,
    )

    # 4. Side-by-side comparison on validation split (fallback to train_loader if empty)
    eval_loader = val_loader if val_loader is not None else train_loader
    compare_models(
        model1=teacher,
        model2=student_distilled,
        val_loader=eval_loader,
        device=device,
        config=config,
        model1_name=str(teacher_cfg.get("name", "Teacher")),
        model2_name=str(student_cfg.get("name", "Student Distillé")),
    )


if __name__ == "__main__":
    main()
