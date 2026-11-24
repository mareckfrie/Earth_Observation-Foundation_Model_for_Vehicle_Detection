"""Space_DP: Earth Observation Vehicle Detection & Distillation Package."""

from src.config import get_project_root, load_config
from src.dataset import (
    ChipDataset,
    dota_to_yolo_bbox,
    export_chips_to_yolo_format,
    load_local_split,
)
from src.distillation import (
    ChannelWiseDistillationLoss,
    CombinedDistillationLoss,
    LogitDistillationLoss,
    compare_models,
    distill_model,
    evaluate_model,
    knowledge_distillation,
)
from src.models import MobileNet, YOLOv8Detector, build_model
from src.training import train_model, train_yolo
from src.utils import (
    compute_classification_metrics,
    get_device,
    plot_training_history,
    save_checkpoint,
    seed_everything,
)

__version__ = "0.1.0"

__all__ = [
    "load_config",
    "get_project_root",
    "ChipDataset",
    "load_local_split",
    "dota_to_yolo_bbox",
    "export_chips_to_yolo_format",
    "MobileNet",
    "YOLOv8Detector",
    "build_model",
    "ChannelWiseDistillationLoss",
    "LogitDistillationLoss",
    "CombinedDistillationLoss",
    "knowledge_distillation",
    "distill_model",
    "evaluate_model",
    "compare_models",
    "train_model",
    "train_yolo",
    "compute_classification_metrics",
    "plot_training_history",
    "save_checkpoint",
    "seed_everything",
    "get_device",
]
