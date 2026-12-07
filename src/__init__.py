"""Space_DP: Satellite Vehicle Detection & Knowledge Distillation."""

from src.config import get_project_root, load_config
from src.dataset import (
    ChipDataset,
    XViewTruckDataset,
    XViewVehicleDataset,
    get_xview_vehicle_ids,
    load_local_split,
    load_xview_split,
)
from src.distillation import (
    compare_models,
    distill_dino_to_student,
    distill_yolo_to_mobilenet,
    evaluate_model,
    knowledge_distillation,
)
from src.models import (
    DINOv2Classifier,
    MobileNet,
    TinyViT,
    YOLOv8Detector,
    build_Dinov2_student,
    build_Dinov2_teacher,
    build_model,
)
from src.training import train_mobilenet, train_model, train_vit, train_yolo
from src.utils import (
    compute_balanced_class_weights,
    compute_classification_metrics,
    create_run_dir,
    export_onnx,
    find_latest_checkpoint,
    get_device,
    load_weights,
    plot_training_history,
    save_checkpoint,
    seed_everything,
)

__version__ = "0.3.0"

__all__ = [
    "load_config",
    "get_project_root",
    "ChipDataset",
    "XViewVehicleDataset",
    "XViewTruckDataset",
    "get_xview_vehicle_ids",
    "load_local_split",
    "load_xview_split",
    "MobileNet",
    "YOLOv8Detector",
    "DINOv2Classifier",
    "TinyViT",
    "build_Dinov2_student",
    "build_Dinov2_teacher",
    "build_model",
    "knowledge_distillation",
    "distill_yolo_to_mobilenet",
    "distill_dino_to_student",
    "evaluate_model",
    "compare_models",
    "train_model",
    "train_yolo",
    "train_mobilenet",
    "train_vit",
    "compute_balanced_class_weights",
    "compute_classification_metrics",
    "create_run_dir",
    "export_onnx",
    "find_latest_checkpoint",
    "plot_training_history",
    "save_checkpoint",
    "load_weights",
    "seed_everything",
    "get_device",
]
