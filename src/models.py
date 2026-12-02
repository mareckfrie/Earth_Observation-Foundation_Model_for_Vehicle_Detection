"""Model architectures and factories for Space_DP.

Includes:
1. MobileNet: Lightweight CNN baseline for edge/Jetson deployment.
2. YOLOv8Detector: Ultralytics YOLOv8 wrapper specialized for vehicle and
   large-vehicle object detection.
3. Model factory (build_model) parameterized by config.yaml.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import timm


# ==============================================================================
# 1. MobileNet Baseline CNN
# ==============================================================================

class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution block (Depthwise + Pointwise)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            # 1. Depthwise conv (spatial filtering per channel)
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            # 2. Pointwise conv (1x1 projection across channels)
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileNet(nn.Module):
    """MobileNet CNN for Earth Observation chip classification / detection.

    Designed for low-latency inference on NVIDIA Jetson edge accelerators.
    """

    def __init__(self, num_classes: int = 16, in_channels: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.layer1 = DepthwiseSeparableConv(32, 64, stride=1)
        self.layer2 = DepthwiseSeparableConv(64, 128, stride=2)
        self.layer3 = DepthwiseSeparableConv(128, 128, stride=1)
        self.layer4 = DepthwiseSeparableConv(128, 256, stride=2)
        self.layer5 = DepthwiseSeparableConv(256, 256, stride=1)
        self.layer6 = DepthwiseSeparableConv(256, 512, stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning both final pooled features and intermediate feature map.

        Useful for Channel-Wise Distillation (CWD).
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        feat_map = self.layer6(x)
        pooled = self.pool(feat_map)
        return pooled, feat_map

    def forward(self, x: torch.Tensor, return_features: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        pooled, feat_map = self.forward_features(x)
        logits = self.head(pooled)
        if return_features:
            return logits, feat_map
        return logits


# ==============================================================================
# 2. YOLOv8 Vehicle & Large-Vehicle Detector
# ==============================================================================

class YOLOv8Detector:
    """Ultralytics YOLOv8 wrapper for vehicle and large-vehicle detection.

    Provides a clean, unified API for training, validation, inference,
    and TensorRT/ONNX export for NVIDIA Jetson deployment.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        task: str = "detect",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_classes: Optional[List[str]] = None,
    ) -> None:
        """Initialize the YOLOv8 Detector.

        Args:
            model_name: Base weights ('yolov8n.pt', 'yolov8s.pt') or YAML config.
            task: Task type ('detect').
            conf_threshold: Default confidence threshold for detection.
            iou_threshold: Default NMS IoU threshold.
            target_classes: Filter class names (e.g., ['large-vehicle', 'small-vehicle']).
        """
        from ultralytics import YOLO

        self.model_name = model_name
        self.task = task
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or ["large-vehicle", "small-vehicle"]

        self.model = YOLO(model_name, task=task)

    def train(
        self,
        data_yaml: Union[str, Path],
        epochs: int = 50,
        imgsz: int = 512,
        batch: int = 16,
        device: str = "0",
        project: str = "outputs/yolo",
        name: str = "yolov8_vehicle_experiment",
        **kwargs: Any,
    ) -> Any:
        """Train the YOLOv8 model on a prepared dataset.

        Args:
            data_yaml: Path to data.yaml containing train/val paths and class names.
            epochs: Total training epochs.
            imgsz: Input image dimensions.
            batch: Batch size.
            device: CUDA device index or 'cpu'.
            project: Directory to save run results.
            name: Subdirectory name for the experiment.
            **kwargs: Extra arguments passed to ultralytics.YOLO.train.

        Returns:
            Any: Ultralytics training results summary.
        """
        results = self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=project,
            name=name,
            **kwargs,
        )
        return results

    def predict(
        self,
        source: Any,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: int = 512,
        save: bool = False,
        **kwargs: Any,
    ) -> List[Any]:
        """Run object detection on an image, numpy array, or directory.

        Args:
            source: Image path, numpy array, PIL Image, or directory.
            conf: Confidence threshold override.
            iou: NMS IoU threshold override.
            imgsz: Input resolution.
            save: Whether to save annotated prediction images.
            **kwargs: Additional prediction parameters.

        Returns:
            List[ultralytics.engine.results.Results]: Detection results.
        """
        return self.model.predict(
            source=source,
            conf=conf or self.conf_threshold,
            iou=iou or self.iou_threshold,
            imgsz=imgsz,
            save=save,
            **kwargs,
        )

    def validate(self, data_yaml: Union[str, Path], imgsz: int = 512) -> Any:
        """Run validation on the dataset to compute mAP50, mAP50-95.

        Args:
            data_yaml: Path to data.yaml.
            imgsz: Input image resolution.

        Returns:
            Any: Validation metrics object.
        """
        return self.model.val(data=str(data_yaml), imgsz=imgsz)

    def export(self, format: str = "onnx", **kwargs: Any) -> str:
        """Export the model for production / Jetson deployment.

        Args:
            format: Target export format ('onnx', 'engine', 'torchscript').
            **kwargs: Additional export arguments (e.g. half=True, dynamic=True).

        Returns:
            str: Path to the exported model file.
        """
        return str(self.model.export(format=format, **kwargs))


# ==============================================================================
# 3. Model Factory
# ==============================================================================

def build_model(config: Dict[str, Any], device: Optional[torch.device] = None) -> Union[nn.Module, YOLOv8Detector]:
    """Factory function to instantiate models from configuration parameters.

    Args:
        config: Full project configuration dictionary.
        device: Device to place PyTorch modules on.

    Returns:
        Union[nn.Module, YOLOv8Detector]: Built model instance.
    """
    model_cfg = config.get("model", {})
    model_type = model_cfg.get("type", "mobilenet").lower()

    if model_type == "mobilenet":
        mb_cfg = model_cfg.get("mobilenet", {})
        num_classes = mb_cfg.get("num_classes", config.get("dataset", {}).get("num_classes", 16))
        in_channels = mb_cfg.get("in_channels", 3)
        dropout = mb_cfg.get("dropout", 0.3)

        model = MobileNet(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
        if device:
            model = model.to(device)
        return model

    if model_type in ("yolov8", "yolo"):
        yolo_cfg = model_cfg.get("yolov8", {})
        model_name = yolo_cfg.get("model_name", "yolov8n.pt")
        conf = yolo_cfg.get("conf_threshold", 0.25)
        iou = yolo_cfg.get("iou_threshold", 0.45)
        target_classes = yolo_cfg.get("target_classes", ["large-vehicle", "small-vehicle"])

        return YOLOv8Detector(
            model_name=model_name,
            conf_threshold=conf,
            iou_threshold=iou,
            target_classes=target_classes,
        )

    if model_type == "ViT_teacher":
        VT_cfg = model_cfg.get("ViT_Teacher",{})
        # Build a VIT class
    if model_type == "ViT_Student":
        VS_cfg = model_cfg.get("ViT_Student", {})

    raise ValueError(f"Unknown model type in config: {model_type}")


# ==============================================================================
# 3. Build DINO
# ==============================================================================

def build_Dino(config:Dict[str,Any],device: Optional[torch.device] = None):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Get Dino configuration
    dino_config = config.get("model", {}.get("Dino",{}))
    weight_path = dino_config.get("path_dino","chekpoint0029_4scale_swin")

    # Load architecture
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=False)

    # Load weights
    ckpt = torch.laod(weight_path)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt

    # Backbone
    backbone = timm.create_model(
    "swin_large_patch4_window12_384",  # à ajuster selon ton checkpoint
    pretrained=False,
    features_only=True,

    
)
