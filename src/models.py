"""Model architectures and factory for Space_DP (MobileNet, YOLOv8, DINOv2, TinyViT)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. MobileNet (CNN Student / Baseline)
# ==============================================================================

class DepthwiseSeparableConv(nn.Module):
    """Depthwise + pointwise convolution block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileNet(nn.Module):
    """Lightweight MobileNet CNN for binary truck or chip classification."""

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 3,
        dropout: float = 0.3,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        c = lambda ch: max(8, int(round(ch * width_mult)))

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c(32), kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c(32)),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(c(32), c(64), stride=1),
            DepthwiseSeparableConv(c(64), c(128), stride=2),
            DepthwiseSeparableConv(c(128), c(128), stride=1),
            DepthwiseSeparableConv(c(128), c(256), stride=2),
            DepthwiseSeparableConv(c(256), c(256), stride=1),
            DepthwiseSeparableConv(c(256), c(512), stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c(512), num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# ==============================================================================
# 2. YOLOv8 (Teacher Track A)
# ==============================================================================

class YOLOv8Detector:
    """Thin Ultralytics YOLOv8 wrapper with GPU teacher-logit extraction."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        task: str = "detect",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_classes: Optional[List[str]] = None,
    ) -> None:
        from ultralytics import YOLO

        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or ["vehicle"]
        self.model = YOLO(model_name, task=task)
        self._raw_device: Optional[torch.device] = None

    def train(self, data_yaml: Union[str, Path], **kwargs: Any) -> Any:
        return self.model.train(data=str(data_yaml), **kwargs)

    def predict(self, source: Any, conf: Optional[float] = None, iou: Optional[float] = None, **kwargs: Any) -> List[Any]:
        return self.model.predict(source=source, conf=conf or self.conf_threshold, iou=iou or self.iou_threshold, **kwargs)

    def validate(self, data_yaml: Union[str, Path], imgsz: int = 640) -> Any:
        return self.model.val(data=str(data_yaml), imgsz=imgsz)

    @torch.no_grad()
    def predict_vehicle_logits(self, images: torch.Tensor, imgsz: int = 640) -> torch.Tensor:
        """Convert max YOLOv8 vehicle detection confidence per image into 2-class logits (B, 2)."""
        raw = self.model.model
        if self._raw_device != images.device:
            raw.to(images.device).eval()
            for p in raw.parameters():
                p.requires_grad = False
            self._raw_device = images.device

        x = images
        if x.shape[-2:] != (imgsz, imgsz):
            x = F.interpolate(x, size=(imgsz, imgsz), mode="bilinear", align_corners=False)

        out = raw(x)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        # pred shape: (B, 4 + nc, N_anchors); channels 4: are sigmoid class probabilities
        p_vehicle = pred[:, 4:, :].amax(dim=(1, 2)).clamp(1e-5, 1.0 - 1e-5)
        thresh = torch.tensor(self.conf_threshold, device=p_vehicle.device, dtype=p_vehicle.dtype).clamp(1e-5, 1.0 - 1e-5)
        z = (torch.logit(p_vehicle) - torch.logit(thresh)).clamp(-6.0, 6.0)
        return torch.stack([-0.5 * z, 0.5 * z], dim=-1)

    predict_truck_logits = predict_vehicle_logits


# ==============================================================================
# 3. DINOv2 Teacher & Compact ViT Student (Track B)
# ==============================================================================

class DINOv2Classifier(nn.Module):
    """DINOv2 backbone with built-in ImageNet normalization and linear classification head."""

    def __init__(
        self,
        backbone_name: str = "dinov2_vitb14_reg",
        num_classes: int = 2,
        img_size: int = 640,
        freeze_backbone: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.patch_size = 14
        self.freeze_backbone = freeze_backbone

        self.backbone = torch.hub.load("facebookresearch/dinov2", backbone_name)
        embed_dim = int(getattr(self.backbone, "embed_dim", 768))

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> "DINOv2Classifier":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std

        # Pad right/bottom to next multiple of patch_size=14 (e.g. 640 -> 644) without distorting pixels
        h, w = x.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        if self.freeze_backbone:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=x.is_cuda):
                feats = self.backbone(x)
            feats = feats.float()
        else:
            feats = self.backbone(x)
        return self.head(feats)


class TinyViT(nn.Module):
    """Minimal, edge-friendly Vision Transformer classifier."""

    def __init__(
        self,
        num_classes: int = 2,
        img_size: int = 640,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 64,
        depth: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        tokens = self.encoder(tokens)
        return self.head(self.norm(tokens[:, 0]))


def build_Dinov2_teacher(num_classes: int = 2, img_size: int = 640, freeze_backbone: bool = True) -> nn.Module:
    return DINOv2Classifier(
        backbone_name="dinov2_vitb14_reg",
        num_classes=num_classes,
        img_size=img_size,
        freeze_backbone=freeze_backbone,
    )


def build_Dinov2_student(num_classes: int = 2, img_size: int = 640, freeze_backbone: bool = False) -> nn.Module:
    return DINOv2Classifier(
        backbone_name="dinov2_vits14_reg",
        num_classes=num_classes,
        img_size=img_size,
        freeze_backbone=freeze_backbone,
    )


# ==============================================================================
# 4. Model Factory
# ==============================================================================

def build_model(
    config: Dict[str, Any],
    device: Optional[torch.device] = None,
    model_type: Optional[str] = None,
) -> Union[nn.Module, YOLOv8Detector]:
    """Instantiate a model from config['model'] (or explicit model_type override)."""
    model_cfg = config.get("model", {})
    m_type = (model_type or model_cfg.get("type", "mobilenet")).lower()

    if m_type == "mobilenet":
        cfg = model_cfg.get("mobilenet", {})
        model: nn.Module = MobileNet(
            num_classes=int(cfg.get("num_classes", 2)),
            in_channels=int(cfg.get("in_channels", 3)),
            dropout=float(cfg.get("dropout", 0.3)),
            width_mult=float(cfg.get("width_mult", 1.0)),
        )
        return model.to(device) if device else model

    if m_type in ("yolov8", "yolo"):
        cfg = model_cfg.get("yolov8", {})
        return YOLOv8Detector(
            model_name=cfg.get("model_name", "yolov8n.pt"),
            conf_threshold=float(cfg.get("conf_threshold", 0.25)),
            iou_threshold=float(cfg.get("iou_threshold", 0.45)),
            target_classes=cfg.get("target_classes", ["vehicle"]),
        )

    if m_type in ("vit_teacher", "dino", "dinov2"):
        cfg = model_cfg.get("vit_teacher", {})
        model = DINOv2Classifier(
            backbone_name=str(cfg.get("backbone", "dinov2_vitb14_reg")),
            num_classes=int(cfg.get("num_classes", 2)),
            img_size=int(cfg.get("img_size", 640)),
            freeze_backbone=bool(cfg.get("freeze_backbone", True)),
            dropout=float(cfg.get("dropout", 0.1)),
        )
        return model.to(device) if device else model

    if m_type in ("vit_student", "vit", "tiny_vit"):
        cfg = model_cfg.get("vit_student", {})
        arch = str(cfg.get("arch", "tiny_vit")).lower()
        if arch == "tiny_vit":
            model = TinyViT(
                num_classes=int(cfg.get("num_classes", 2)),
                img_size=int(cfg.get("img_size", 640)),
                patch_size=int(cfg.get("patch_size", 16)),
                embed_dim=int(cfg.get("embed_dim", 64)),
                depth=int(cfg.get("depth", 3)),
                num_heads=int(cfg.get("num_heads", 4)),
                dropout=float(cfg.get("dropout", 0.1)),
            )
        else:
            model = DINOv2Classifier(
                backbone_name=arch,
                num_classes=int(cfg.get("num_classes", 2)),
                img_size=int(cfg.get("img_size", 640)),
                freeze_backbone=bool(cfg.get("freeze_backbone", False)),
                dropout=float(cfg.get("dropout", 0.1)),
            )
        return model.to(device) if device else model

    raise ValueError(f"Unknown model type: {m_type}")
