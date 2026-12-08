"""Model architectures and factory for Space_DP (MobileNet, YOLOv8, DINOv2, TinyViT)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import math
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
# 3. DINOv2 Detector Teacher & TinyViT Detector Student (Track B)
# ==============================================================================

def _make_det_head(in_channels: int, hidden_channels: int) -> nn.Sequential:
    """Minimal 2-layer anchor-free detection head predicting [obj, dx, dy, bw, bh]."""
    head = nn.Sequential(
        nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(hidden_channels, 5, kernel_size=1),
    )
    # Initialize objectness prior p=0.01 (-4.59) and box size prior ~0.022 (-3.8, ~14px @ 640)
    with torch.no_grad():
        head[-1].bias.zero_()
        head[-1].bias[0] = -4.59
        head[-1].bias[3] = -3.8
        head[-1].bias[4] = -3.8
    return head


def _decode_grid_xyxy(pred_map: torch.Tensor, grid_scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode dense map (B, 5, H_g, W_g) into objectness logits (B, N) and xyxy boxes (B, N, 4) in [0, 1]."""
    b, _, h_g, w_g = pred_map.shape
    device, dtype = pred_map.device, pred_map.dtype
    gy = torch.arange(h_g, device=device, dtype=dtype).view(1, h_g, 1)
    gx = torch.arange(w_g, device=device, dtype=dtype).view(1, 1, w_g)

    obj_logit = pred_map[:, 0].reshape(b, -1)
    xc = ((gx + torch.sigmoid(pred_map[:, 1])) / float(w_g)) / grid_scale
    yc = ((gy + torch.sigmoid(pred_map[:, 2])) / float(h_g)) / grid_scale
    bw = torch.sigmoid(pred_map[:, 3]) / grid_scale
    bh = torch.sigmoid(pred_map[:, 4]) / grid_scale

    x1 = (xc - 0.5 * bw).clamp(0.0, 1.0)
    y1 = (yc - 0.5 * bh).clamp(0.0, 1.0)
    x2 = (xc + 0.5 * bw).clamp(0.0, 1.0)
    y2 = (yc + 0.5 * bh).clamp(0.0, 1.0)
    boxes = torch.stack([x1, y1, x2, y2], dim=-1).reshape(b, -1, 4)
    return obj_logit, boxes


@torch.no_grad()
def decode_vit_boxes(
    pred_map: torch.Tensor,
    grid_scale: float = 1.0,
    conf_threshold: float = 0.05,
    iou_threshold: float = 0.5,
    top_k: int = 100,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Decode (B, 5, H_g, W_g) predictions into NMS-filtered boxes & confidence scores per image."""
    from torchvision.ops import nms

    obj_logit, all_boxes = _decode_grid_xyxy(pred_map, grid_scale=grid_scale)
    all_scores = torch.sigmoid(obj_logit)
    boxes_out, scores_out = [], []

    for i in range(pred_map.shape[0]):
        scores = all_scores[i]
        boxes = all_boxes[i]
        keep = scores >= conf_threshold
        scores, boxes = scores[keep], boxes[keep]
        if scores.numel() == 0:
            boxes_out.append(torch.zeros((0, 4), device=pred_map.device))
            scores_out.append(torch.zeros((0,), device=pred_map.device))
            continue
        if scores.numel() > top_k:
            top_idx = torch.topk(scores, top_k).indices
            scores, boxes = scores[top_idx], boxes[top_idx]
        nms_idx = nms(boxes, scores, iou_threshold)
        boxes_out.append(boxes[nms_idx])
        scores_out.append(scores[nms_idx])

    return boxes_out, scores_out


def compute_vit_detection_loss(
    pred_map: torch.Tensor,
    target_boxes_list: List[torch.Tensor],
    grid_scale: float = 1.0,
    box_weight: float = 5.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Anchor-free grid detection loss: Focal objectness + CIoU box regression."""
    from torchvision.ops import complete_box_iou_loss, sigmoid_focal_loss

    b, _, h_g, w_g = pred_map.shape
    device, dtype = pred_map.device, pred_map.dtype
    obj_logit, pred_boxes = _decode_grid_xyxy(pred_map, grid_scale=grid_scale)

    target_obj = torch.zeros((b, h_g * w_g), device=device, dtype=dtype)
    target_boxes = torch.zeros((b, h_g * w_g, 4), device=device, dtype=dtype)

    for i, gt in enumerate(target_boxes_list):
        if gt.numel() == 0:
            continue
        gt = gt.to(device=device, dtype=dtype)
        xc = 0.5 * (gt[:, 0] + gt[:, 2]) * grid_scale
        yc = 0.5 * (gt[:, 1] + gt[:, 3]) * grid_scale
        gx = (xc * w_g).long().clamp(0, w_g - 1)
        gy = (yc * h_g).long().clamp(0, h_g - 1)
        cell_idx = gy * w_g + gx
        target_obj[i, cell_idx] = 1.0
        target_boxes[i, cell_idx] = gt

    num_pos = target_obj.sum().clamp(min=1.0)
    loss_obj = sigmoid_focal_loss(obj_logit, target_obj, alpha=0.75, gamma=2.0, reduction="sum") / num_pos

    pos_mask = target_obj > 0.5
    if pos_mask.any():
        loss_box = complete_box_iou_loss(pred_boxes[pos_mask], target_boxes[pos_mask], reduction="mean")
    else:
        loss_box = torch.tensor(0.0, device=device, dtype=dtype)

    total = loss_obj + box_weight * loss_box
    return total, {"loss_obj": float(loss_obj.item()), "loss_box": float(loss_box.item())}


class DINOv2Detector(nn.Module):
    """DINOv2 backbone with last N blocks unfrozen + dense patch-grid bbox head."""

    def __init__(
        self,
        backbone_name: str = "dinov2_vitb14_reg",
        num_classes: int = 1,
        img_size: int = 640,
        unfreeze_last_blocks: int = 3,
        freeze_backbone: Optional[bool] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = int(img_size)
        self.patch_size = 14
        if freeze_backbone is True and unfreeze_last_blocks == 3:
            unfreeze_last_blocks = 0
        self.unfreeze_last_blocks = int(unfreeze_last_blocks)

        pad_h = (self.patch_size - self.img_size % self.patch_size) % self.patch_size
        self.padded_size = self.img_size + pad_h
        self.grid_scale = self.img_size / float(self.padded_size)

        self.backbone = torch.hub.load("facebookresearch/dinov2", backbone_name)
        embed_dim = int(getattr(self.backbone, "embed_dim", 768))

        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.unfreeze_last_blocks > 0:
            for blk in self.backbone.blocks[-self.unfreeze_last_blocks :]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

        self.det_head = _make_det_head(embed_dim, 128)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> "DINOv2Detector":
        super().train(mode)
        self.backbone.eval()
        if mode and self.unfreeze_last_blocks > 0:
            for blk in self.backbone.blocks[-self.unfreeze_last_blocks :]:
                blk.train(True)
            self.backbone.norm.train(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std

        h, w = x.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        if self.unfreeze_last_blocks > 0:
            with torch.amp.autocast("cuda", enabled=x.is_cuda):
                tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        else:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=x.is_cuda):
                tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]

        tokens = tokens.float()
        b, n_tok, d = tokens.shape
        g = int(math.isqrt(n_tok))
        feat_map = tokens.transpose(1, 2).reshape(b, d, g, g)
        return self.det_head(feat_map)


DINOv2Classifier = DINOv2Detector


class TinyViT(nn.Module):
    """Minimal, ONNX/Arduino-friendly Vision Transformer bbox detector."""

    def __init__(
        self,
        num_classes: int = 1,
        img_size: int = 640,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 64,
        depth: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.grid_size = self.img_size // self.patch_size
        self.grid_scale = 1.0
        num_patches = self.grid_size * self.grid_size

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
        self.det_head = _make_det_head(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        tokens = self.norm(self.encoder(tokens))
        patch_tokens = tokens[:, 1:, :]
        b, _, d = patch_tokens.shape
        feat_map = patch_tokens.transpose(1, 2).reshape(b, d, self.grid_size, self.grid_size)
        return self.det_head(feat_map)


def build_Dinov2_teacher(num_classes: int = 1, img_size: int = 640, unfreeze_last_blocks: int = 3) -> nn.Module:
    return DINOv2Detector(
        backbone_name="dinov2_vitb14_reg",
        num_classes=num_classes,
        img_size=img_size,
        unfreeze_last_blocks=unfreeze_last_blocks,
    )


def build_Dinov2_student(num_classes: int = 1, img_size: int = 640, unfreeze_last_blocks: int = 3) -> nn.Module:
    return DINOv2Detector(
        backbone_name="dinov2_vits14_reg",
        num_classes=num_classes,
        img_size=img_size,
        unfreeze_last_blocks=unfreeze_last_blocks,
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
        model = DINOv2Detector(
            backbone_name=str(cfg.get("backbone", "dinov2_vitb14_reg")),
            num_classes=int(cfg.get("num_classes", 1)),
            img_size=int(cfg.get("img_size", 640)),
            unfreeze_last_blocks=int(cfg.get("unfreeze_last_blocks", 3)),
            dropout=float(cfg.get("dropout", 0.1)),
        )
        return model.to(device) if device else model

    if m_type in ("vit_student", "vit", "tiny_vit"):
        cfg = model_cfg.get("vit_student", {})
        arch = str(cfg.get("arch", "tiny_vit")).lower()
        if arch == "tiny_vit":
            model = TinyViT(
                num_classes=int(cfg.get("num_classes", 1)),
                img_size=int(cfg.get("img_size", 640)),
                patch_size=int(cfg.get("patch_size", 16)),
                embed_dim=int(cfg.get("embed_dim", 64)),
                depth=int(cfg.get("depth", 3)),
                num_heads=int(cfg.get("num_heads", 4)),
                dropout=float(cfg.get("dropout", 0.1)),
            )
        else:
            model = DINOv2Detector(
                backbone_name=arch,
                num_classes=int(cfg.get("num_classes", 1)),
                img_size=int(cfg.get("img_size", 640)),
                unfreeze_last_blocks=int(cfg.get("unfreeze_last_blocks", 3)),
                dropout=float(cfg.get("dropout", 0.1)),
            )
        return model.to(device) if device else model

    raise ValueError(f"Unknown model type: {m_type}")
