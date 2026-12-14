"""Model architectures and detection losses for Space_DP (MobileNet, YOLOv8-P2, Multi-Scale DINOv2, Hybrid TinyViT)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. MobileNet Stride-8 FPN Detector (CNN Student / Baseline, 80x80 bbox grid)
# ==============================================================================

class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 convolution block."""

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
    """Lightweight MobileNet + Stride-8 Skip-FPN bounding-box detector (~605k params, ONNX/TensorRT ready)."""

    def __init__(
        self,
        num_classes: int = 1,
        img_size: int = 640,
        in_channels: int = 3,
        dropout: float = 0.1,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.img_size = int(img_size)
        self.grid_size = self.img_size // 8
        self.grid_scale = 1.0
        c = lambda ch: max(16, int(round(ch * width_mult)))

        # Stride-8 stage (640 -> 320 -> 160 -> 80)
        self.stage_s8 = nn.Sequential(
            nn.Conv2d(in_channels, c(32), kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c(32)),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(c(32), c(64), stride=1),
            DepthwiseSeparableConv(c(64), c(96), stride=2),
            DepthwiseSeparableConv(c(96), c(96), stride=1),
            DepthwiseSeparableConv(c(96), c(128), stride=2),
            DepthwiseSeparableConv(c(128), c(128), stride=1),
        )
        # Stride-16 stage (80 -> 40)
        self.stage_s16 = nn.Sequential(
            DepthwiseSeparableConv(c(128), c(256), stride=2),
            DepthwiseSeparableConv(c(256), c(256), stride=1),
        )
        # Stride-32 stage (40 -> 20)
        self.stage_s32 = nn.Sequential(
            DepthwiseSeparableConv(c(256), c(384), stride=2),
            DepthwiseSeparableConv(c(384), c(384), stride=1),
        )

        # Lightweight top-down Skip-FPN back to 80x80 (stride 8)
        self.lat32 = nn.Sequential(
            nn.Conv2d(c(384), c(128), kernel_size=1, bias=False),
            nn.BatchNorm2d(c(128)),
            nn.ReLU(inplace=True),
        )
        self.lat16 = nn.Sequential(
            nn.Conv2d(c(256), c(128), kernel_size=1, bias=False),
            nn.BatchNorm2d(c(128)),
            nn.ReLU(inplace=True),
        )
        self.fpn16 = DepthwiseSeparableConv(c(128), c(128), stride=1)
        self.fpn8 = DepthwiseSeparableConv(c(128), c(96), stride=1)
        self.det_head = _make_det_head(c(96), c(96))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)

        s8 = self.stage_s8(x)        # (B, 128, 80, 80)
        s16 = self.stage_s16(s8)     # (B, 256, 40, 40)
        s32 = self.stage_s32(s16)    # (B, 384, 20, 20)

        p16 = self.fpn16(
            F.interpolate(self.lat32(s32), scale_factor=2.0, mode="bilinear", align_corners=False) + self.lat16(s16)
        )
        p8 = self.fpn8(
            F.interpolate(p16, scale_factor=2.0, mode="bilinear", align_corners=False) + s8
        )
        return self.det_head(p8)     # (B, 5, 80, 80)


# ==============================================================================
# 2. YOLOv8 / YOLOv8-P2 (Teacher Track A)
# ==============================================================================

class YOLOv8Detector:
    """Ultralytics YOLOv8 wrapper supporting P2 small-object architecture & GPU logit extraction."""

    def __init__(
        self,
        model_name: str = "yolov8s.pt",
        arch_yaml: Optional[str] = None,
        task: str = "detect",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_classes: Optional[List[str]] = None,
    ) -> None:
        from ultralytics import YOLO

        self.model_name = model_name
        self.arch_yaml = arch_yaml
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or ["vehicle"]

        if arch_yaml and not Path(model_name).is_file():
            self.model = YOLO(arch_yaml, task=task).load(model_name)
        elif arch_yaml and Path(model_name).name in ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"):
            self.model = YOLO(arch_yaml, task=task).load(model_name)
        else:
            self.model = YOLO(model_name, task=task)
        self._raw_device: Optional[torch.device] = None

    def train(self, data_yaml: Union[str, Path], **kwargs: Any) -> Any:
        def _cap_val_batch(trainer: Any) -> None:
            if getattr(trainer, "test_loader", None) is not None and trainer.test_loader.batch_size > trainer.batch_size:
                val_path = trainer.data.get("val") or trainer.data.get("test")
                trainer.test_loader = trainer.get_dataloader(val_path, batch_size=trainer.batch_size, rank=-1, mode="val")
                if getattr(trainer, "validator", None) is not None:
                    trainer.validator.dataloader = trainer.test_loader

        self.model.add_callback("on_pretrain_routine_end", _cap_val_batch)
        return self.model.train(data=str(data_yaml), **kwargs)

    def predict(self, source: Any, conf: Optional[float] = None, iou: Optional[float] = None, **kwargs: Any) -> List[Any]:
        return self.model.predict(source=source, conf=conf or self.conf_threshold, iou=iou or self.iou_threshold, **kwargs)

    def validate(self, data_yaml: Union[str, Path], imgsz: int = 640) -> Any:
        return self.model.val(data=str(data_yaml), imgsz=imgsz)

    @torch.no_grad()
    def _forward_raw(self, images: torch.Tensor, imgsz: int = 640) -> torch.Tensor:
        """Run raw Ultralytics detection graph on GPU/CPU tensors in [0, 1], returning (B, 4+C, N)."""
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
        return (out[0] if isinstance(out, (tuple, list)) else out).float()

    @torch.no_grad()
    def predict_grid_targets(
        self,
        images: torch.Tensor,
        target_hw: Tuple[int, int] = (80, 80),
        imgsz: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project multi-scale YOLOv8 P3/P4/P5 predictions onto a dense (B, H_g, W_g) grid for bbox distillation.

        Returns:
            t_logit: (B, H_g, W_g) teacher objectness logits
            t_prob:  (B, H_g, W_g) teacher vehicle probabilities in (0, 1)
            t_boxes: (B, H_g * W_g, 4) teacher normalized [x1, y1, x2, y2] boxes in [0, 1]
        """
        pred = self._forward_raw(images, imgsz=imgsz)  # (B, 4+C, N_anchors)
        b = pred.shape[0]
        box_xywh = pred[:, :4, :] / float(imgsz)
        prob = pred[:, 4:, :].amax(dim=1, keepdim=True)  # (B, 1, N_anchors)
        packed = torch.cat([box_xywh, prob], dim=1)      # (B, 5, N_anchors)

        # Match exact anchor count across standard (8,16,32) or P2 (4,8,16,32) heads
        levels: List[torch.Tensor] = []
        offset = 0
        strides = (4, 8, 16, 32) if packed.shape[-1] == sum((imgsz // s) ** 2 for s in (4, 8, 16, 32)) else (8, 16, 32)
        for s in strides:
            gh, gw = imgsz // s, imgsz // s
            n_lvl = gh * gw
            lvl_map = packed[:, :, offset : offset + n_lvl].reshape(b, 5, gh, gw)
            offset += n_lvl
            if (gh, gw) != target_hw:
                lvl_map = F.interpolate(lvl_map, size=target_hw, mode="nearest")
            levels.append(lvl_map)

        stacked = torch.stack(levels, dim=1)  # (B, L, 5, H_g, W_g)
        best_lvl = stacked[:, :, 4].argmax(dim=1, keepdim=True).unsqueeze(2).expand(-1, -1, 5, -1, -1)
        fused = stacked.gather(1, best_lvl).squeeze(1)  # (B, 5, H_g, W_g)

        xc, yc, bw, bh = fused[:, 0], fused[:, 1], fused[:, 2], fused[:, 3]
        x1 = (xc - 0.5 * bw).clamp(0.0, 1.0)
        y1 = (yc - 0.5 * bh).clamp(0.0, 1.0)
        x2 = (xc + 0.5 * bw).clamp(0.0, 1.0)
        y2 = (yc + 0.5 * bh).clamp(0.0, 1.0)
        t_boxes = torch.stack([x1, y1, x2, y2], dim=-1).reshape(b, -1, 4)

        t_prob = fused[:, 4].clamp(1e-5, 1.0 - 1e-5)
        t_logit = torch.logit(t_prob)
        return t_logit, t_prob, t_boxes

    @torch.no_grad()
    def predict_boxes(
        self,
        images: torch.Tensor,
        imgsz: int = 640,
        conf_threshold: float = 0.01,
        iou_threshold: float = 0.45,
        max_det: int = 300,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Decode raw YOLOv8 predictions into NMS-filtered normalized [x1, y1, x2, y2] boxes & scores."""
        from torchvision.ops import nms

        pred = self._forward_raw(images, imgsz=imgsz)
        boxes_out: List[torch.Tensor] = []
        scores_out: List[torch.Tensor] = []
        for i in range(pred.shape[0]):
            scores = pred[i, 4:].amax(dim=0)
            keep = scores >= conf_threshold
            if not keep.any():
                boxes_out.append(torch.zeros((0, 4), device=images.device))
                scores_out.append(torch.zeros((0,), device=images.device))
                continue
            xywh = pred[i, :4, keep].T / float(imgsz)
            scores = scores[keep]
            boxes = torch.stack(
                [
                    (xywh[:, 0] - 0.5 * xywh[:, 2]).clamp(0.0, 1.0),
                    (xywh[:, 1] - 0.5 * xywh[:, 3]).clamp(0.0, 1.0),
                    (xywh[:, 0] + 0.5 * xywh[:, 2]).clamp(0.0, 1.0),
                    (xywh[:, 1] + 0.5 * xywh[:, 3]).clamp(0.0, 1.0),
                ],
                dim=-1,
            )
            if scores.numel() > 1000:
                top_idx = torch.topk(scores, 1000).indices
                boxes, scores = boxes[top_idx], scores[top_idx]
            nms_idx = nms(boxes, scores, iou_threshold)[:max_det]
            boxes_out.append(boxes[nms_idx])
            scores_out.append(scores[nms_idx])
        return boxes_out, scores_out

    @torch.no_grad()
    def predict_vehicle_logits(self, images: torch.Tensor, imgsz: int = 640) -> torch.Tensor:
        """Legacy helper converting max YOLOv8 vehicle confidence per image into 2-class logits (B, 2)."""
        pred = self._forward_raw(images, imgsz=imgsz)
        p_vehicle = pred[:, 4:, :].amax(dim=(1, 2)).clamp(1e-5, 1.0 - 1e-5)
        thresh = torch.tensor(self.conf_threshold, device=p_vehicle.device, dtype=p_vehicle.dtype).clamp(1e-5, 1.0 - 1e-5)
        z = (torch.logit(p_vehicle) - torch.logit(thresh)).clamp(-6.0, 6.0)
        return torch.stack([-0.5 * z, 0.5 * z], dim=-1)

    predict_truck_logits = predict_vehicle_logits


# ==============================================================================
# 3. Multi-Scale DINOv2 Detector & Hybrid TinyViT FPN Detector (Track B)
# ==============================================================================

BOX_PRIOR_NORM = 0.025  # 16 px @ 640x640 (matches xView median vehicle size with unsaturated gradient)


def _make_det_head(in_channels: int, hidden_channels: int) -> nn.Sequential:
    """2-layer anchor-free detection head predicting [obj_logit, tx, ty, tw, th]."""
    head = nn.Sequential(
        nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(hidden_channels),
        nn.GELU(),
        nn.Conv2d(hidden_channels, 5, kernel_size=1),
    )
    with torch.no_grad():
        head[-1].bias.zero_()
        head[-1].bias[0] = -4.59  # objectness prior p=0.01; tw=th=0 starts right at BOX_PRIOR_NORM (16px)
    return head


def _decode_grid_xyxy(pred_map: torch.Tensor, grid_scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode dense map (B, 5, H_g, W_g) into fp32 objectness logits (B, N) and xyxy boxes (B, N, 4)."""
    pred_map = pred_map.float()
    b, _, h_g, w_g = pred_map.shape
    device = pred_map.device
    gy = torch.arange(h_g, device=device, dtype=torch.float32).view(1, h_g, 1)
    gx = torch.arange(w_g, device=device, dtype=torch.float32).view(1, 1, w_g)

    obj_logit = pred_map[:, 0].reshape(b, -1)
    # Grid-sensitive center offset in (-0.5, 1.5) eliminates cell-boundary saturation & supports neighbor positives
    dx = 2.0 * torch.sigmoid(pred_map[:, 1]) - 0.5
    dy = 2.0 * torch.sigmoid(pred_map[:, 2]) - 0.5
    xc = ((gx + dx) / float(w_g)) / grid_scale
    yc = ((gy + dy) / float(h_g)) / grid_scale

    # Log-scale width/height around 16px prior (~1.3px to ~530px @ 640 without gradient suppression)
    bw = (BOX_PRIOR_NORM * torch.exp(pred_map[:, 3].clamp(-2.5, 3.5))) / grid_scale
    bh = (BOX_PRIOR_NORM * torch.exp(pred_map[:, 4].clamp(-2.5, 3.5))) / grid_scale

    x1 = (xc - 0.5 * bw).clamp(0.0, 1.0)
    y1 = (yc - 0.5 * bh).clamp(0.0, 1.0)
    x2 = (xc + 0.5 * bw).clamp(0.0, 1.0)
    y2 = (yc + 0.5 * bh).clamp(0.0, 1.0)
    boxes = torch.stack([x1, y1, x2, y2], dim=-1).reshape(b, -1, 4)
    return obj_logit, boxes


def _diag_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Elementwise IoU between paired [N, 4] xyxy tensors."""
    inter_x1 = torch.maximum(boxes1[:, 0], boxes2[:, 0])
    inter_y1 = torch.maximum(boxes1[:, 1], boxes2[:, 1])
    inter_x2 = torch.minimum(boxes1[:, 2], boxes2[:, 2])
    inter_y2 = torch.minimum(boxes1[:, 3], boxes2[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)
    return inter / (area1 + area2 - inter + 1e-7)


@torch.no_grad()
def decode_vit_boxes(
    pred_map: torch.Tensor,
    grid_scale: float = 1.0,
    conf_threshold: float = 0.01,
    iou_threshold: float = 0.45,
    top_k: int = 600,
    max_det: int = 300,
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
        nms_idx = nms(boxes, scores, iou_threshold)[:max_det]
        boxes_out.append(boxes[nms_idx])
        scores_out.append(scores[nms_idx])

    return boxes_out, scores_out


def compute_vit_detection_loss(
    pred_map: torch.Tensor,
    target_boxes_list: List[torch.Tensor],
    grid_scale: float = 1.0,
    box_weight: float = 5.0,
    l1_weight: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Float32 multi-positive detection loss: IoU-aware Varifocal objectness + CIoU + L1."""
    from torchvision.ops import complete_box_iou_loss

    pred_map = pred_map.float()
    b, _, h_g, w_g = pred_map.shape
    device = pred_map.device
    obj_logit, pred_boxes = _decode_grid_xyxy(pred_map, grid_scale=grid_scale)

    pos_mask = torch.zeros((b, h_g * w_g), device=device, dtype=torch.bool)
    primary_mask = torch.zeros((b, h_g * w_g), device=device, dtype=torch.bool)
    target_boxes = torch.zeros((b, h_g * w_g, 4), device=device, dtype=torch.float32)

    for i, gt in enumerate(target_boxes_list):
        if gt.numel() == 0:
            continue
        gt = gt.to(device=device, dtype=torch.float32)
        # Sort descending by area so smaller nearby cars overwrite larger neighbor spillovers
        areas = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
        gt = gt[torch.argsort(areas, descending=True)]

        cx = 0.5 * (gt[:, 0] + gt[:, 2]) * grid_scale * w_g
        cy = 0.5 * (gt[:, 1] + gt[:, 3]) * grid_scale * h_g
        gx = cx.long().clamp(0, w_g - 1)
        gy = cy.long().clamp(0, h_g - 1)

        # Neighbor cells (YOLOv5/v8 3-positive assignment)
        gx_n = torch.where((cx - gx.float()) < 0.5, gx - 1, gx + 1).clamp(0, w_g - 1)
        gy_n = torch.where((cy - gy.float()) < 0.5, gy - 1, gy + 1).clamp(0, h_g - 1)

        for nb_gx, nb_gy in ((gx_n, gy), (gx, gy_n)):
            nb_idx = nb_gy * w_g + nb_gx
            free = ~primary_mask[i, nb_idx]
            if free.any():
                pos_mask[i, nb_idx[free]] = True
                target_boxes[i, nb_idx[free]] = gt[free]

        prim_idx = gy * w_g + gx
        pos_mask[i, prim_idx] = True
        primary_mask[i, prim_idx] = True
        target_boxes[i, prim_idx] = gt

    num_pos = pos_mask.sum().float().clamp(min=1.0)
    q_target = torch.zeros((b, h_g * w_g), device=device, dtype=torch.float32)

    if pos_mask.any():
        p_boxes = pred_boxes[pos_mask]
        t_boxes = target_boxes[pos_mask]
        ious = _diag_box_iou(p_boxes, t_boxes).detach().clamp(0.05, 1.0)
        q_target[pos_mask] = ious
        loss_ciou = complete_box_iou_loss(p_boxes, t_boxes, reduction="mean")
        loss_l1 = F.l1_loss(p_boxes, t_boxes, reduction="mean")
        loss_box = loss_ciou + (l1_weight / box_weight) * loss_l1
    else:
        loss_box = torch.tensor(0.0, device=device, dtype=torch.float32)

    # Varifocal weighting: full weight on positives toward IoU quality, focal p^2 damping on negatives
    prob = torch.sigmoid(obj_logit).detach()
    vfl_weight = torch.where(pos_mask, torch.ones_like(q_target), prob.pow(2.0) * 0.75)
    bce = F.binary_cross_entropy_with_logits(obj_logit, q_target, reduction="none")
    loss_obj = (bce * vfl_weight).sum() / num_pos

    total = loss_obj + box_weight * loss_box
    return total, {"loss_obj": float(loss_obj.item()), "loss_box": float(loss_box.item())}


class DINOv2Detector(nn.Module):
    """DINOv2 multi-layer ViTDet detector (fuses layers [5, 8, 11] -> 2x upsampled 92x92 stride-7 grid)."""

    def __init__(
        self,
        backbone_name: str = "dinov2_vitb14_reg",
        num_classes: int = 1,
        img_size: int = 640,
        unfreeze_last_blocks: int = 4,
        feature_layers: Sequence[int] = (5, 8, 11),
        freeze_backbone: Optional[bool] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = int(img_size)
        self.patch_size = 14
        if freeze_backbone is True:
            unfreeze_last_blocks = 0
        self.unfreeze_last_blocks = int(unfreeze_last_blocks)
        self.feature_layers = tuple(int(i) for i in feature_layers)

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

        fused_ch = embed_dim * len(self.feature_layers)
        self.neck = nn.Sequential(
            nn.Conv2d(fused_ch, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.det_head = _make_det_head(128, 128)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def parameter_groups(self, backbone_lr: float, head_lr: float) -> List[Dict[str, Any]]:
        """Differential LR parameter groups (low LR on pretrained DINOv2 blocks, full LR on neck/head)."""
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = (
            list(self.neck.parameters())
            + list(self.upsample.parameters())
            + list(self.det_head.parameters())
        )
        groups: List[Dict[str, Any]] = []
        if bb_params:
            groups.append({"params": bb_params, "lr": backbone_lr})
        groups.append({"params": head_params, "lr": head_lr})
        return groups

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
                feats = self.backbone.get_intermediate_layers(x, n=self.feature_layers, reshape=True, norm=True)
        else:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=x.is_cuda):
                feats = self.backbone.get_intermediate_layers(x, n=self.feature_layers, reshape=True, norm=True)

        fused = torch.cat([f.float() for f in feats], dim=1)
        feat_map = self.upsample(self.neck(fused))
        return self.det_head(feat_map)


DINOv2Classifier = DINOv2Detector


class TinyViT(nn.Module):
    """Hybrid Conv-Stem + ViT + Stride-8 Skip-FPN detector (~430k params, ONNX & TensorRT ready)."""

    def __init__(
        self,
        num_classes: int = 1,
        img_size: int = 640,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 96,
        depth: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.patch_size = 16  # 4-stage stride (2 * 2 * 2 * 2 = 16) for ViT tokens, stride-8 FPN output
        self.token_grid = self.img_size // 16
        self.grid_size = self.img_size // 8
        self.grid_scale = 1.0
        num_patches = self.token_grid * self.token_grid

        # Progressive conv stem preserving sharp local vehicle edges at stride 8 (80x80)
        self.stem_s8 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.to_tokens = nn.Sequential(
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)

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

        self.up_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.det_head = _make_det_head(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)

        s8 = self.stem_s8(x)  # (B, 64, 80, 80)
        tok_map = self.to_tokens(s8)  # (B, D, 40, 40)
        b, d, gh, gw = tok_map.shape
        tokens = tok_map.flatten(2).transpose(1, 2) + self.pos_embed
        tokens = self.norm(self.encoder(tokens))
        vit_map = tokens.transpose(1, 2).reshape(b, d, gh, gw)

        up = F.interpolate(self.up_proj(vit_map), scale_factor=2.0, mode="bilinear", align_corners=False)
        fused = self.fpn_fuse(up + s8)
        return self.det_head(fused)


def build_Dinov2_teacher(num_classes: int = 1, img_size: int = 640, unfreeze_last_blocks: int = 4) -> nn.Module:
    return DINOv2Detector(
        backbone_name="dinov2_vitb14_reg",
        num_classes=num_classes,
        img_size=img_size,
        unfreeze_last_blocks=unfreeze_last_blocks,
    )


def build_Dinov2_student(num_classes: int = 1, img_size: int = 640, unfreeze_last_blocks: int = 4) -> nn.Module:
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
            num_classes=int(cfg.get("num_classes", 1)),
            img_size=int(cfg.get("img_size", config.get("xview", {}).get("img_size", 640))),
            in_channels=int(cfg.get("in_channels", 3)),
            dropout=float(cfg.get("dropout", 0.1)),
            width_mult=float(cfg.get("width_mult", 1.0)),
        )
        return model.to(device) if device else model

    if m_type in ("yolov8", "yolo"):
        cfg = model_cfg.get("yolov8", {})
        return YOLOv8Detector(
            model_name=cfg.get("model_name", "yolov8s.pt"),
            arch_yaml=cfg.get("arch_yaml"),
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
            unfreeze_last_blocks=int(cfg.get("unfreeze_last_blocks", 4)),
            feature_layers=cfg.get("feature_layers", [5, 8, 11]),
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
                embed_dim=int(cfg.get("embed_dim", 96)),
                depth=int(cfg.get("depth", 4)),
                num_heads=int(cfg.get("num_heads", 4)),
                dropout=float(cfg.get("dropout", 0.1)),
            )
        else:
            model = DINOv2Detector(
                backbone_name=arch,
                num_classes=int(cfg.get("num_classes", 1)),
                img_size=int(cfg.get("img_size", 640)),
                unfreeze_last_blocks=int(cfg.get("unfreeze_last_blocks", 4)),
                feature_layers=cfg.get("feature_layers", [5, 8, 11]),
                dropout=float(cfg.get("dropout", 0.1)),
            )
        return model.to(device) if device else model

    raise ValueError(f"Unknown model type: {m_type}")
