"""Knowledge Distillation losses for Earth Observation detection models.

Implements:
1. Channel-Wise Distillation (CWD): Matches channel-normalized spatial feature
   activations between Teacher and Student.
2. Logit Distillation (KD): Soft-target cross-entropy / KL divergence.
3. Combined Distillation Loss manager configured via YAML.
"""

from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelWiseDistillationLoss(nn.Module):
    """Channel-Wise Distillation (CWD) loss for dense visual feature maps.

    Normalizes spatial dimensions per channel using softmax, then computes
    KL divergence between Teacher and Student probability distributions.
    Reference: Shu et al., 'Channel-wise Knowledge Distillation for Dense Prediction'.
    """

    def __init__(self, temperature: float = 4.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        """Compute CWD loss between student and teacher feature tensors.

        Args:
            student_feat: Tensor of shape (N, C, H, W).
            teacher_feat: Tensor of shape (N, C, H, W). If spatial dimensions
                differ, student is bilinearly interpolated to match teacher.

        Returns:
            torch.Tensor: Scalar loss value.
        """
        # Align spatial dimensions if necessary
        if student_feat.shape[2:] != teacher_feat.shape[2:]:
            student_feat = F.interpolate(
                student_feat,
                size=teacher_feat.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        n, c, h, w = student_feat.shape

        # Reshape to (N*C, H*W)
        s_flat = student_feat.view(n * c, -1) / self.temperature
        t_flat = teacher_feat.view(n * c, -1) / self.temperature

        # Spatial softmax per channel
        s_prob = F.log_softmax(s_flat, dim=1)
        t_prob = F.softmax(t_flat, dim=1)

        loss = F.kl_div(s_prob, t_prob, reduction="batchmean") * (self.temperature ** 2)
        return loss / (n * c)


class LogitDistillationLoss(nn.Module):
    """Classic Hinton-style logit distillation using Kullback-Leibler divergence."""

    def __init__(self, temperature: float = 4.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        """Compute logit KL divergence loss.

        Args:
            student_logits: Logits from student model of shape (N, num_classes).
            teacher_logits: Logits from teacher model of shape (N, num_classes).

        Returns:
            torch.Tensor: Scalar loss value.
        """
        s_log_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        t_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        return F.kl_div(s_log_soft, t_soft, reduction="batchmean") * (self.temperature ** 2)


class CombinedDistillationLoss(nn.Module):
    """Combines task loss (e.g. CrossEntropy) with CWD and Logit distillation losses.

    Formula:
        Loss = (1 - alpha) * L_task + alpha * (cwd_w * L_cwd + logit_w * L_logit)
    """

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

    @classmethod
    def from_config(cls, task_loss_fn: nn.Module, config: Dict[str, Any]) -> "CombinedDistillationLoss":
        """Instantiate from YAML configuration dictionary."""
        dist_cfg = config.get("distillation", {})
        return cls(
            task_loss_fn=task_loss_fn,
            temperature=float(dist_cfg.get("temperature", 4.0)),
            alpha=float(dist_cfg.get("alpha", 0.5)),
            cwd_weight=float(dist_cfg.get("cwd_weight", 1.0)),
            logit_weight=float(dist_cfg.get("logit_weight", 0.5)),
        )

    def forward(
        self,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        student_features: Optional[torch.Tensor] = None,
        teacher_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined loss and return breakdown dictionary."""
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
