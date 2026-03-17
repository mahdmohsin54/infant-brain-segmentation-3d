"""
Loss functions for iSeg-2019 segmentation.
- Soft Dice Loss (per-class, averaged)
- Combined Dice + Cross-Entropy
- Deep supervision wrapper
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class SoftDiceLoss(nn.Module):
    """
    Soft Dice loss averaged over non-background classes.
    Uses one-hot encoding for multi-class.
    """

    def __init__(self, num_classes: int = 4, smooth: float = 1e-5, ignore_bg: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_bg = ignore_bg

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C, D, H, W) raw model output
            targets: (B, D, H, W) integer labels
        """
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets: (B, D, H, W) → (B, C, D, H, W)
        targets_oh = F.one_hot(targets, self.num_classes)  # (B, D, H, W, C)
        targets_oh = targets_oh.permute(0, 4, 1, 2, 3).float()  # (B, C, D, H, W)

        start_class = 1 if self.ignore_bg else 0
        dice_sum = 0.0
        count = 0

        for c in range(start_class, self.num_classes):
            p = probs[:, c]
            g = targets_oh[:, c]

            intersection = (p * g).sum()
            union = p.sum() + g.sum()
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_sum += (1.0 - dice)
            count += 1

        return dice_sum / max(count, 1)


class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy loss."""

    def __init__(
        self,
        num_classes: int = 4,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.dice_loss = SoftDiceLoss(num_classes=num_classes)
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dice = self.dice_loss(logits, targets)
        ce = self.ce_loss(logits, targets)
        return self.dice_weight * dice + self.ce_weight * ce


class DeepSupervisionLoss(nn.Module):
    """
    Wraps a base loss to handle deep supervision outputs.
    Expects outputs as a list [aux1, aux2, ..., main] with corresponding weights.
    """

    def __init__(self, base_loss: nn.Module, weights: List[float] = None):
        super().__init__()
        self.base_loss = base_loss
        self.weights = weights  # set dynamically if None

    def forward(
        self,
        outputs: list,  # List of (B, C, D, H, W) tensors
        targets: torch.Tensor,  # (B, D, H, W)
    ) -> torch.Tensor:
        if not isinstance(outputs, (list, tuple)):
            return self.base_loss(outputs, targets)

        weights = self.weights or [1.0 / len(outputs)] * len(outputs)
        assert len(weights) >= len(outputs), \
            f"Need at least {len(outputs)} weights, got {len(weights)}"

        # Use the last N weights for N outputs
        w = weights[-len(outputs):]

        total_loss = 0.0
        for output, weight in zip(outputs, w):
            # All outputs should already be at full resolution (model handles upsampling)
            if output.shape[2:] != targets.shape[1:]:
                output = F.interpolate(
                    output, size=targets.shape[1:], mode="trilinear", align_corners=False
                )
            total_loss += weight * self.base_loss(output, targets)

        return total_loss
