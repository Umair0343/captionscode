"""
Loss Functions for Text-Guided Segmentation.

Implements:
- BCE Loss
- Dice Loss
- Combined BCE + Dice Loss
- Deep Supervision Loss
- Class Token Discrimination Loss
- Boundary Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List
import numpy as np


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.

    Dice = 2 * |A ∩ B| / (|A| + |B|)
    """

    def __init__(self, smooth: float = 1.0, from_logits: bool = True):
        """
        Initialize Dice Loss.

        Args:
            smooth: Smoothing factor to avoid division by zero
            from_logits: Whether input is logits (apply sigmoid)
        """
        super().__init__()
        self.smooth = smooth
        self.from_logits = from_logits

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Dice Loss.

        Args:
            pred: Predictions, [B, 1, H, W]
            target: Ground truth, [B, 1, H, W]

        Returns:
            Scalar loss
        """
        if self.from_logits:
            pred = torch.sigmoid(pred)

        # Flatten
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # Compute Dice
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    Combined BCE and Dice Loss.

    Total Loss = bce_weight * BCE + dice_weight * Dice
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
        pos_weight: Optional[float] = None,
    ):
        """
        Initialize Combined Loss.

        Args:
            bce_weight: Weight for BCE loss
            dice_weight: Weight for Dice loss
            smooth: Smoothing factor for Dice
            pos_weight: Positive class weight for BCE (for class imbalance)
        """
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

        if pos_weight is not None:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        else:
            self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss(smooth=smooth, from_logits=True)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute combined loss.

        Args:
            pred: Predictions (logits), [B, 1, H, W]
            target: Ground truth, [B, 1, H, W]

        Returns:
            Scalar loss
        """
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class DeepSupervisionLoss(nn.Module):
    """
    Deep Supervision Loss for multi-scale outputs.

    Applies loss at multiple decoder stages with decreasing weights.
    """

    def __init__(
        self,
        base_loss: nn.Module,
        weights: List[float] = [1.0, 0.5, 0.3, 0.1],
    ):
        """
        Initialize Deep Supervision Loss.

        Args:
            base_loss: Base loss function (e.g., BCEDiceLoss)
            weights: Weights for each output [main, deep_1, deep_2, deep_3]
        """
        super().__init__()
        self.base_loss = base_loss
        self.weights = weights

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute deep supervision loss.

        Args:
            outputs: Dictionary with 'pred', 'deep_1', 'deep_2', 'deep_3'
            target: Ground truth, [B, 1, H, W]

        Returns:
            Dictionary with individual losses and total
        """
        losses = {}

        # Main loss
        main_loss = self.base_loss(outputs['pred'], target)
        losses['main'] = main_loss
        total_loss = self.weights[0] * main_loss

        # Deep supervision losses
        deep_keys = ['deep_1', 'deep_2', 'deep_3']
        for i, key in enumerate(deep_keys):
            if key in outputs:
                deep_loss = self.base_loss(outputs[key], target)
                losses[key] = deep_loss
                total_loss += self.weights[i + 1] * deep_loss

        losses['total'] = total_loss

        return losses


class BoundaryLoss(nn.Module):
    """
    Boundary Loss that emphasizes segmentation boundaries.

    Computes loss with higher weight on boundary pixels.
    """

    def __init__(
        self,
        boundary_weight: float = 2.0,
        kernel_size: int = 3,
    ):
        """
        Initialize Boundary Loss.

        Args:
            boundary_weight: Weight multiplier for boundary pixels
            kernel_size: Kernel size for boundary detection
        """
        super().__init__()
        self.boundary_weight = boundary_weight
        self.kernel_size = kernel_size

        # Laplacian kernel for edge detection
        laplacian = torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('laplacian', laplacian)

    def get_boundary_mask(self, target: torch.Tensor) -> torch.Tensor:
        """Extract boundary from target mask."""
        # Apply Laplacian filter
        boundary = F.conv2d(target, self.laplacian, padding=1)
        boundary = (boundary.abs() > 0).float()
        return boundary

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute boundary-weighted loss.

        Args:
            pred: Predictions (logits), [B, 1, H, W]
            target: Ground truth, [B, 1, H, W]

        Returns:
            Scalar loss
        """
        # Get boundary mask
        boundary = self.get_boundary_mask(target)

        # Create weight map: higher weight for boundary pixels
        weight_map = torch.ones_like(target)
        weight_map = weight_map + (self.boundary_weight - 1) * boundary

        # Weighted BCE loss
        bce = F.binary_cross_entropy_with_logits(
            pred, target, weight=weight_map, reduction='mean'
        )

        return bce


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL = -alpha * (1 - p)^gamma * log(p)

    Down-weights easy examples and focuses on hard ones.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        from_logits: bool = True,
    ):
        """
        Initialize Focal Loss.

        Args:
            alpha: Weighting factor for positive class
            gamma: Focusing parameter
            from_logits: Whether input is logits
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Focal Loss.

        Args:
            pred: Predictions, [B, 1, H, W]
            target: Ground truth, [B, 1, H, W]

        Returns:
            Scalar loss
        """
        if self.from_logits:
            bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            pred_prob = torch.sigmoid(pred)
        else:
            bce = F.binary_cross_entropy(pred, target, reduction='none')
            pred_prob = pred

        # Compute focal weight
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma

        # Apply alpha weighting
        alpha_weight = self.alpha * target + (1 - self.alpha) * (1 - target)

        focal_loss = alpha_weight * focal_weight * bce

        return focal_loss.mean()


class CombinedSegmentationLoss(nn.Module):
    """
    Complete loss function for TextGuidedSegNet.

    Combines:
    - BCE + Dice loss (main segmentation loss)
    - Deep supervision losses
    - Class token discrimination loss (auxiliary)
    - Optional boundary loss
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        deep_supervision_weights: List[float] = [1.0, 0.5, 0.3, 0.1],
        token_loss_weight: float = 0.1,
        boundary_loss_weight: float = 0.0,
        use_focal: bool = False,
    ):
        """
        Initialize Combined Loss.

        Args:
            bce_weight: Weight for BCE component
            dice_weight: Weight for Dice component
            deep_supervision_weights: Weights for deep supervision
            token_loss_weight: Weight for class token discrimination loss
            boundary_loss_weight: Weight for boundary loss (0 to disable)
            use_focal: Use focal loss instead of BCE
        """
        super().__init__()

        self.token_loss_weight = token_loss_weight
        self.boundary_loss_weight = boundary_loss_weight

        # Base segmentation loss
        if use_focal:
            base_loss = nn.Sequential()  # Placeholder for combined focal + dice
            self.base_loss = BCEDiceLoss(bce_weight, dice_weight)  # Fallback
        else:
            self.base_loss = BCEDiceLoss(bce_weight, dice_weight)

        # Deep supervision
        self.deep_supervision_loss = DeepSupervisionLoss(
            base_loss=self.base_loss,
            weights=deep_supervision_weights,
        )

        # Boundary loss
        if boundary_loss_weight > 0:
            self.boundary_loss = BoundaryLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
        model: Optional[nn.Module] = None,
        class_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute complete loss.

        Args:
            outputs: Model outputs with 'pred' and optional 'deep_*' keys
            target: Ground truth mask, [B, 1, H, W]
            model: Model instance (for token loss)
            class_ids: Class IDs for token discrimination loss

        Returns:
            Dictionary with all loss components and total
        """
        losses = {}

        # Segmentation loss with deep supervision
        seg_losses = self.deep_supervision_loss(outputs, target)
        losses.update(seg_losses)

        total_loss = seg_losses['total']

        # Boundary loss
        if self.boundary_loss_weight > 0:
            boundary_loss = self.boundary_loss(outputs['pred'], target)
            losses['boundary'] = boundary_loss
            total_loss = total_loss + self.boundary_loss_weight * boundary_loss

        # Token discrimination loss
        if self.token_loss_weight > 0 and model is not None and class_ids is not None:
            token_loss = model.get_class_discrimination_loss(class_ids)
            losses['token'] = token_loss
            total_loss = total_loss + self.token_loss_weight * token_loss

        losses['total'] = total_loss

        return losses


def create_loss_function(config: Dict) -> CombinedSegmentationLoss:
    """
    Factory function to create loss from config.

    Args:
        config: Loss configuration dictionary

    Returns:
        Loss function instance
    """
    return CombinedSegmentationLoss(
        bce_weight=config.get('bce_weight', 0.5),
        dice_weight=config.get('dice_weight', 0.5),
        deep_supervision_weights=config.get('deep_supervision_weights', [1.0, 0.5, 0.3, 0.1]),
        token_loss_weight=config.get('token_loss_weight', 0.1),
        boundary_loss_weight=config.get('boundary_loss_weight', 0.0),
        use_focal=config.get('use_focal', False),
    )
