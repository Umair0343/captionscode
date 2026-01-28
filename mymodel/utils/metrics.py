"""
Evaluation Metrics for Segmentation.

Implements:
- Dice Score (F1)
- IoU (Jaccard Index)
- Precision, Recall
- Per-class metrics
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


class SegmentationMetrics:
    """
    Computes segmentation metrics with running averages.

    Supports per-class and per-stain evaluation.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        smooth: float = 1e-6,
        num_classes: int = 6,
        num_stains: int = 4,
    ):
        """
        Initialize metrics calculator.

        Args:
            threshold: Threshold for binarizing predictions
            smooth: Smoothing factor to avoid division by zero
            num_classes: Number of classes for per-class metrics
            num_stains: Number of stains for per-stain metrics
        """
        self.threshold = threshold
        self.smooth = smooth
        self.num_classes = num_classes
        self.num_stains = num_stains

        self.reset()

    def reset(self):
        """Reset all running statistics."""
        self.running_metrics = defaultdict(lambda: {'sum': 0.0, 'count': 0})
        self.per_class_metrics = defaultdict(lambda: defaultdict(lambda: {'sum': 0.0, 'count': 0}))
        self.per_stain_metrics = defaultdict(lambda: defaultdict(lambda: {'sum': 0.0, 'count': 0}))

    def _compute_confusion(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> Tuple[float, float, float, float]:
        """
        Compute confusion matrix elements.

        Returns:
            (TP, FP, FN, TN)
        """
        pred_binary = (pred > self.threshold).float()

        tp = (pred_binary * target).sum().item()
        fp = (pred_binary * (1 - target)).sum().item()
        fn = ((1 - pred_binary) * target).sum().item()
        tn = ((1 - pred_binary) * (1 - target)).sum().item()

        return tp, fp, fn, tn

    def compute_dice(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """Compute Dice score."""
        tp, fp, fn, _ = self._compute_confusion(pred, target)
        dice = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)
        return dice

    def compute_iou(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """Compute IoU (Jaccard index)."""
        tp, fp, fn, _ = self._compute_confusion(pred, target)
        iou = (tp + self.smooth) / (tp + fp + fn + self.smooth)
        return iou

    def compute_precision(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """Compute precision."""
        tp, fp, _, _ = self._compute_confusion(pred, target)
        precision = (tp + self.smooth) / (tp + fp + self.smooth)
        return precision

    def compute_recall(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """Compute recall (sensitivity)."""
        tp, _, fn, _ = self._compute_confusion(pred, target)
        recall = (tp + self.smooth) / (tp + fn + self.smooth)
        return recall

    def compute_specificity(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """Compute specificity."""
        _, fp, _, tn = self._compute_confusion(pred, target)
        specificity = (tn + self.smooth) / (tn + fp + self.smooth)
        return specificity

    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None,
        stain_ids: Optional[torch.Tensor] = None,
    ):
        """
        Update running metrics with batch.

        Args:
            pred: Predictions (after sigmoid), [B, 1, H, W]
            target: Ground truth, [B, 1, H, W]
            class_ids: Optional class IDs for per-class metrics, [B]
            stain_ids: Optional stain IDs for per-stain metrics, [B]
        """
        batch_size = pred.shape[0]

        for i in range(batch_size):
            p = pred[i]
            t = target[i]

            # Compute metrics
            dice = self.compute_dice(p, t)
            iou = self.compute_iou(p, t)
            precision = self.compute_precision(p, t)
            recall = self.compute_recall(p, t)

            # Update running averages
            self._update_running('dice', dice)
            self._update_running('iou', iou)
            self._update_running('precision', precision)
            self._update_running('recall', recall)

            # Per-class metrics
            if class_ids is not None:
                class_id = class_ids[i].item()
                self._update_per_class(class_id, 'dice', dice)
                self._update_per_class(class_id, 'iou', iou)

            # Per-stain metrics
            if stain_ids is not None:
                stain_id = stain_ids[i].item()
                self._update_per_stain(stain_id, 'dice', dice)
                self._update_per_stain(stain_id, 'iou', iou)

    def _update_running(self, name: str, value: float):
        """Update running average."""
        self.running_metrics[name]['sum'] += value
        self.running_metrics[name]['count'] += 1

    def _update_per_class(self, class_id: int, name: str, value: float):
        """Update per-class metric."""
        self.per_class_metrics[class_id][name]['sum'] += value
        self.per_class_metrics[class_id][name]['count'] += 1

    def _update_per_stain(self, stain_id: int, name: str, value: float):
        """Update per-stain metric."""
        self.per_stain_metrics[stain_id][name]['sum'] += value
        self.per_stain_metrics[stain_id][name]['count'] += 1

    def get_metrics(self) -> Dict[str, float]:
        """Get overall metrics."""
        metrics = {}
        for name, data in self.running_metrics.items():
            if data['count'] > 0:
                metrics[name] = data['sum'] / data['count']
            else:
                metrics[name] = 0.0
        return metrics

    def get_per_class_metrics(self) -> Dict[int, Dict[str, float]]:
        """Get per-class metrics."""
        results = {}
        for class_id, class_metrics in self.per_class_metrics.items():
            results[class_id] = {}
            for name, data in class_metrics.items():
                if data['count'] > 0:
                    results[class_id][name] = data['sum'] / data['count']
                else:
                    results[class_id][name] = 0.0
        return results

    def get_per_stain_metrics(self) -> Dict[int, Dict[str, float]]:
        """Get per-stain metrics."""
        results = {}
        for stain_id, stain_metrics in self.per_stain_metrics.items():
            results[stain_id] = {}
            for name, data in stain_metrics.items():
                if data['count'] > 0:
                    results[stain_id][name] = data['sum'] / data['count']
                else:
                    results[stain_id][name] = 0.0
        return results


def compute_batch_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute metrics for a single batch.

    Args:
        pred: Predictions, [B, 1, H, W]
        target: Ground truth, [B, 1, H, W]
        threshold: Binarization threshold

    Returns:
        Dictionary of metric values
    """
    metrics = SegmentationMetrics(threshold=threshold)
    metrics.update(pred, target)
    return metrics.get_metrics()


class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = 'max',
    ):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for metrics like Dice, 'min' for loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best_value = float('-inf') if mode == 'max' else float('inf')
        self.counter = 0
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """
        Check if training should stop.

        Args:
            value: Current metric value

        Returns:
            True if training should stop
        """
        if self.mode == 'max':
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1

        self.should_stop = self.counter >= self.patience
        return self.should_stop

    def reset(self):
        """Reset early stopping state."""
        self.best_value = float('-inf') if self.mode == 'max' else float('inf')
        self.counter = 0
        self.should_stop = False


class MetricLogger:
    """
    Logger for tracking and displaying metrics during training.
    """

    def __init__(self, class_names: Optional[Dict[int, str]] = None):
        """
        Initialize logger.

        Args:
            class_names: Mapping from class ID to name
        """
        self.class_names = class_names or {
            0: 'DT', 1: 'PT', 2: 'CAP', 3: 'TUFT', 4: 'ART', 5: 'PTC'
        }
        self.stain_names = {0: 'HE', 1: 'PAS', 2: 'SIL', 3: 'TRI'}

        self.history = defaultdict(list)

    def log(self, epoch: int, metrics: Dict[str, float], prefix: str = ''):
        """Log metrics for an epoch."""
        for name, value in metrics.items():
            key = f"{prefix}{name}" if prefix else name
            self.history[key].append((epoch, value))

    def get_best(self, metric: str, mode: str = 'max') -> Tuple[int, float]:
        """Get best epoch and value for a metric."""
        if metric not in self.history:
            return -1, 0.0

        values = self.history[metric]
        if mode == 'max':
            epoch, value = max(values, key=lambda x: x[1])
        else:
            epoch, value = min(values, key=lambda x: x[1])
        return epoch, value

    def format_metrics(
        self,
        metrics: Dict[str, float],
        per_class: Optional[Dict[int, Dict[str, float]]] = None,
    ) -> str:
        """Format metrics for display."""
        lines = []

        # Overall metrics
        lines.append("Overall Metrics:")
        for name, value in metrics.items():
            lines.append(f"  {name}: {value:.4f}")

        # Per-class metrics
        if per_class:
            lines.append("\nPer-Class Metrics:")
            for class_id, class_metrics in sorted(per_class.items()):
                class_name = self.class_names.get(class_id, f"Class {class_id}")
                dice = class_metrics.get('dice', 0.0)
                iou = class_metrics.get('iou', 0.0)
                lines.append(f"  {class_name}: Dice={dice:.4f}, IoU={iou:.4f}")

        return "\n".join(lines)
