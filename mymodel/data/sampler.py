"""
Stratified Batch Sampler for balanced training.

Ensures each batch contains a mix of:
- Same class, same stain samples (class consistency)
- Same class, different stain samples (stain invariance)
- Different class, same stain samples (class discrimination)
- Random samples (diversity)
"""

import numpy as np
import torch
from torch.utils.data import Sampler
from typing import List, Iterator, Dict, Optional
from collections import defaultdict
import random


class StratifiedBatchSampler(Sampler):
    """
    Stratified batch sampler for multi-class, multi-stain dataset.

    Creates balanced batches that help the model learn:
    1. Class-specific features (same class samples)
    2. Stain-invariant features (same class, different stains)
    3. Class-discriminative features (different classes)
    """

    def __init__(
        self,
        dataset,
        batch_size: int = 16,
        same_class_same_stain: int = 4,
        same_class_diff_stain: int = 4,
        diff_class_same_stain: int = 4,
        random_samples: int = 4,
        drop_last: bool = True,
    ):
        """
        Initialize sampler.

        Args:
            dataset: Dataset with class_ids and stain_ids attributes
            batch_size: Total batch size
            same_class_same_stain: Samples with same class and stain
            same_class_diff_stain: Samples with same class, different stain
            diff_class_same_stain: Samples with different class, same stain
            random_samples: Random samples for diversity
            drop_last: Whether to drop last incomplete batch
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last

        # Composition targets
        self.n_same_class_same_stain = same_class_same_stain
        self.n_same_class_diff_stain = same_class_diff_stain
        self.n_diff_class_same_stain = diff_class_same_stain
        self.n_random = random_samples

        # Build index structures
        self._build_indices()

    def _build_indices(self):
        """Build index structures for efficient sampling."""
        # Group indices by class
        self.class_indices: Dict[int, List[int]] = defaultdict(list)
        # Group indices by stain
        self.stain_indices: Dict[int, List[int]] = defaultdict(list)
        # Group indices by (class, stain)
        self.class_stain_indices: Dict[tuple, List[int]] = defaultdict(list)

        for idx in range(len(self.dataset)):
            class_id = self.dataset.class_ids[idx]
            stain_id = self.dataset.stain_ids[idx]

            self.class_indices[class_id].append(idx)
            self.stain_indices[stain_id].append(idx)
            self.class_stain_indices[(class_id, stain_id)].append(idx)

        self.all_indices = list(range(len(self.dataset)))
        self.classes = list(self.class_indices.keys())
        self.stains = list(self.stain_indices.keys())

    def _get_stains_for_class(self, class_id: int) -> List[int]:
        """Get available stains for a class."""
        stains = []
        for stain_id in self.stains:
            if len(self.class_stain_indices[(class_id, stain_id)]) > 0:
                stains.append(stain_id)
        return stains

    def _sample_batch(self) -> List[int]:
        """Sample a single stratified batch."""
        batch_indices = []

        # 1. Pick anchor class and stain
        anchor_class = random.choice(self.classes)
        available_stains = self._get_stains_for_class(anchor_class)
        anchor_stain = random.choice(available_stains)

        # 2. Same class, same stain
        pool = self.class_stain_indices[(anchor_class, anchor_stain)]
        if len(pool) >= self.n_same_class_same_stain:
            batch_indices.extend(random.sample(pool, self.n_same_class_same_stain))
        else:
            batch_indices.extend(random.choices(pool, k=self.n_same_class_same_stain))

        # 3. Same class, different stain
        other_stains = [s for s in available_stains if s != anchor_stain]
        if other_stains:
            for _ in range(self.n_same_class_diff_stain):
                stain = random.choice(other_stains)
                pool = self.class_stain_indices[(anchor_class, stain)]
                if pool:
                    batch_indices.append(random.choice(pool))
                else:
                    # Fallback to anchor stain
                    batch_indices.append(random.choice(
                        self.class_stain_indices[(anchor_class, anchor_stain)]
                    ))
        else:
            # Only one stain available, sample from same class
            pool = self.class_indices[anchor_class]
            batch_indices.extend(random.choices(pool, k=self.n_same_class_diff_stain))

        # 4. Different class, same stain
        other_classes = [c for c in self.classes if c != anchor_class]
        classes_with_stain = [
            c for c in other_classes
            if len(self.class_stain_indices[(c, anchor_stain)]) > 0
        ]

        if classes_with_stain:
            for _ in range(self.n_diff_class_same_stain):
                cls = random.choice(classes_with_stain)
                pool = self.class_stain_indices[(cls, anchor_stain)]
                batch_indices.append(random.choice(pool))
        else:
            # Fallback to random from other classes
            other_pool = []
            for c in other_classes:
                other_pool.extend(self.class_indices[c])
            if other_pool:
                batch_indices.extend(random.choices(other_pool, k=self.n_diff_class_same_stain))
            else:
                batch_indices.extend(random.choices(self.all_indices, k=self.n_diff_class_same_stain))

        # 5. Random samples
        batch_indices.extend(random.choices(self.all_indices, k=self.n_random))

        # Shuffle batch
        random.shuffle(batch_indices)

        return batch_indices

    def __iter__(self) -> Iterator[List[int]]:
        """Iterate over batches."""
        num_batches = len(self.dataset) // self.batch_size
        if not self.drop_last and len(self.dataset) % self.batch_size != 0:
            num_batches += 1

        for _ in range(num_batches):
            yield self._sample_batch()

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        else:
            return (len(self.dataset) + self.batch_size - 1) // self.batch_size


class ClassBalancedSampler(Sampler):
    """
    Class-balanced sampler that ensures equal representation of all classes.

    Useful when classes have very different sample counts.
    """

    def __init__(
        self,
        dataset,
        samples_per_class: Optional[int] = None,
    ):
        """
        Initialize sampler.

        Args:
            dataset: Dataset with class_ids attribute
            samples_per_class: Number of samples per class per epoch
                              If None, uses the minimum class count
        """
        self.dataset = dataset

        # Build class indices
        self.class_indices: Dict[int, List[int]] = defaultdict(list)
        for idx in range(len(self.dataset)):
            class_id = self.dataset.class_ids[idx]
            self.class_indices[class_id].append(idx)

        self.classes = list(self.class_indices.keys())
        self.num_classes = len(self.classes)

        # Determine samples per class
        if samples_per_class is None:
            self.samples_per_class = min(
                len(indices) for indices in self.class_indices.values()
            )
        else:
            self.samples_per_class = samples_per_class

    def __iter__(self) -> Iterator[int]:
        """Iterate over indices."""
        indices = []

        for class_id in self.classes:
            class_pool = self.class_indices[class_id]
            if len(class_pool) >= self.samples_per_class:
                indices.extend(random.sample(class_pool, self.samples_per_class))
            else:
                indices.extend(random.choices(class_pool, k=self.samples_per_class))

        random.shuffle(indices)
        return iter(indices)

    def __len__(self) -> int:
        return self.num_classes * self.samples_per_class


class ScaleAwareSampler(Sampler):
    """
    Scale-aware sampler that balances samples across different magnifications.

    Important for multi-scale kidney histopathology where:
    - 5x: CAP, TUFT (larger structures)
    - 10x: DT, PT, ART (medium structures)
    - 40x: PTC (fine structures)
    """

    def __init__(
        self,
        dataset,
        batch_size: int = 16,
        scale_weights: Optional[Dict[int, float]] = None,
    ):
        """
        Initialize sampler.

        Args:
            dataset: Dataset with scale_ids attribute
            batch_size: Batch size
            scale_weights: Optional weights for each scale
        """
        self.dataset = dataset
        self.batch_size = batch_size

        # Build scale indices
        self.scale_indices: Dict[int, List[int]] = defaultdict(list)
        for idx in range(len(self.dataset)):
            scale_id = self.dataset.scale_ids[idx]
            self.scale_indices[scale_id].append(idx)

        self.scales = list(self.scale_indices.keys())

        # Set weights (default: equal)
        if scale_weights is None:
            self.scale_weights = {s: 1.0 for s in self.scales}
        else:
            self.scale_weights = scale_weights

        # Normalize weights
        total = sum(self.scale_weights[s] for s in self.scales)
        self.scale_probs = {s: self.scale_weights[s] / total for s in self.scales}

    def __iter__(self) -> Iterator[int]:
        """Iterate over indices with scale balancing."""
        indices = []
        n_samples = len(self.dataset)

        for _ in range(n_samples):
            # Sample scale according to weights
            scale = random.choices(
                self.scales,
                weights=[self.scale_probs[s] for s in self.scales]
            )[0]

            # Sample index from that scale
            idx = random.choice(self.scale_indices[scale])
            indices.append(idx)

        return iter(indices)

    def __len__(self) -> int:
        return len(self.dataset)
