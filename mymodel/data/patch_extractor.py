"""
Intelligent Patch Extraction for Medical Image Segmentation.

This module implements foreground-aware patch sampling strategies to ensure
efficient training by:
1. Avoiding pure background patches
2. Prioritizing boundary regions
3. Including controlled hard negatives
4. Supporting multi-scale extraction
"""

import numpy as np
from PIL import Image
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from scipy import ndimage
import cv2


@dataclass
class PatchConfig:
    """Configuration for patch extraction."""
    patch_size: int = 512
    stride: int = 256  # 50% overlap
    min_foreground_ratio: float = 0.01  # At least 1% foreground
    background_sample_ratio: float = 0.05  # 5% background patches
    boundary_weight: float = 2.0  # Upweight boundary patches
    num_patches_per_image: int = 16  # Max patches to extract per image


@dataclass
class PatchInfo:
    """Information about an extracted patch."""
    x: int  # Top-left x coordinate
    y: int  # Top-left y coordinate
    foreground_ratio: float
    is_boundary: bool
    weight: float


class PatchExtractor:
    """
    Intelligent patch extractor with foreground-aware sampling.

    Implements weighted sampling based on foreground content:
    - 0% foreground: weight = 0.05 (hard negatives)
    - 1-25% foreground: weight = 0.4 (boundary regions - important!)
    - 25-75% foreground: weight = 0.35 (mixed regions)
    - 75-100% foreground: weight = 0.2 (full foreground)
    """

    def __init__(self, config: Optional[PatchConfig] = None):
        """
        Initialize patch extractor.

        Args:
            config: PatchConfig object with extraction parameters
        """
        self.config = config or PatchConfig()

    def compute_foreground_map(self, mask: np.ndarray) -> np.ndarray:
        """
        Compute downsampled foreground density map for efficient patch selection.

        Args:
            mask: Binary mask of shape (H, W)

        Returns:
            Foreground density map at patch-level resolution
        """
        h, w = mask.shape
        patch_size = self.config.patch_size
        stride = self.config.stride

        # Compute grid dimensions
        n_rows = (h - patch_size) // stride + 1
        n_cols = (w - patch_size) // stride + 1

        density_map = np.zeros((n_rows, n_cols), dtype=np.float32)

        for i in range(n_rows):
            for j in range(n_cols):
                y = i * stride
                x = j * stride
                patch = mask[y:y + patch_size, x:x + patch_size]
                density_map[i, j] = patch.mean()

        return density_map

    def compute_boundary_map(self, mask: np.ndarray) -> np.ndarray:
        """
        Compute boundary map to identify edge regions.

        Args:
            mask: Binary mask of shape (H, W)

        Returns:
            Binary boundary map
        """
        # Dilate and erode to find boundaries
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2)
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=2)
        boundary = dilated - eroded
        return boundary.astype(np.float32)

    def get_patch_weight(self, foreground_ratio: float, has_boundary: bool) -> float:
        """
        Compute sampling weight for a patch based on its content.

        Args:
            foreground_ratio: Ratio of foreground pixels in patch
            has_boundary: Whether patch contains boundary pixels

        Returns:
            Sampling weight
        """
        if foreground_ratio == 0:
            # Pure background - small weight for hard negatives
            weight = 0.05
        elif foreground_ratio < 0.25:
            # Boundary-like regions - high weight
            weight = 0.4
        elif foreground_ratio < 0.75:
            # Mixed regions
            weight = 0.35
        else:
            # Mostly foreground
            weight = 0.2

        # Bonus for explicit boundary patches
        if has_boundary:
            weight *= self.config.boundary_weight

        return weight

    def get_candidate_patches(
        self,
        mask: np.ndarray
    ) -> List[PatchInfo]:
        """
        Get all candidate patches with their metadata.

        Args:
            mask: Binary mask of shape (H, W)

        Returns:
            List of PatchInfo objects for all valid patches
        """
        h, w = mask.shape
        patch_size = self.config.patch_size
        stride = self.config.stride

        # Compute boundary map
        boundary_map = self.compute_boundary_map(mask)

        candidates = []

        # Sliding window
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                # Extract patch regions
                mask_patch = mask[y:y + patch_size, x:x + patch_size]
                boundary_patch = boundary_map[y:y + patch_size, x:x + patch_size]

                foreground_ratio = mask_patch.mean()
                has_boundary = boundary_patch.max() > 0

                weight = self.get_patch_weight(foreground_ratio, has_boundary)

                patch_info = PatchInfo(
                    x=x,
                    y=y,
                    foreground_ratio=foreground_ratio,
                    is_boundary=has_boundary,
                    weight=weight
                )
                candidates.append(patch_info)

        return candidates

    def sample_patches(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        num_patches: Optional[int] = None,
        return_info: bool = False
    ) -> List[Tuple[np.ndarray, np.ndarray]] | List[Tuple[np.ndarray, np.ndarray, PatchInfo]]:
        """
        Sample patches from image and mask using intelligent weighting.

        Args:
            image: Input image of shape (H, W, C)
            mask: Binary mask of shape (H, W)
            num_patches: Number of patches to sample (default: config value)
            return_info: Whether to return PatchInfo with each patch

        Returns:
            List of (image_patch, mask_patch) tuples, optionally with PatchInfo
        """
        num_patches = num_patches or self.config.num_patches_per_image

        # Get all candidates
        candidates = self.get_candidate_patches(mask)

        if not candidates:
            return []

        # Filter candidates based on minimum foreground ratio
        min_fg = self.config.min_foreground_ratio
        bg_ratio = self.config.background_sample_ratio

        # Separate foreground and background candidates
        fg_candidates = [c for c in candidates if c.foreground_ratio >= min_fg]
        bg_candidates = [c for c in candidates if c.foreground_ratio < min_fg]

        # Calculate number of background samples
        num_bg = int(num_patches * bg_ratio)
        num_fg = num_patches - num_bg

        # Sample foreground patches with weighted sampling
        sampled_patches = []

        if fg_candidates:
            fg_weights = np.array([c.weight for c in fg_candidates])
            fg_probs = fg_weights / fg_weights.sum()

            # Sample without replacement if possible
            n_fg_samples = min(num_fg, len(fg_candidates))
            fg_indices = np.random.choice(
                len(fg_candidates),
                size=n_fg_samples,
                replace=False,
                p=fg_probs
            )

            for idx in fg_indices:
                sampled_patches.append(fg_candidates[idx])

        # Sample background patches (hard negatives)
        if bg_candidates and num_bg > 0:
            n_bg_samples = min(num_bg, len(bg_candidates))
            bg_indices = np.random.choice(
                len(bg_candidates),
                size=n_bg_samples,
                replace=False
            )

            for idx in bg_indices:
                sampled_patches.append(bg_candidates[idx])

        # Extract actual patches
        patches = []
        patch_size = self.config.patch_size

        for info in sampled_patches:
            img_patch = image[info.y:info.y + patch_size,
                              info.x:info.x + patch_size]
            mask_patch = mask[info.y:info.y + patch_size,
                              info.x:info.x + patch_size]

            if return_info:
                patches.append((img_patch, mask_patch, info))
            else:
                patches.append((img_patch, mask_patch))

        return patches

    def extract_all_valid_patches(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        min_foreground: Optional[float] = None
    ) -> List[Tuple[np.ndarray, np.ndarray, PatchInfo]]:
        """
        Extract all patches that meet the minimum foreground threshold.
        Useful for validation/testing where we want deterministic patches.

        Args:
            image: Input image of shape (H, W, C)
            mask: Binary mask of shape (H, W)
            min_foreground: Minimum foreground ratio (default: config value)

        Returns:
            List of (image_patch, mask_patch, PatchInfo) tuples
        """
        min_fg = min_foreground or self.config.min_foreground_ratio

        candidates = self.get_candidate_patches(mask)
        valid_candidates = [c for c in candidates if c.foreground_ratio >= min_fg]

        patches = []
        patch_size = self.config.patch_size

        for info in valid_candidates:
            img_patch = image[info.y:info.y + patch_size,
                              info.x:info.x + patch_size]
            mask_patch = mask[info.y:info.y + patch_size,
                              info.x:info.x + patch_size]
            patches.append((img_patch, mask_patch, info))

        return patches


class OnlinePatchExtractor:
    """
    Memory-efficient online patch extractor for large datasets.

    Instead of pre-extracting all patches, this class provides
    random patch coordinates on-the-fly during training.
    """

    def __init__(self, config: Optional[PatchConfig] = None):
        self.config = config or PatchConfig()

    def get_random_patch(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        max_attempts: int = 50
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Get a random patch with foreground-aware sampling.

        Uses rejection sampling to find patches with sufficient foreground.

        Args:
            image: Input image of shape (H, W, C)
            mask: Binary mask of shape (H, W)
            max_attempts: Maximum sampling attempts before accepting any patch

        Returns:
            Tuple of (image_patch, mask_patch, foreground_ratio)
        """
        h, w = mask.shape[:2]
        patch_size = self.config.patch_size
        min_fg = self.config.min_foreground_ratio

        best_patch = None
        best_fg_ratio = -1

        for attempt in range(max_attempts):
            # Random top-left corner
            y = np.random.randint(0, h - patch_size + 1)
            x = np.random.randint(0, w - patch_size + 1)

            # Extract patches
            mask_patch = mask[y:y + patch_size, x:x + patch_size]
            fg_ratio = mask_patch.mean()

            # Accept if meets threshold
            if fg_ratio >= min_fg:
                img_patch = image[y:y + patch_size, x:x + patch_size]
                return img_patch, mask_patch, fg_ratio

            # Track best so far
            if fg_ratio > best_fg_ratio:
                best_fg_ratio = fg_ratio
                best_patch = (y, x)

        # Return best found if no valid patch
        if best_patch is not None:
            y, x = best_patch
            img_patch = image[y:y + patch_size, x:x + patch_size]
            mask_patch = mask[y:y + patch_size, x:x + patch_size]
            return img_patch, mask_patch, best_fg_ratio

        # Fallback to center patch
        y = (h - patch_size) // 2
        x = (w - patch_size) // 2
        img_patch = image[y:y + patch_size, x:x + patch_size]
        mask_patch = mask[y:y + patch_size, x:x + patch_size]
        return img_patch, mask_patch, mask_patch.mean()

    def get_weighted_random_patch(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        precomputed_weights: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Get a random patch using precomputed sampling weights.

        Args:
            image: Input image of shape (H, W, C)
            mask: Binary mask of shape (H, W)
            precomputed_weights: Optional precomputed weight map

        Returns:
            Tuple of (image_patch, mask_patch, foreground_ratio)
        """
        h, w = mask.shape[:2]
        patch_size = self.config.patch_size
        stride = self.config.stride

        if precomputed_weights is None:
            # Compute weights on-the-fly (slower but memory efficient)
            extractor = PatchExtractor(self.config)
            candidates = extractor.get_candidate_patches(mask)

            if not candidates:
                return self.get_random_patch(image, mask)

            weights = np.array([c.weight for c in candidates])
            probs = weights / weights.sum()

            idx = np.random.choice(len(candidates), p=probs)
            selected = candidates[idx]

            img_patch = image[selected.y:selected.y + patch_size,
                              selected.x:selected.x + patch_size]
            mask_patch = mask[selected.y:selected.y + patch_size,
                              selected.x:selected.x + patch_size]

            return img_patch, mask_patch, selected.foreground_ratio

        else:
            # Use precomputed weights
            n_rows, n_cols = precomputed_weights.shape
            flat_weights = precomputed_weights.flatten()
            probs = flat_weights / flat_weights.sum()

            idx = np.random.choice(len(probs), p=probs)
            row = idx // n_cols
            col = idx % n_cols

            y = row * stride
            x = col * stride

            img_patch = image[y:y + patch_size, x:x + patch_size]
            mask_patch = mask[y:y + patch_size, x:x + patch_size]

            return img_patch, mask_patch, mask_patch.mean()


def precompute_patch_weights(
    mask: np.ndarray,
    config: Optional[PatchConfig] = None
) -> np.ndarray:
    """
    Precompute sampling weights for all patches in an image.

    This can be stored alongside images for efficient training.

    Args:
        mask: Binary mask of shape (H, W)
        config: PatchConfig object

    Returns:
        Weight map of shape (n_rows, n_cols)
    """
    config = config or PatchConfig()
    extractor = PatchExtractor(config)

    h, w = mask.shape
    patch_size = config.patch_size
    stride = config.stride

    n_rows = (h - patch_size) // stride + 1
    n_cols = (w - patch_size) // stride + 1

    weight_map = np.zeros((n_rows, n_cols), dtype=np.float32)
    boundary_map = extractor.compute_boundary_map(mask)

    for i in range(n_rows):
        for j in range(n_cols):
            y = i * stride
            x = j * stride

            mask_patch = mask[y:y + patch_size, x:x + patch_size]
            boundary_patch = boundary_map[y:y + patch_size, x:x + patch_size]

            fg_ratio = mask_patch.mean()
            has_boundary = boundary_patch.max() > 0

            weight_map[i, j] = extractor.get_patch_weight(fg_ratio, has_boundary)

    return weight_map
