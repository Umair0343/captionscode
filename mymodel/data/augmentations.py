"""
Data Augmentation Pipeline for Histopathology Image Segmentation.

This module provides comprehensive augmentation strategies specifically
designed for histopathology images, including:
- Geometric transformations
- Color/stain augmentations
- Advanced augmentations (cutout, elastic deformation)
"""

import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Dict, Tuple, Optional, Callable
import cv2


def get_train_transforms(
    image_size: int = 512,
    use_stain_augmentation: bool = True,
    use_elastic: bool = True,
    use_cutout: bool = True
) -> A.Compose:
    """
    Get training augmentation pipeline.

    Args:
        image_size: Size of input patches
        use_stain_augmentation: Whether to use color/stain augmentations
        use_elastic: Whether to use elastic deformation
        use_cutout: Whether to use cutout/coarse dropout

    Returns:
        Albumentations Compose transform
    """
    transforms_list = []

    # ========== Geometric Augmentations ==========
    transforms_list.extend([
        # Random 90 degree rotations
        A.RandomRotate90(p=0.5),

        # Horizontal and vertical flips
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),

        # Affine transformations
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.5
        ),

        # Perspective distortion (mild)
        A.Perspective(scale=(0.02, 0.05), p=0.2),
    ])

    # Elastic deformation - simulates tissue deformation
    if use_elastic:
        transforms_list.append(
            A.ElasticTransform(
                alpha=120,
                sigma=120 * 0.05,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.3
            )
        )

    # ========== Color/Stain Augmentations ==========
    if use_stain_augmentation:
        transforms_list.extend([
            # Color jitter - careful with hue for stained images
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,  # Small hue shift to preserve stain identity
                p=0.5
            ),

            # RGB shift
            A.RGBShift(
                r_shift_limit=20,
                g_shift_limit=20,
                b_shift_limit=20,
                p=0.3
            ),

            # Hue Saturation Value
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=20,
                p=0.3
            ),

            # Channel shuffle (rare, for robustness)
            A.ChannelShuffle(p=0.05),

            # Random gamma
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),

            # CLAHE - Contrast Limited Adaptive Histogram Equalization
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.2),
        ])

    # ========== Noise and Blur ==========
    transforms_list.extend([
        # Gaussian noise
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),

        # Gaussian blur
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),

        # Motion blur (simulates movement artifacts)
        A.MotionBlur(blur_limit=5, p=0.1),
    ])

    # ========== Cutout / Dropout ==========
    if use_cutout:
        transforms_list.append(
            A.CoarseDropout(
                max_holes=8,
                max_height=32,
                max_width=32,
                min_holes=2,
                min_height=16,
                min_width=16,
                fill_value=0,
                mask_fill_value=0,  # Also drop corresponding mask regions
                p=0.3
            )
        )

    # ========== Normalization and Tensor Conversion ==========
    transforms_list.extend([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])

    return A.Compose(transforms_list)


def get_val_transforms(image_size: int = 512) -> A.Compose:
    """
    Get validation/test augmentation pipeline.

    Only normalization and tensor conversion, no augmentations.

    Args:
        image_size: Size of input patches

    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_test_time_augmentation_transforms(
    image_size: int = 512
) -> list:
    """
    Get Test Time Augmentation (TTA) transforms.

    Returns multiple transform variants for TTA during inference.

    Args:
        image_size: Size of input patches

    Returns:
        List of transform functions
    """
    base_normalize = A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])

    tta_transforms = [
        # Original
        base_normalize,

        # Horizontal flip
        A.Compose([
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]),

        # Vertical flip
        A.Compose([
            A.VerticalFlip(p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]),

        # 90 degree rotation
        A.Compose([
            A.Rotate(limit=(90, 90), p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]),

        # 180 degree rotation
        A.Compose([
            A.Rotate(limit=(180, 180), p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]),

        # 270 degree rotation
        A.Compose([
            A.Rotate(limit=(270, 270), p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]),
    ]

    return tta_transforms


class StainNormalizer:
    """
    Stain normalization using Macenko method.

    Normalizes H&E stained images to a reference standard to reduce
    inter-laboratory variability.
    """

    def __init__(self):
        # Reference stain vectors (from standard H&E)
        self.HE_ref = np.array([
            [0.5626, 0.2159],
            [0.7201, 0.8012],
            [0.4062, 0.5581]
        ])
        self.max_C_ref = np.array([1.9705, 1.0308])

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize stain colors.

        Args:
            image: RGB image of shape (H, W, 3)

        Returns:
            Stain-normalized image
        """
        try:
            return self._normalize(image)
        except Exception:
            # Return original if normalization fails
            return image

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """Internal normalization logic."""
        # Convert to optical density
        image = image.astype(np.float32) + 1
        OD = -np.log(image / 256.0)

        # Remove background
        OD_flat = OD.reshape(-1, 3)
        mask = np.all(OD_flat > 0.15, axis=1)

        if mask.sum() < 100:
            return (image - 1).astype(np.uint8)

        OD_filtered = OD_flat[mask]

        # SVD to get stain vectors
        _, _, V = np.linalg.svd(OD_filtered, full_matrices=False)
        V = V[:2, :]

        # Project and normalize
        phi = np.arctan2(V[1, :], V[0, :])
        min_phi = np.percentile(phi, 1)
        max_phi = np.percentile(phi, 99)

        v1 = np.array([np.cos(min_phi), np.sin(min_phi)])
        v2 = np.array([np.cos(max_phi), np.sin(max_phi)])

        HE = np.array([v1, v2]).T

        if HE[0, 0] < HE[0, 1]:
            HE = HE[:, [1, 0]]

        # Concentration
        Y = OD_flat.T
        C = np.linalg.lstsq(HE, Y, rcond=None)[0]

        max_C = np.percentile(C, 99, axis=1)
        C = C / max_C[:, None] * self.max_C_ref[:, None]

        # Reconstruct
        OD_norm = self.HE_ref @ C
        OD_norm = OD_norm.T.reshape(OD.shape)

        image_norm = np.exp(-OD_norm) * 256 - 1
        image_norm = np.clip(image_norm, 0, 255).astype(np.uint8)

        return image_norm


class HEDAugmentation:
    """
    Hematoxylin-Eosin-DAB color augmentation.

    Augments histopathology images by modifying the stain concentrations
    in the HED color space.
    """

    def __init__(
        self,
        alpha_range: Tuple[float, float] = (0.7, 1.3),
        beta_range: Tuple[float, float] = (-0.1, 0.1)
    ):
        """
        Args:
            alpha_range: Range for multiplicative factor
            beta_range: Range for additive factor
        """
        self.alpha_range = alpha_range
        self.beta_range = beta_range

        # HED to RGB conversion matrix
        self.hed_to_rgb = np.array([
            [0.644211, 0.716556, 0.266844],
            [0.092789, 0.954111, 0.283111],
            [0.630890, 0.698067, 0.338556]
        ])

        # RGB to HED (pseudo-inverse)
        self.rgb_to_hed = np.linalg.pinv(self.hed_to_rgb)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Apply HED color augmentation.

        Args:
            image: RGB image of shape (H, W, 3)

        Returns:
            Augmented image
        """
        # Convert to float
        img = image.astype(np.float32) / 255.0

        # Convert to optical density
        img = np.clip(img, 1e-6, 1.0)
        OD = -np.log(img)

        # Convert to HED
        OD_flat = OD.reshape(-1, 3)
        HED = OD_flat @ self.rgb_to_hed.T

        # Random augmentation factors
        alpha = np.random.uniform(*self.alpha_range, size=3)
        beta = np.random.uniform(*self.beta_range, size=3)

        # Apply augmentation
        HED_aug = HED * alpha + beta

        # Convert back to RGB
        OD_aug = HED_aug @ self.hed_to_rgb.T
        img_aug = np.exp(-OD_aug)
        img_aug = img_aug.reshape(image.shape)

        # Convert to uint8
        img_aug = np.clip(img_aug * 255, 0, 255).astype(np.uint8)

        return img_aug


class GridMask:
    """
    GridMask augmentation for structured dropout.

    Creates a grid pattern of masked regions.
    """

    def __init__(
        self,
        d_range: Tuple[int, int] = (64, 128),
        ratio: float = 0.4,
        p: float = 0.5
    ):
        """
        Args:
            d_range: Range for grid cell size
            ratio: Ratio of masked area within each cell
            p: Probability of applying augmentation
        """
        self.d_range = d_range
        self.ratio = ratio
        self.p = p

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply GridMask augmentation.

        Args:
            image: RGB image of shape (H, W, 3)
            mask: Binary mask of shape (H, W)

        Returns:
            Tuple of (augmented_image, augmented_mask)
        """
        if np.random.random() > self.p:
            return image, mask

        h, w = image.shape[:2]
        d = np.random.randint(*self.d_range)
        l = int(d * self.ratio)

        # Create grid mask
        grid_mask = np.ones((h, w), dtype=np.float32)

        for i in range(0, h, d):
            for j in range(0, w, d):
                grid_mask[i:min(i+l, h), j:min(j+l, w)] = 0

        # Random offset
        offset_h = np.random.randint(0, d)
        offset_w = np.random.randint(0, d)
        grid_mask = np.roll(grid_mask, offset_h, axis=0)
        grid_mask = np.roll(grid_mask, offset_w, axis=1)

        # Apply mask
        image_aug = image * grid_mask[:, :, np.newaxis]
        mask_aug = mask * grid_mask

        return image_aug.astype(np.uint8), mask_aug


class CopyPasteAugmentation:
    """
    Copy-Paste augmentation for segmentation.

    Copies foreground regions from one image and pastes them onto another.
    """

    def __init__(self, p: float = 0.3):
        self.p = p

    def __call__(
        self,
        image1: np.ndarray,
        mask1: np.ndarray,
        image2: np.ndarray,
        mask2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply copy-paste augmentation.

        Copies foreground from image2/mask2 and pastes onto image1/mask1.

        Args:
            image1: Target RGB image
            mask1: Target binary mask
            image2: Source RGB image
            mask2: Source binary mask

        Returns:
            Tuple of (augmented_image, augmented_mask)
        """
        if np.random.random() > self.p:
            return image1, mask1

        # Get foreground from source
        fg_mask = mask2 > 0.5

        if fg_mask.sum() == 0:
            return image1, mask1

        # Create composite
        image_aug = image1.copy()
        mask_aug = mask1.copy()

        # Paste foreground
        image_aug[fg_mask] = image2[fg_mask]
        mask_aug[fg_mask] = mask2[fg_mask]

        return image_aug, mask_aug


def get_augmentation_pipeline(
    mode: str = 'train',
    image_size: int = 512,
    **kwargs
) -> A.Compose:
    """
    Get augmentation pipeline based on mode.

    Args:
        mode: 'train', 'val', or 'test'
        image_size: Size of input patches
        **kwargs: Additional arguments for train transforms

    Returns:
        Albumentations Compose transform
    """
    if mode == 'train':
        return get_train_transforms(image_size, **kwargs)
    else:
        return get_val_transforms(image_size)
