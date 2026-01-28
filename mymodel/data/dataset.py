"""
Dataset classes for Kidney Histopathology Segmentation.

Provides PyTorch Dataset implementations with:
- On-the-fly patch extraction
- Text embedding loading
- Augmentation support
- Class and stain metadata
"""

import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from .patch_extractor import OnlinePatchExtractor, PatchConfig
from .augmentations import get_augmentation_pipeline


# Mapping from stain folder names to stain IDs
STAIN_TO_ID = {
    'HE': 0,
    'PAS': 1,
    'SIL': 2,
    'TRI': 3,
}

# Mapping from class folder names to task IDs
CLASS_TO_ID = {
    'dt': 0,
    'pt': 1,
    'cap': 2,
    'tuft': 3,
    'art': 4,
    'ptc': 5,
}

# Full class names for reference
CLASS_NAMES = {
    0: 'Distal Tubular',
    1: 'Proximal Tubular',
    2: 'Glomerular Unit',
    3: 'Glomerular Tuft',
    4: 'Arteries',
    5: 'Peritubular Capillaries',
}

# Scale IDs for each class
CLASS_SCALES = {
    0: 1,  # DT: 10x
    1: 1,  # PT: 10x
    2: 0,  # CAP: 5x
    3: 0,  # TUFT: 5x
    4: 1,  # ART: 10x
    5: 3,  # PTC: 40x
}


class KidneySegmentationDataset(Dataset):
    """
    Dataset for kidney histopathology segmentation.

    Loads images and masks, extracts patches on-the-fly, and provides
    text embeddings for text-guided segmentation.
    """

    def __init__(
        self,
        csv_path: str,
        embeddings_path: str,
        mode: str = 'train',
        patch_size: int = 512,
        patches_per_image: int = 4,
        transform: Optional[Any] = None,
        use_online_extraction: bool = True,
    ):
        """
        Initialize dataset.

        Args:
            csv_path: Path to CSV file with image/mask paths
            embeddings_path: Path to embedding_lookup.pt file
            mode: 'train' or 'val'
            patch_size: Size of patches to extract
            patches_per_image: Number of patches per image (for training)
            transform: Albumentations transform pipeline
            use_online_extraction: Whether to extract patches on-the-fly
        """
        self.csv_path = csv_path
        self.mode = mode
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.use_online_extraction = use_online_extraction

        # Load data manifest
        self.df = pd.read_csv(csv_path, sep='\t')

        # Parse class and stain from paths
        self._parse_metadata()

        # Load text embeddings
        self.embeddings_data = torch.load(embeddings_path)
        self.embedding_lookup = self.embeddings_data['embedding_lookup']
        self.valid_combinations = self.embeddings_data['valid_combinations']

        # Set up transforms
        if transform is None:
            self.transform = get_augmentation_pipeline(mode, patch_size)
        else:
            self.transform = transform

        # Set up patch extractor
        if use_online_extraction:
            config = PatchConfig(
                patch_size=patch_size,
                num_patches_per_image=patches_per_image
            )
            self.patch_extractor = OnlinePatchExtractor(config)

        # For validation, pre-compute patch locations
        if mode == 'val' and not use_online_extraction:
            self._precompute_val_patches()

    def _parse_metadata(self):
        """Parse class and stain information from paths."""
        self.class_ids = []
        self.stain_ids = []
        self.scale_ids = []

        for idx, row in self.df.iterrows():
            # Extract class from folder name (e.g., "1_0_1_dt" -> "dt")
            path_parts = row['image_path'].split('/')
            for part in path_parts:
                if part.startswith('1_'):
                    # Format: 1_X_Y_classname
                    class_name = part.split('_')[-1].lower()
                    break

            # Extract stain from folder name (e.g., "HE", "PAS", etc.)
            stain_name = None
            for part in path_parts:
                if part.upper() in STAIN_TO_ID:
                    stain_name = part.upper()
                    break

            class_id = CLASS_TO_ID.get(class_name, 0)
            stain_id = STAIN_TO_ID.get(stain_name, 1)  # Default to PAS
            scale_id = CLASS_SCALES.get(class_id, 1)

            self.class_ids.append(class_id)
            self.stain_ids.append(stain_id)
            self.scale_ids.append(scale_id)

        self.df['class_id'] = self.class_ids
        self.df['stain_id'] = self.stain_ids
        self.df['scale_id'] = self.scale_ids

    def _precompute_val_patches(self):
        """Pre-compute patch locations for validation (deterministic)."""
        # For validation, use center crop or grid patches
        self.val_patch_indices = []

        for idx in range(len(self.df)):
            # Store (image_idx, patch_idx) tuples
            self.val_patch_indices.append((idx, 0))  # Center patch

    def __len__(self) -> int:
        if self.mode == 'train':
            return len(self.df) * self.patches_per_image
        else:
            return len(self.df)

    def _load_image_and_mask(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Load image and mask from disk."""
        row = self.df.iloc[idx]

        # Load image
        image = Image.open(row['image_path']).convert('RGB')
        image = np.array(image)

        # Load mask
        mask = Image.open(row['label_path']).convert('L')
        mask = np.array(mask)

        # Binarize mask
        mask = (mask > 127).astype(np.float32)

        return image, mask

    def _extract_patch(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract a patch from image and mask."""
        if self.use_online_extraction:
            img_patch, mask_patch, _ = self.patch_extractor.get_random_patch(
                image, mask
            )
        else:
            # Center crop for validation
            h, w = image.shape[:2]
            ps = self.patch_size
            y = (h - ps) // 2
            x = (w - ps) // 2
            img_patch = image[y:y+ps, x:x+ps]
            mask_patch = mask[y:y+ps, x:x+ps]

        return img_patch, mask_patch

    def _get_text_embedding(
        self,
        class_id: int,
        stain_id: int
    ) -> torch.Tensor:
        """Get text embedding for class-stain combination."""
        # Check if combination is valid
        if self.valid_combinations[class_id, stain_id]:
            return self.embedding_lookup[class_id, stain_id]
        else:
            # Fallback to class mean across all stains
            valid_stains = self.valid_combinations[class_id]
            if valid_stains.any():
                valid_embeddings = self.embedding_lookup[class_id, valid_stains]
                return valid_embeddings.mean(dim=0)
            else:
                # Should not happen, return zeros
                return torch.zeros(512)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.

        Returns:
            Dictionary with:
                - image: [3, H, W] tensor
                - mask: [1, H, W] tensor
                - text_embedding: [512] tensor
                - class_id: scalar tensor
                - stain_id: scalar tensor
                - scale_id: scalar tensor
        """
        # Map index to image index
        if self.mode == 'train':
            img_idx = index // self.patches_per_image
        else:
            img_idx = index

        # Load image and mask
        image, mask = self._load_image_and_mask(img_idx)

        # Extract patch
        if image.shape[0] > self.patch_size or image.shape[1] > self.patch_size:
            image, mask = self._extract_patch(image, mask)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

        # Ensure mask has channel dimension
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)

        # Get metadata
        class_id = self.class_ids[img_idx]
        stain_id = self.stain_ids[img_idx]
        scale_id = self.scale_ids[img_idx]

        # Get text embedding
        text_embedding = self._get_text_embedding(class_id, stain_id)

        return {
            'image': image,
            'mask': mask.float(),
            'text_embedding': text_embedding,
            'class_id': torch.tensor(class_id, dtype=torch.long),
            'stain_id': torch.tensor(stain_id, dtype=torch.long),
            'scale_id': torch.tensor(scale_id, dtype=torch.long),
        }

    def get_class_distribution(self) -> Dict[int, int]:
        """Get distribution of classes in dataset."""
        from collections import Counter
        return dict(Counter(self.class_ids))

    def get_stain_distribution(self) -> Dict[int, int]:
        """Get distribution of stains in dataset."""
        from collections import Counter
        return dict(Counter(self.stain_ids))


class PatchDataset(Dataset):
    """
    Dataset that works with pre-extracted patches.

    Use this when patches are already extracted and stored on disk.
    """

    def __init__(
        self,
        patch_dir: str,
        embeddings_path: str,
        mode: str = 'train',
        transform: Optional[Any] = None,
    ):
        """
        Initialize dataset.

        Args:
            patch_dir: Directory containing extracted patches
            embeddings_path: Path to embedding_lookup.pt file
            mode: 'train' or 'val'
            transform: Albumentations transform pipeline
        """
        self.patch_dir = Path(patch_dir)
        self.mode = mode

        # Find all patches
        self.patches = self._find_patches()

        # Load embeddings
        self.embeddings_data = torch.load(embeddings_path)
        self.embedding_lookup = self.embeddings_data['embedding_lookup']
        self.valid_combinations = self.embeddings_data['valid_combinations']

        # Set up transforms
        if transform is None:
            self.transform = get_augmentation_pipeline(mode)
        else:
            self.transform = transform

    def _find_patches(self) -> List[Dict[str, Any]]:
        """Find all patch files and parse metadata."""
        patches = []

        for img_path in self.patch_dir.glob('**/*_image.png'):
            # Parse metadata from filename
            # Expected format: classid_stainid_imgidx_patchidx_image.png
            name = img_path.stem.replace('_image', '')
            parts = name.split('_')

            if len(parts) >= 4:
                class_id = int(parts[0])
                stain_id = int(parts[1])
            else:
                class_id = 0
                stain_id = 1

            mask_path = img_path.parent / f"{name}_mask.png"

            if mask_path.exists():
                patches.append({
                    'image_path': str(img_path),
                    'mask_path': str(mask_path),
                    'class_id': class_id,
                    'stain_id': stain_id,
                    'scale_id': CLASS_SCALES.get(class_id, 1),
                })

        return patches

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        patch_info = self.patches[index]

        # Load image and mask
        image = np.array(Image.open(patch_info['image_path']).convert('RGB'))
        mask = np.array(Image.open(patch_info['mask_path']).convert('L'))
        mask = (mask > 127).astype(np.float32)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

        if mask.dim() == 2:
            mask = mask.unsqueeze(0)

        # Get text embedding
        class_id = patch_info['class_id']
        stain_id = patch_info['stain_id']

        if self.valid_combinations[class_id, stain_id]:
            text_embedding = self.embedding_lookup[class_id, stain_id]
        else:
            valid_stains = self.valid_combinations[class_id]
            text_embedding = self.embedding_lookup[class_id, valid_stains].mean(dim=0)

        return {
            'image': image,
            'mask': mask.float(),
            'text_embedding': text_embedding,
            'class_id': torch.tensor(class_id, dtype=torch.long),
            'stain_id': torch.tensor(stain_id, dtype=torch.long),
            'scale_id': torch.tensor(patch_info['scale_id'], dtype=torch.long),
        }


def create_dataloaders(
    train_csv: str,
    val_csv: str,
    embeddings_path: str,
    batch_size: int = 16,
    patch_size: int = 512,
    patches_per_image: int = 4,
    num_workers: int = 4,
    use_stratified_sampler: bool = True,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train and validation dataloaders.

    Args:
        train_csv: Path to training CSV
        val_csv: Path to validation CSV
        embeddings_path: Path to embedding_lookup.pt
        batch_size: Batch size
        patch_size: Patch size
        patches_per_image: Patches per image for training
        num_workers: Number of data loading workers
        use_stratified_sampler: Whether to use stratified batch sampler

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create datasets
    train_dataset = KidneySegmentationDataset(
        csv_path=train_csv,
        embeddings_path=embeddings_path,
        mode='train',
        patch_size=patch_size,
        patches_per_image=patches_per_image,
    )

    val_dataset = KidneySegmentationDataset(
        csv_path=val_csv,
        embeddings_path=embeddings_path,
        mode='val',
        patch_size=patch_size,
        patches_per_image=1,
        use_online_extraction=False,
    )

    # Create samplers
    if use_stratified_sampler:
        from .sampler import StratifiedBatchSampler
        train_sampler = StratifiedBatchSampler(
            train_dataset,
            batch_size=batch_size,
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader
