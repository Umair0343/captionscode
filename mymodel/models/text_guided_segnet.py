"""
Text-Guided Segmentation Network (TextGuidedSegNet).

Main model architecture that combines:
- ResNet50 image encoder
- Learnable class, stain, and scale tokens
- CLIP text embeddings
- Cross-attention fusion
- UNet decoder with deep supervision

Designed for PARTIAL LABELING scenarios where:
- Multiple structures may be present in an image
- Only ONE class is annotated (others are background)
- Text/token conditioning guides which class to segment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .encoders import ImageEncoder
from .decoders import TextGuidedDecoder
from .tokens import ConditioningModule
from .attention import MultiScaleCrossAttention


class TextGuidedSegNet(nn.Module):
    """
    Text-Guided Segmentation Network.

    Architecture:
    1. Image Encoder (ResNet50) -> Multi-scale features [C2, C3, C4, C5]
    2. Conditioning Module:
       - CLIP text embeddings
       - Learnable class tokens (CRITICAL for partial labeling)
       - Learnable stain tokens
       - Learnable scale tokens
       - Fusion via self-attention
    3. Multi-scale cross-attention between image features and conditioning
    4. UNet decoder with skip connections and deep supervision
    """

    def __init__(
        self,
        # Encoder settings
        backbone: str = 'resnet50',
        pretrained: bool = True,
        freeze_encoder_bn: bool = False,
        freeze_encoder_stages: int = 0,

        # Token settings
        num_classes: int = 6,
        num_stains: int = 4,
        num_scales: int = 3,
        token_dim: int = 256,
        use_scale_tokens: bool = False,  # Disabled by default to reduce overfitting
        use_stain_tokens: bool = False,  # Disabled - text embeddings contain stain info

        # Text embedding settings
        text_embed_dim: int = 512,

        # Decoder settings
        decoder_channels: List[int] = [256, 128, 64, 32],
        use_deep_supervision: bool = True,

        # General settings
        dropout: float = 0.1,
    ):
        """
        Initialize TextGuidedSegNet.

        Args:
            backbone: Image encoder backbone
            pretrained: Use pretrained encoder weights
            freeze_encoder_bn: Freeze encoder batch normalization
            freeze_encoder_stages: Number of encoder stages to freeze
            num_classes: Number of segmentation classes
            num_stains: Number of stain types
            num_scales: Number of magnification scales
            token_dim: Dimension of learnable tokens
            use_scale_tokens: Whether to use learnable scale tokens (disabled by default)
            use_stain_tokens: Whether to use learnable stain tokens
            text_embed_dim: Dimension of CLIP text embeddings
            decoder_channels: Decoder channel progression
            use_deep_supervision: Enable deep supervision
            dropout: Dropout rate
        """
        super().__init__()

        self.num_classes = num_classes
        self.use_deep_supervision = use_deep_supervision

        # Image encoder
        self.encoder = ImageEncoder(
            backbone=backbone,
            pretrained=pretrained,
            freeze_bn=freeze_encoder_bn,
            freeze_stages=freeze_encoder_stages,
        )
        encoder_channels = self.encoder.get_output_channels()

        # Conditioning module (text + class + optional stain/scale tokens)
        self.conditioning = ConditioningModule(
            num_classes=num_classes,
            num_stains=num_stains,
            num_scales=num_scales,
            text_dim=text_embed_dim,
            token_dim=token_dim,
            output_dim=text_embed_dim,
            dropout=dropout,
            use_scale_tokens=use_scale_tokens,
            use_stain_tokens=use_stain_tokens,
        )

        # Multi-scale cross-attention
        self.cross_attention = MultiScaleCrossAttention(
            encoder_channels=encoder_channels,
            text_dim=text_embed_dim,
            num_heads=8,
            dropout=dropout,
        )

        # Decoder
        self.decoder = TextGuidedDecoder(
            encoder_channels=encoder_channels,
            text_dim=text_embed_dim,
            decoder_channels=decoder_channels,
            num_classes=1,  # Binary segmentation per class
            use_deep_supervision=use_deep_supervision,
            dropout=dropout,
        )

    def forward(
        self,
        image: torch.Tensor,
        text_embedding: torch.Tensor,
        class_id: torch.Tensor,
        stain_id: torch.Tensor,
        scale_id: torch.Tensor,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            image: Input image, [B, 3, H, W]
            text_embedding: CLIP text embedding, [B, 512]
            class_id: Class IDs for each sample, [B]
            stain_id: Stain IDs for each sample, [B]
            scale_id: Scale IDs for each sample, [B]
            return_features: Whether to return intermediate features

        Returns:
            Dictionary with:
                - 'pred': Main prediction, [B, 1, H, W]
                - 'deep_1', 'deep_2', 'deep_3': Deep supervision outputs (if enabled)
                - 'conditioning': Fused conditioning embedding (if return_features)
                - 'features': Encoder features (if return_features)
        """
        # 1. Extract image features
        features = self.encoder(image)  # [C2, C3, C4, C5]

        # 2. Generate conditioning embedding
        conditioning = self.conditioning(
            text_embedding=text_embedding,
            class_ids=class_id,
            stain_ids=stain_id,
            scale_ids=scale_id,
        )  # [B, text_embed_dim]

        # 3. Apply cross-attention at multiple scales
        enhanced_features = self.cross_attention(features, conditioning)

        # 4. Decode to segmentation mask
        outputs = self.decoder(
            enhanced_features,
            conditioning,
            return_deep_supervision=self.use_deep_supervision,
        )

        if return_features:
            outputs['conditioning'] = conditioning
            outputs['features'] = features

        return outputs

    def get_class_discrimination_loss(
        self,
        class_ids: torch.Tensor,
        temperature: float = 0.1
    ) -> torch.Tensor:
        """
        Get auxiliary loss for discriminative class tokens.

        This loss encourages class tokens to be distinct from each other,
        which is important for partial labeling scenarios.

        Args:
            class_ids: Batch of class IDs
            temperature: Temperature for contrastive loss

        Returns:
            Scalar loss value
        """
        return self.conditioning.get_class_discrimination_loss(class_ids, temperature)

    def freeze_encoder(self):
        """Freeze the image encoder for fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        """Unfreeze the image encoder."""
        for param in self.encoder.parameters():
            param.requires_grad = True

    def get_encoder_params(self):
        """Get encoder parameters (for differential learning rates)."""
        return self.encoder.parameters()

    def get_decoder_params(self):
        """Get decoder parameters."""
        return self.decoder.parameters()

    def get_conditioning_params(self):
        """Get conditioning module parameters."""
        return self.conditioning.parameters()


class TextGuidedSegNetLite(nn.Module):
    """
    Lightweight version of TextGuidedSegNet for faster inference.

    Uses simpler attention mechanisms and fewer decoder stages.
    """

    def __init__(
        self,
        backbone: str = 'resnet50',
        pretrained: bool = True,
        num_classes: int = 6,
        num_stains: int = 4,
        num_scales: int = 3,
        text_embed_dim: int = 512,
        hidden_dim: int = 128,
    ):
        """Initialize lightweight model."""
        super().__init__()

        from .decoders import LightweightDecoder

        self.encoder = ImageEncoder(backbone=backbone, pretrained=pretrained)
        encoder_channels = self.encoder.get_output_channels()

        self.conditioning = ConditioningModule(
            num_classes=num_classes,
            num_stains=num_stains,
            num_scales=num_scales,
            text_dim=text_embed_dim,
            token_dim=hidden_dim,
            output_dim=text_embed_dim,
        )

        self.decoder = LightweightDecoder(
            encoder_channels=encoder_channels,
            text_dim=text_embed_dim,
            hidden_dim=hidden_dim,
            num_classes=1,
        )

    def forward(
        self,
        image: torch.Tensor,
        text_embedding: torch.Tensor,
        class_id: torch.Tensor,
        stain_id: torch.Tensor,
        scale_id: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        features = self.encoder(image)

        conditioning = self.conditioning(
            text_embedding=text_embedding,
            class_ids=class_id,
            stain_ids=stain_id,
            scale_ids=scale_id,
        )

        outputs = self.decoder(features, conditioning)
        return outputs


def create_model(
    model_type: str = 'default',
    **kwargs
) -> nn.Module:
    """
    Factory function to create model.

    Args:
        model_type: 'default' or 'lite'
        **kwargs: Model arguments

    Returns:
        Model instance
    """
    if model_type == 'default':
        return TextGuidedSegNet(**kwargs)
    elif model_type == 'lite':
        return TextGuidedSegNetLite(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters.

    Args:
        model: Model instance

    Returns:
        Dictionary with parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable,
    }
