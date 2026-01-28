"""
Decoder with Text-Guided Cross-Attention and Deep Supervision.

Implements a UNet-style decoder with:
- Cross-attention for text conditioning at each scale
- Skip connections with attention gating
- Deep supervision for better gradient flow
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict

from .attention import (
    CrossAttentionBlock,
    SpatialCrossAttention,
    TextGuidedAttentionGate,
    FeatureModulation,
)


class DecoderBlock(nn.Module):
    """
    Single decoder block with upsampling and convolutions.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_attention_gate: bool = True,
        text_dim: int = 512,
    ):
        """
        Initialize decoder block.

        Args:
            in_channels: Input channels from previous decoder stage
            skip_channels: Channels from skip connection
            out_channels: Output channels
            use_attention_gate: Whether to use text-guided attention gate
            text_dim: Text embedding dimension
        """
        super().__init__()

        self.use_attention_gate = use_attention_gate

        # Upsampling
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        # Attention gate for skip connection
        if use_attention_gate:
            self.attention_gate = TextGuidedAttentionGate(
                gate_channels=in_channels,
                skip_channels=skip_channels,
                text_dim=text_dim,
            )

        # Convolution after concatenation
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Feature modulation from text
        self.feature_modulation = FeatureModulation(out_channels, text_dim)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input from previous decoder stage, [B, C_in, H, W]
            skip: Skip connection from encoder, [B, C_skip, 2H, 2W]
            text_emb: Text embedding, [B, D]

        Returns:
            Output features, [B, C_out, 2H, 2W]
        """
        # Upsample
        x = self.upsample(x)

        # Apply attention gate to skip
        if self.use_attention_gate:
            skip = self.attention_gate(x, skip, text_emb)

        # Concatenate
        x = torch.cat([x, skip], dim=1)

        # Convolution
        x = self.conv(x)

        # Feature modulation
        x = self.feature_modulation(x, text_emb)

        return x


class TextGuidedDecoder(nn.Module):
    """
    UNet-style decoder with text-guided cross-attention and deep supervision.

    Features:
    - Cross-attention at each decoder stage
    - Skip connections with attention gating
    - Deep supervision outputs at multiple scales
    - Feature modulation using FiLM
    """

    def __init__(
        self,
        encoder_channels: List[int] = [256, 512, 1024, 2048],
        text_dim: int = 512,
        decoder_channels: List[int] = [256, 128, 64, 32],
        num_classes: int = 1,
        use_deep_supervision: bool = True,
        dropout: float = 0.1,
    ):
        """
        Initialize decoder.

        Args:
            encoder_channels: Channels from encoder [C2, C3, C4, C5]
            text_dim: Text embedding dimension
            decoder_channels: Decoder channel progression
            num_classes: Number of output classes (1 for binary)
            use_deep_supervision: Enable deep supervision
            dropout: Dropout rate
        """
        super().__init__()

        self.use_deep_supervision = use_deep_supervision
        self.num_stages = len(encoder_channels)

        # Cross-attention at the bottleneck (C5)
        self.bottleneck_attention = CrossAttentionBlock(
            img_dim=encoder_channels[-1],
            text_dim=text_dim,
            num_heads=8,
            dropout=dropout,
        )

        # Decoder blocks
        self.decoder_blocks = nn.ModuleList()

        # C5 -> C4
        self.decoder_blocks.append(
            DecoderBlock(
                in_channels=encoder_channels[3],      # 2048
                skip_channels=encoder_channels[2],    # 1024
                out_channels=decoder_channels[0],     # 256
                text_dim=text_dim,
            )
        )

        # C4 -> C3
        self.decoder_blocks.append(
            DecoderBlock(
                in_channels=decoder_channels[0],      # 256
                skip_channels=encoder_channels[1],    # 512
                out_channels=decoder_channels[1],     # 128
                text_dim=text_dim,
            )
        )

        # C3 -> C2
        self.decoder_blocks.append(
            DecoderBlock(
                in_channels=decoder_channels[1],      # 128
                skip_channels=encoder_channels[0],    # 256
                out_channels=decoder_channels[2],     # 64
                text_dim=text_dim,
            )
        )

        # Final upsampling block (to original resolution)
        self.final_upsample = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(decoder_channels[2], decoder_channels[3], 3, padding=1),
            nn.BatchNorm2d(decoder_channels[3]),
            nn.ReLU(inplace=True),
        )

        # Final segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], decoder_channels[3], 3, padding=1),
            nn.BatchNorm2d(decoder_channels[3]),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(decoder_channels[3], num_classes, 1),
        )

        # Deep supervision heads
        if use_deep_supervision:
            self.deep_supervision_heads = nn.ModuleList([
                nn.Conv2d(decoder_channels[0], num_classes, 1),  # 1/8 resolution
                nn.Conv2d(decoder_channels[1], num_classes, 1),  # 1/4 resolution
                nn.Conv2d(decoder_channels[2], num_classes, 1),  # 1/2 resolution (before final upsample)
            ])

    def forward(
        self,
        features: List[torch.Tensor],
        text_emb: torch.Tensor,
        return_deep_supervision: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Decode features to segmentation mask.

        Args:
            features: Encoder features [C2, C3, C4, C5]
            text_emb: Text embedding, [B, D]
            return_deep_supervision: Whether to return deep supervision outputs

        Returns:
            Dictionary with:
                - 'pred': Main prediction, [B, 1, H, W]
                - 'deep_1': Deep supervision at 1/8 (optional)
                - 'deep_2': Deep supervision at 1/4 (optional)
                - 'deep_3': Deep supervision at 1/2 (optional)
        """
        c2, c3, c4, c5 = features

        # Apply cross-attention at bottleneck
        c5, _ = self.bottleneck_attention(c5, text_emb)

        # Decoder path
        deep_outputs = []

        # Stage 1: C5 + C4 -> D1
        d1 = self.decoder_blocks[0](c5, c4, text_emb)
        if self.use_deep_supervision:
            deep_outputs.append(d1)

        # Stage 2: D1 + C3 -> D2
        d2 = self.decoder_blocks[1](d1, c3, text_emb)
        if self.use_deep_supervision:
            deep_outputs.append(d2)

        # Stage 3: D2 + C2 -> D3
        d3 = self.decoder_blocks[2](d2, c2, text_emb)
        if self.use_deep_supervision:
            deep_outputs.append(d3)

        # Final upsampling and prediction
        final = self.final_upsample(d3)
        pred = self.seg_head(final)

        outputs = {'pred': pred}

        # Deep supervision outputs
        if self.use_deep_supervision and return_deep_supervision:
            for i, (feat, head) in enumerate(zip(deep_outputs, self.deep_supervision_heads)):
                # Upsample to original resolution for loss computation
                deep_pred = head(feat)
                deep_pred = F.interpolate(
                    deep_pred,
                    size=pred.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
                outputs[f'deep_{i+1}'] = deep_pred

        return outputs


class LightweightDecoder(nn.Module):
    """
    Lightweight decoder for faster inference.

    Uses fewer parameters while maintaining text conditioning.
    """

    def __init__(
        self,
        encoder_channels: List[int] = [256, 512, 1024, 2048],
        text_dim: int = 512,
        hidden_dim: int = 128,
        num_classes: int = 1,
    ):
        """
        Initialize lightweight decoder.

        Args:
            encoder_channels: Channels from encoder
            text_dim: Text embedding dimension
            hidden_dim: Hidden dimension for decoder
            num_classes: Number of output classes
        """
        super().__init__()

        # Reduce all encoder features to hidden_dim
        self.reduce_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, hidden_dim, 1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
            )
            for ch in encoder_channels
        ])

        # Text-guided spatial attention
        self.spatial_attention = SpatialCrossAttention(
            img_dim=hidden_dim,
            text_dim=text_dim,
        )

        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 4, hidden_dim * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim * 2, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Segmentation head
        self.seg_head = nn.Conv2d(hidden_dim, num_classes, 1)

    def forward(
        self,
        features: List[torch.Tensor],
        text_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Decode features.

        Args:
            features: Encoder features [C2, C3, C4, C5]
            text_emb: Text embedding, [B, D]

        Returns:
            Dictionary with 'pred' key
        """
        # Reduce and upsample all features to C2 resolution
        target_size = features[0].shape[-2:]

        reduced = []
        for feat, conv in zip(features, self.reduce_convs):
            x = conv(feat)
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
            reduced.append(x)

        # Concatenate and fuse
        fused = torch.cat(reduced, dim=1)
        fused = self.fusion(fused)

        # Apply text-guided attention
        fused = self.spatial_attention(fused, text_emb)

        # Upsample to original resolution and predict
        pred = self.seg_head(fused)
        pred = F.interpolate(pred, scale_factor=4, mode='bilinear', align_corners=False)

        return {'pred': pred}


class ASPPDecoder(nn.Module):
    """
    ASPP (Atrous Spatial Pyramid Pooling) decoder with text conditioning.

    Good for capturing multi-scale context.
    """

    def __init__(
        self,
        in_channels: int = 2048,
        text_dim: int = 512,
        out_channels: int = 256,
        num_classes: int = 1,
        atrous_rates: List[int] = [6, 12, 18],
    ):
        """
        Initialize ASPP decoder.

        Args:
            in_channels: Input channels (from encoder bottleneck)
            text_dim: Text embedding dimension
            out_channels: ASPP output channels
            num_classes: Number of output classes
            atrous_rates: Dilation rates for ASPP
        """
        super().__init__()

        # ASPP modules
        modules = []

        # 1x1 convolution
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ))

        # Atrous convolutions
        for rate in atrous_rates:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))

        # Global average pooling
        modules.append(nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ))

        self.aspp = nn.ModuleList(modules)

        # Project concatenated features
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(atrous_rates) + 2), out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

        # Text conditioning
        self.text_modulation = FeatureModulation(out_channels, text_dim)

        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, num_classes, 1),
        )

    def forward(
        self,
        features: List[torch.Tensor],
        text_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Decode features using ASPP.

        Args:
            features: Encoder features (uses last one)
            text_emb: Text embedding, [B, D]

        Returns:
            Dictionary with 'pred' key
        """
        x = features[-1]  # Use bottleneck features
        h, w = x.shape[-2:]

        # Apply ASPP modules
        outputs = []
        for i, module in enumerate(self.aspp):
            if i == len(self.aspp) - 1:  # Global pooling
                out = module(x)
                out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
            else:
                out = module(x)
            outputs.append(out)

        # Concatenate and project
        x = torch.cat(outputs, dim=1)
        x = self.project(x)

        # Text modulation
        x = self.text_modulation(x, text_emb)

        # Predict
        pred = self.seg_head(x)

        # Upsample to original resolution
        pred = F.interpolate(pred, scale_factor=32, mode='bilinear', align_corners=False)

        return {'pred': pred}
