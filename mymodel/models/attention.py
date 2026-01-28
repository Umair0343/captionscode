"""
Cross-Attention Modules for Text-Guided Segmentation.

This module implements various attention mechanisms for fusing
image features with text/token embeddings:
- CrossAttentionBlock: Standard cross-attention
- SpatialCrossAttention: Efficient spatial cross-attention
- MultiScaleCrossAttention: Cross-attention at multiple scales
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


class CrossAttentionBlock(nn.Module):
    """
    Cross-attention block for fusing image and text features.

    Image features serve as Query.
    Text/token embeddings serve as Key and Value.

    This enables the model to attend to image regions based on
    the text conditioning (which class to segment).
    """

    def __init__(
        self,
        img_dim: int,
        text_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_conv_proj: bool = True,
    ):
        """
        Initialize cross-attention block.

        Args:
            img_dim: Image feature dimension (channels)
            text_dim: Text embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_conv_proj: Use 1x1 conv for image projection (preserves spatial)
        """
        super().__init__()

        self.img_dim = img_dim
        self.text_dim = text_dim
        self.num_heads = num_heads
        self.head_dim = img_dim // num_heads

        assert img_dim % num_heads == 0, "img_dim must be divisible by num_heads"

        # Image projection (Query)
        if use_conv_proj:
            self.img_proj = nn.Conv2d(img_dim, img_dim, 1)
        else:
            self.img_proj = nn.Linear(img_dim, img_dim)
        self.use_conv_proj = use_conv_proj

        # Text projection (Key, Value)
        self.text_to_key = nn.Linear(text_dim, img_dim)
        self.text_to_value = nn.Linear(text_dim, img_dim)

        # Output projection
        self.out_proj = nn.Conv2d(img_dim, img_dim, 1) if use_conv_proj else nn.Linear(img_dim, img_dim)

        # Layer norms
        self.norm1 = nn.LayerNorm(img_dim)
        self.norm2 = nn.LayerNorm(img_dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(img_dim, img_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(img_dim * 4, img_dim),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        img_feat: torch.Tensor,
        text_emb: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply cross-attention.

        Args:
            img_feat: Image features, [B, C, H, W]
            text_emb: Text embedding, [B, D]
            return_attention: Whether to return attention weights

        Returns:
            Tuple of:
                - Enhanced image features, [B, C, H, W]
                - Attention weights (optional), [B, num_heads, H*W, 1]
        """
        B, C, H, W = img_feat.shape

        # Project image features (Query)
        if self.use_conv_proj:
            query = self.img_proj(img_feat)  # [B, C, H, W]
            query = query.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
        else:
            query = img_feat.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
            query = self.img_proj(query)

        # Project text to Key and Value
        key = self.text_to_key(text_emb)      # [B, C]
        value = self.text_to_value(text_emb)  # [B, C]

        # Expand key/value for attention: [B, 1, C]
        key = key.unsqueeze(1)
        value = value.unsqueeze(1)

        # Reshape for multi-head attention
        # Query: [B, H*W, num_heads, head_dim] -> [B, num_heads, H*W, head_dim]
        query = query.view(B, H*W, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # [B, heads, H*W, 1]
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_out = torch.matmul(attn_weights, value)  # [B, heads, H*W, head_dim]

        # Reshape back
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, H*W, C)  # [B, H*W, C]

        # Residual from original image features
        img_flat = img_feat.flatten(2).permute(0, 2, 1)  # [B, H*W, C]

        # First residual + norm
        out = self.norm1(img_flat + self.dropout(attn_out))

        # FFN with residual
        out = self.norm2(out + self.ffn(out))

        # Reshape back to spatial
        out = out.permute(0, 2, 1).view(B, C, H, W)

        if return_attention:
            return out, attn_weights
        return out, None


class SpatialCrossAttention(nn.Module):
    """
    Efficient spatial cross-attention using depthwise convolutions.

    More efficient than full attention for high-resolution features.
    """

    def __init__(
        self,
        img_dim: int,
        text_dim: int,
        reduction: int = 4,
    ):
        """
        Initialize spatial cross-attention.

        Args:
            img_dim: Image feature dimension
            text_dim: Text embedding dimension
            reduction: Channel reduction factor for efficiency
        """
        super().__init__()

        self.img_dim = img_dim
        self.text_dim = text_dim
        reduced_dim = img_dim // reduction

        # Text conditioning branch
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, img_dim),
            nn.LayerNorm(img_dim),
        )

        # Spatial attention computation
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(img_dim * 2, reduced_dim, 1),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_dim, reduced_dim, 3, padding=1, groups=reduced_dim),
            nn.BatchNorm2d(reduced_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_dim, 1, 1),
            nn.Sigmoid(),
        )

        # Channel attention
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(img_dim, reduced_dim),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_dim, img_dim),
            nn.Sigmoid(),
        )

        # Output refinement
        self.refine = nn.Sequential(
            nn.Conv2d(img_dim, img_dim, 3, padding=1),
            nn.BatchNorm2d(img_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        img_feat: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply spatial cross-attention.

        Args:
            img_feat: Image features, [B, C, H, W]
            text_emb: Text embedding, [B, D]

        Returns:
            Enhanced image features, [B, C, H, W]
        """
        B, C, H, W = img_feat.shape

        # Project text and expand spatially
        text_proj = self.text_proj(text_emb)  # [B, C]
        text_spatial = text_proj.view(B, C, 1, 1).expand(-1, -1, H, W)  # [B, C, H, W]

        # Concatenate and compute spatial attention
        combined = torch.cat([img_feat, text_spatial], dim=1)  # [B, 2C, H, W]
        spatial_attn = self.spatial_attn(combined)  # [B, 1, H, W]

        # Apply spatial attention
        attended = img_feat * spatial_attn

        # Channel attention from text
        channel_attn = self.channel_attn(attended)  # [B, C]
        attended = attended * channel_attn.view(B, C, 1, 1)

        # Refine and residual
        out = self.refine(attended) + img_feat

        return out


class MultiScaleCrossAttention(nn.Module):
    """
    Cross-attention applied at multiple scales of the feature pyramid.

    Applies text conditioning at each resolution level of the encoder.
    """

    def __init__(
        self,
        encoder_channels: List[int],
        text_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        """
        Initialize multi-scale cross-attention.

        Args:
            encoder_channels: List of channel dims at each scale [C1, C2, C3, C4]
            text_dim: Text embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()

        self.cross_attn_blocks = nn.ModuleList()

        for ch in encoder_channels:
            # Use full attention for lower resolution, spatial for higher
            if ch >= 512:
                block = CrossAttentionBlock(ch, text_dim, num_heads, dropout)
            else:
                block = SpatialCrossAttention(ch, text_dim)
            self.cross_attn_blocks.append(block)

    def forward(
        self,
        features: List[torch.Tensor],
        text_emb: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Apply cross-attention at each scale.

        Args:
            features: List of image features at different scales
            text_emb: Text embedding, [B, D]

        Returns:
            List of enhanced features at each scale
        """
        enhanced_features = []

        for feat, attn_block in zip(features, self.cross_attn_blocks):
            if isinstance(attn_block, CrossAttentionBlock):
                enhanced, _ = attn_block(feat, text_emb)
            else:
                enhanced = attn_block(feat, text_emb)
            enhanced_features.append(enhanced)

        return enhanced_features


class TextGuidedAttentionGate(nn.Module):
    """
    Attention gate that uses text embedding to modulate skip connections.

    Used in the decoder to selectively pass information from encoder
    based on the text conditioning.
    """

    def __init__(
        self,
        gate_channels: int,
        skip_channels: int,
        text_dim: int = 512,
        inter_channels: Optional[int] = None,
    ):
        """
        Initialize attention gate.

        Args:
            gate_channels: Channels from decoder (gating signal)
            skip_channels: Channels from encoder (skip connection)
            text_dim: Text embedding dimension
            inter_channels: Intermediate channels (default: skip_channels // 2)
        """
        super().__init__()

        inter_channels = inter_channels or skip_channels // 2

        # Gate signal projection
        self.gate_conv = nn.Conv2d(gate_channels, inter_channels, 1)

        # Skip connection projection
        self.skip_conv = nn.Conv2d(skip_channels, inter_channels, 1)

        # Text conditioning
        self.text_proj = nn.Linear(text_dim, inter_channels)

        # Attention computation
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(
        self,
        gate: torch.Tensor,
        skip: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply text-guided attention gating.

        Args:
            gate: Gating signal from decoder, [B, C_g, H, W]
            skip: Skip connection from encoder, [B, C_s, H_s, W_s]
            text_emb: Text embedding, [B, D]

        Returns:
            Gated skip features, [B, C_s, H_s, W_s]
        """
        # Upsample gate if needed
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(gate, size=skip.shape[-2:], mode='bilinear', align_corners=False)

        # Project gate and skip
        gate_proj = self.gate_conv(gate)
        skip_proj = self.skip_conv(skip)

        # Project text and add
        text_proj = self.text_proj(text_emb)
        text_spatial = text_proj.view(text_proj.size(0), -1, 1, 1)

        # Combine all
        combined = self.relu(gate_proj + skip_proj + text_spatial)

        # Compute attention
        attn = self.psi(combined)

        # Apply attention to skip
        return skip * attn


class FeatureModulation(nn.Module):
    """
    Feature modulation using FiLM (Feature-wise Linear Modulation).

    Modulates image features based on text embedding using
    learned scale (gamma) and shift (beta) parameters.
    """

    def __init__(
        self,
        feature_dim: int,
        text_dim: int = 512,
    ):
        """
        Initialize feature modulation.

        Args:
            feature_dim: Dimension of features to modulate
            text_dim: Text embedding dimension
        """
        super().__init__()

        # Generate scale and shift from text
        self.gamma_proj = nn.Linear(text_dim, feature_dim)
        self.beta_proj = nn.Linear(text_dim, feature_dim)

        # Initialize gamma to 1 and beta to 0
        nn.init.ones_(self.gamma_proj.weight)
        nn.init.zeros_(self.gamma_proj.bias)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.zeros_(self.beta_proj.bias)

    def forward(
        self,
        features: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply feature modulation.

        Args:
            features: Image features, [B, C, H, W]
            text_emb: Text embedding, [B, D]

        Returns:
            Modulated features, [B, C, H, W]
        """
        # Compute scale and shift
        gamma = self.gamma_proj(text_emb)  # [B, C]
        beta = self.beta_proj(text_emb)    # [B, C]

        # Reshape for broadcasting
        gamma = gamma.view(-1, gamma.size(-1), 1, 1)
        beta = beta.view(-1, beta.size(-1), 1, 1)

        # Apply modulation: gamma * features + beta
        return gamma * features + beta
