"""
Learnable Token Embeddings for Text-Guided Segmentation.

This module provides learnable tokens for:
- Class tokens: Discriminative embeddings for each anatomical structure
- Stain tokens: Stain-specific appearance information
- Scale tokens: Magnification-aware features

IMPORTANT: Since the data is PARTIALLY LABELED (one class annotated per image,
other structures treated as background), the class tokens are critical for
telling the model WHICH specific class to segment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class LearnableClassTokens(nn.Module):
    """
    Learnable class-specific tokens for discriminative segmentation.

    These tokens are CRITICAL for partial labeling scenarios:
    - Each image may contain multiple anatomical structures
    - Only ONE class is annotated (others are background)
    - The class token tells the model which structure to segment

    The tokens learn class-specific semantic features that complement
    the text embeddings from CLIP.
    """

    def __init__(
        self,
        num_classes: int = 6,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ):
        """
        Initialize learnable class tokens.

        Args:
            num_classes: Number of classes (6 for kidney dataset)
            embed_dim: Dimension of token embeddings
            dropout: Dropout rate
        """
        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = embed_dim

        # Learnable token embeddings for each class
        # Initialize with small random values for stable training
        self.class_tokens = nn.Parameter(
            torch.randn(num_classes, embed_dim) * 0.02
        )

        # MLP to process tokens (adds capacity for learning complex patterns)
        self.token_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Projection head for contrastive learning (optional auxiliary loss)
        self.contrast_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim // 2),
        )

    def forward(self, class_ids: torch.Tensor) -> torch.Tensor:
        """
        Get token embeddings for given class IDs.

        Args:
            class_ids: Tensor of class IDs, shape [B]

        Returns:
            Token embeddings, shape [B, embed_dim]
        """
        # Index into learnable tokens
        tokens = self.class_tokens[class_ids]  # [B, embed_dim]

        # Process through MLP
        tokens = self.token_mlp(tokens)  # [B, embed_dim]

        return tokens

    def get_all_tokens(self) -> torch.Tensor:
        """Get all class tokens (for visualization or analysis)."""
        all_ids = torch.arange(self.num_classes, device=self.class_tokens.device)
        return self.forward(all_ids)

    def get_contrastive_features(self, class_ids: torch.Tensor) -> torch.Tensor:
        """Get projected features for contrastive loss."""
        tokens = self.forward(class_ids)
        return self.contrast_proj(tokens)

    def compute_class_discrimination_loss(
        self,
        class_ids: torch.Tensor,
        temperature: float = 0.1
    ) -> torch.Tensor:
        """
        Compute contrastive loss to make class tokens discriminative.

        This is an auxiliary loss that encourages:
        - Same class tokens to be similar
        - Different class tokens to be dissimilar

        Args:
            class_ids: Batch of class IDs, shape [B]
            temperature: Temperature for contrastive loss

        Returns:
            Scalar loss value
        """
        # Get projected features
        features = self.get_contrastive_features(class_ids)  # [B, D]
        features = F.normalize(features, dim=-1)

        # Compute similarity matrix
        sim_matrix = torch.matmul(features, features.T) / temperature  # [B, B]

        # Create labels (same class = positive pair)
        labels = class_ids.unsqueeze(0) == class_ids.unsqueeze(1)  # [B, B]
        labels = labels.float()

        # Mask out diagonal (self-similarity)
        mask = torch.eye(len(class_ids), device=class_ids.device).bool()
        labels = labels.masked_fill(mask, 0)

        # Count positive pairs
        num_positives = labels.sum(dim=1)
        has_positives = num_positives > 0

        if not has_positives.any():
            return torch.tensor(0.0, device=class_ids.device)

        # Compute InfoNCE-style loss
        exp_sim = torch.exp(sim_matrix)
        exp_sim = exp_sim.masked_fill(mask, 0)  # Remove diagonal

        # Log-sum-exp for denominator
        log_sum_exp = torch.log(exp_sim.sum(dim=1) + 1e-8)

        # Positive term
        pos_sim = (sim_matrix * labels).sum(dim=1)
        pos_sim = pos_sim / (num_positives + 1e-8)

        # Loss (only for samples with positive pairs)
        loss = -pos_sim + log_sum_exp
        loss = loss[has_positives].mean()

        return loss


class LearnableStainTokens(nn.Module):
    """
    Learnable stain-specific tokens.

    Different stains (HE, PAS, Silver, Trichrome) highlight different
    tissue components. These tokens help the model understand stain-specific
    appearance variations.
    """

    def __init__(
        self,
        num_stains: int = 4,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ):
        """
        Initialize learnable stain tokens.

        Args:
            num_stains: Number of stains (4: HE, PAS, SIL, TRI)
            embed_dim: Dimension of token embeddings
            dropout: Dropout rate
        """
        super().__init__()

        self.num_stains = num_stains
        self.embed_dim = embed_dim

        # Learnable stain embeddings
        self.stain_tokens = nn.Parameter(
            torch.randn(num_stains, embed_dim) * 0.02
        )

        # MLP for stain token processing
        self.stain_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, stain_ids: torch.Tensor) -> torch.Tensor:
        """
        Get stain token embeddings.

        Args:
            stain_ids: Tensor of stain IDs, shape [B]

        Returns:
            Stain embeddings, shape [B, embed_dim]
        """
        tokens = self.stain_tokens[stain_ids]
        tokens = self.stain_mlp(tokens)
        return tokens


class LearnableScaleTokens(nn.Module):
    """
    Learnable scale/magnification tokens.

    Different magnifications (5x, 10x, 40x) capture different levels of detail:
    - 5x: Larger structures (glomeruli)
    - 10x: Medium structures (tubules, arteries)
    - 40x: Fine structures (capillaries)

    These tokens help the model adapt to different scales.
    """

    def __init__(
        self,
        num_scales: int = 3,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ):
        """
        Initialize learnable scale tokens.

        Args:
            num_scales: Number of scales (3: 5x, 10x, 40x)
            embed_dim: Dimension of token embeddings
            dropout: Dropout rate
        """
        super().__init__()

        self.num_scales = num_scales
        self.embed_dim = embed_dim

        # Map scale_id to index (0->0, 1->1, 3->2)
        self.scale_id_to_idx = {0: 0, 1: 1, 3: 2}

        # Learnable scale embeddings
        self.scale_tokens = nn.Parameter(
            torch.randn(num_scales, embed_dim) * 0.02
        )

        # MLP for scale token processing
        self.scale_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, scale_ids: torch.Tensor) -> torch.Tensor:
        """
        Get scale token embeddings.

        Args:
            scale_ids: Tensor of scale IDs (0, 1, or 3), shape [B]

        Returns:
            Scale embeddings, shape [B, embed_dim]
        """
        # Map scale_ids to indices
        indices = torch.zeros_like(scale_ids)
        indices[scale_ids == 0] = 0  # 5x
        indices[scale_ids == 1] = 1  # 10x
        indices[scale_ids == 3] = 2  # 40x

        tokens = self.scale_tokens[indices]
        tokens = self.scale_mlp(tokens)
        return tokens


class TokenFusionModule(nn.Module):
    """
    Fuses text embeddings with learnable class, stain, and scale tokens.

    This module combines:
    1. CLIP text embeddings (semantic understanding from language)
    2. Learnable class tokens (discriminative class features)
    3. Learnable stain tokens (stain-specific appearance)
    4. Learnable scale tokens (magnification awareness)

    The fusion uses self-attention to learn optimal combinations.
    """

    def __init__(
        self,
        text_dim: int = 512,
        token_dim: int = 256,
        output_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        """
        Initialize token fusion module.

        Args:
            text_dim: Dimension of CLIP text embeddings
            token_dim: Dimension of learnable tokens
            output_dim: Output dimension after fusion
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()

        self.text_dim = text_dim
        self.token_dim = token_dim
        self.output_dim = output_dim

        # Project all inputs to same dimension
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.class_proj = nn.Sequential(
            nn.Linear(token_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.stain_proj = nn.Sequential(
            nn.Linear(token_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.scale_proj = nn.Sequential(
            nn.Linear(token_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Self-attention for fusion
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Post-attention processing
        self.ffn = nn.Sequential(
            nn.Linear(output_dim, output_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 4, output_dim),
        )

        self.norm1 = nn.LayerNorm(output_dim)
        self.norm2 = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

        # Learnable weights for final combination
        self.combination_weights = nn.Parameter(torch.ones(4) / 4)

    def forward(
        self,
        text_embedding: torch.Tensor,
        class_token: torch.Tensor,
        stain_token: torch.Tensor,
        scale_token: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fuse all token embeddings.

        Args:
            text_embedding: CLIP text embedding, [B, text_dim]
            class_token: Class token, [B, token_dim]
            stain_token: Stain token, [B, token_dim]
            scale_token: Scale token, [B, token_dim]

        Returns:
            Tuple of:
                - Fused embedding: [B, output_dim]
                - Attention weights: [B, 4, 4] (for visualization)
        """
        # Project all to same dimension
        text = self.text_proj(text_embedding)    # [B, output_dim]
        cls = self.class_proj(class_token)       # [B, output_dim]
        stain = self.stain_proj(stain_token)     # [B, output_dim]
        scale = self.scale_proj(scale_token)     # [B, output_dim]

        # Stack as sequence for attention: [B, 4, output_dim]
        tokens = torch.stack([text, cls, stain, scale], dim=1)

        # Self-attention fusion
        attn_out, attn_weights = self.fusion_attention(
            tokens, tokens, tokens
        )

        # Residual + norm
        tokens = self.norm1(tokens + self.dropout(attn_out))

        # FFN
        ffn_out = self.ffn(tokens)
        tokens = self.norm2(tokens + self.dropout(ffn_out))

        # Weighted combination of all tokens
        weights = F.softmax(self.combination_weights, dim=0)
        fused = (tokens * weights.view(1, 4, 1)).sum(dim=1)  # [B, output_dim]

        return fused, attn_weights

    def forward_simple(
        self,
        text_embedding: torch.Tensor,
        class_token: torch.Tensor,
        stain_token: torch.Tensor,
        scale_token: torch.Tensor,
    ) -> torch.Tensor:
        """Simple forward without returning attention weights."""
        fused, _ = self.forward(text_embedding, class_token, stain_token, scale_token)
        return fused


class TokenFusionModuleV2(nn.Module):
    """
    Flexible token fusion module that handles variable number of tokens.

    Can work with just text + class tokens, or add stain/scale tokens optionally.
    """

    def __init__(
        self,
        text_dim: int = 512,
        token_dim: int = 256,
        output_dim: int = 512,
        num_tokens: int = 2,  # Minimum: text + class
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.text_dim = text_dim
        self.token_dim = token_dim
        self.output_dim = output_dim
        self.num_tokens = num_tokens

        # Project text to output dim
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Project class token
        self.class_proj = nn.Sequential(
            nn.Linear(token_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Project stain token (optional)
        self.stain_proj = nn.Sequential(
            nn.Linear(token_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Project scale token (optional)
        self.scale_proj = nn.Sequential(
            nn.Linear(token_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Self-attention for fusion
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Post-attention processing
        self.ffn = nn.Sequential(
            nn.Linear(output_dim, output_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 4, output_dim),
        )

        self.norm1 = nn.LayerNorm(output_dim)
        self.norm2 = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

        # Learnable weights for final combination
        self.combination_weights = nn.Parameter(torch.ones(num_tokens) / num_tokens)

    def forward(
        self,
        text_embedding: torch.Tensor,
        class_token: torch.Tensor,
        stain_token: Optional[torch.Tensor] = None,
        scale_token: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fuse token embeddings.

        Args:
            text_embedding: CLIP text embedding, [B, text_dim]
            class_token: Class token, [B, token_dim]
            stain_token: Optional stain token, [B, token_dim]
            scale_token: Optional scale token, [B, token_dim]

        Returns:
            Tuple of (fused_embedding, attention_weights)
        """
        # Project required tokens
        text = self.text_proj(text_embedding)
        cls = self.class_proj(class_token)

        # Build token list
        token_list = [text, cls]

        if stain_token is not None:
            stain = self.stain_proj(stain_token)
            token_list.append(stain)

        if scale_token is not None:
            scale = self.scale_proj(scale_token)
            token_list.append(scale)

        # Stack tokens: [B, num_tokens, output_dim]
        tokens = torch.stack(token_list, dim=1)

        # Self-attention fusion
        attn_out, attn_weights = self.fusion_attention(tokens, tokens, tokens)

        # Residual + norm
        tokens = self.norm1(tokens + self.dropout(attn_out))

        # FFN
        ffn_out = self.ffn(tokens)
        tokens = self.norm2(tokens + self.dropout(ffn_out))

        # Weighted combination
        num_actual_tokens = tokens.size(1)
        weights = F.softmax(self.combination_weights[:num_actual_tokens], dim=0)
        fused = (tokens * weights.view(1, num_actual_tokens, 1)).sum(dim=1)

        return fused, attn_weights

    def forward_simple(
        self,
        text_embedding: torch.Tensor,
        class_token: torch.Tensor,
        stain_token: Optional[torch.Tensor] = None,
        scale_token: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Simple forward without returning attention weights."""
        fused, _ = self.forward(text_embedding, class_token, stain_token, scale_token)
        return fused


class ConditioningModule(nn.Module):
    """
    Complete conditioning module that combines all token types.

    This is a convenience wrapper that creates and manages all token
    embeddings and fusion in one place.
    """

    def __init__(
        self,
        num_classes: int = 6,
        num_stains: int = 4,
        num_scales: int = 3,
        text_dim: int = 512,
        token_dim: int = 256,
        output_dim: int = 512,
        dropout: float = 0.1,
        use_scale_tokens: bool = False,  # Disabled by default
        use_stain_tokens: bool = False,  # Disabled - text embeddings contain stain info
    ):
        """
        Initialize conditioning module.

        Args:
            num_classes: Number of classes
            num_stains: Number of stain types
            num_scales: Number of scale levels
            text_dim: CLIP embedding dimension
            token_dim: Learnable token dimension
            output_dim: Final output dimension
            dropout: Dropout rate
            use_scale_tokens: Whether to use learnable scale tokens
            use_stain_tokens: Whether to use learnable stain tokens
        """
        super().__init__()

        self.use_scale_tokens = use_scale_tokens
        self.use_stain_tokens = use_stain_tokens
        self.token_dim = token_dim

        # Class tokens are always used (critical for partial labeling)
        self.class_tokens = LearnableClassTokens(num_classes, token_dim, dropout)

        # Optional stain tokens
        if use_stain_tokens:
            self.stain_tokens = LearnableStainTokens(num_stains, token_dim, dropout)

        # Optional scale tokens
        if use_scale_tokens:
            self.scale_tokens = LearnableScaleTokens(num_scales, token_dim, dropout)

        # Determine number of tokens for fusion
        num_tokens = 2  # text + class (always)
        if use_stain_tokens:
            num_tokens += 1
        if use_scale_tokens:
            num_tokens += 1

        self.num_tokens = num_tokens

        self.fusion = TokenFusionModuleV2(
            text_dim=text_dim,
            token_dim=token_dim,
            output_dim=output_dim,
            num_tokens=num_tokens,
            dropout=dropout,
        )

    def forward(
        self,
        text_embedding: torch.Tensor,
        class_ids: torch.Tensor,
        stain_ids: torch.Tensor,
        scale_ids: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """
        Generate conditioning embedding.

        Args:
            text_embedding: CLIP text embedding, [B, 512]
            class_ids: Class IDs, [B]
            stain_ids: Stain IDs, [B]
            scale_ids: Scale IDs, [B]
            return_attention: Whether to return attention weights

        Returns:
            Conditioning embedding [B, output_dim], optionally with attention
        """
        # Get class token (always used)
        class_token = self.class_tokens(class_ids)

        # Get optional tokens
        stain_token = self.stain_tokens(stain_ids) if self.use_stain_tokens else None
        scale_token = self.scale_tokens(scale_ids) if self.use_scale_tokens else None

        # Fuse embeddings
        if return_attention:
            return self.fusion(text_embedding, class_token, stain_token, scale_token)
        else:
            return self.fusion.forward_simple(
                text_embedding, class_token, stain_token, scale_token
            )

    def get_class_discrimination_loss(
        self,
        class_ids: torch.Tensor,
        temperature: float = 0.1
    ) -> torch.Tensor:
        """Get auxiliary loss for class token discrimination."""
        return self.class_tokens.compute_class_discrimination_loss(
            class_ids, temperature
        )
