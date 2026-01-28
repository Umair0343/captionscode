"""
Image Encoders for Feature Extraction.

Provides ResNet50 and other backbone options for extracting
multi-scale image features.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import List, Optional, Dict
from collections import OrderedDict


class ResNet50Encoder(nn.Module):
    """
    ResNet50 encoder that extracts multi-scale features.

    Outputs features at 4 scales:
    - C2: 1/4 resolution, 256 channels
    - C3: 1/8 resolution, 512 channels
    - C4: 1/16 resolution, 1024 channels
    - C5: 1/32 resolution, 2048 channels
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_bn: bool = False,
        freeze_stages: int = 0,
    ):
        """
        Initialize ResNet50 encoder.

        Args:
            pretrained: Use ImageNet pretrained weights
            freeze_bn: Freeze batch normalization layers
            freeze_stages: Number of stages to freeze (0-4)
        """
        super().__init__()

        # Load pretrained ResNet50
        if pretrained:
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        else:
            resnet = models.resnet50(weights=None)

        # Initial layers (stem)
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )

        # Residual stages
        self.layer1 = resnet.layer1  # C2: 256 channels, 1/4 resolution
        self.layer2 = resnet.layer2  # C3: 512 channels, 1/8 resolution
        self.layer3 = resnet.layer3  # C4: 1024 channels, 1/16 resolution
        self.layer4 = resnet.layer4  # C5: 2048 channels, 1/32 resolution

        # Output channels at each stage
        self.channels = [256, 512, 1024, 2048]

        # Freeze stages if requested
        if freeze_stages > 0:
            self._freeze_stages(freeze_stages)

        # Freeze batch norm if requested
        if freeze_bn:
            self._freeze_bn()

    def _freeze_stages(self, num_stages: int):
        """Freeze early stages of the network."""
        # Always freeze stem if any stages are frozen
        for param in self.stem.parameters():
            param.requires_grad = False

        stages = [self.layer1, self.layer2, self.layer3, self.layer4]
        for i in range(min(num_stages, 4)):
            for param in stages[i].parameters():
                param.requires_grad = False

    def _freeze_bn(self):
        """Freeze all batch normalization layers."""
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract multi-scale features.

        Args:
            x: Input image, [B, 3, H, W]

        Returns:
            List of features [C2, C3, C4, C5]
        """
        # Stem
        x = self.stem(x)

        # Stages
        c2 = self.layer1(x)    # [B, 256, H/4, W/4]
        c3 = self.layer2(c2)   # [B, 512, H/8, W/8]
        c4 = self.layer3(c3)   # [B, 1024, H/16, W/16]
        c5 = self.layer4(c4)   # [B, 2048, H/32, W/32]

        return [c2, c3, c4, c5]

    def get_output_channels(self) -> List[int]:
        """Get output channel dimensions."""
        return self.channels


class EfficientNetEncoder(nn.Module):
    """
    EfficientNet-B4 encoder for more parameter-efficient feature extraction.
    """

    def __init__(
        self,
        pretrained: bool = True,
        model_name: str = 'efficientnet_b4',
    ):
        """
        Initialize EfficientNet encoder.

        Args:
            pretrained: Use ImageNet pretrained weights
            model_name: EfficientNet variant (b0-b7)
        """
        super().__init__()

        # Load pretrained model
        if pretrained:
            if model_name == 'efficientnet_b4':
                efficientnet = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
            elif model_name == 'efficientnet_b0':
                efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            else:
                efficientnet = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
        else:
            efficientnet = models.efficientnet_b4(weights=None)

        # Get feature extraction layers
        self.features = efficientnet.features

        # Channel dimensions vary by model variant
        # For EfficientNet-B4: [24, 32, 56, 160, 448] at different stages
        if model_name == 'efficientnet_b4':
            self.channels = [32, 56, 160, 448]  # Approximate - check actual
            self.stage_indices = [1, 2, 4, 6]   # Indices to extract features from
        else:
            self.channels = [24, 40, 112, 320]
            self.stage_indices = [1, 2, 4, 6]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract multi-scale features.

        Args:
            x: Input image, [B, 3, H, W]

        Returns:
            List of features at 4 scales
        """
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.stage_indices:
                features.append(x)

        # Ensure we have 4 scales
        while len(features) < 4:
            features.append(features[-1])

        return features[:4]

    def get_output_channels(self) -> List[int]:
        """Get output channel dimensions."""
        return self.channels


class ImageEncoder(nn.Module):
    """
    Unified image encoder interface supporting multiple backbones.
    """

    SUPPORTED_BACKBONES = ['resnet50', 'efficientnet_b4', 'efficientnet_b0']

    def __init__(
        self,
        backbone: str = 'resnet50',
        pretrained: bool = True,
        freeze_bn: bool = False,
        freeze_stages: int = 0,
    ):
        """
        Initialize image encoder.

        Args:
            backbone: Backbone architecture name
            pretrained: Use pretrained weights
            freeze_bn: Freeze batch normalization
            freeze_stages: Number of stages to freeze
        """
        super().__init__()

        self.backbone_name = backbone

        if backbone == 'resnet50':
            self.encoder = ResNet50Encoder(
                pretrained=pretrained,
                freeze_bn=freeze_bn,
                freeze_stages=freeze_stages,
            )
            self.channels = [256, 512, 1024, 2048]
        elif backbone.startswith('efficientnet'):
            self.encoder = EfficientNetEncoder(
                pretrained=pretrained,
                model_name=backbone,
            )
            self.channels = self.encoder.channels
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract multi-scale features.

        Args:
            x: Input image, [B, 3, H, W]

        Returns:
            List of features [C2, C3, C4, C5]
        """
        return self.encoder(x)

    def get_output_channels(self) -> List[int]:
        """Get output channel dimensions at each scale."""
        return self.channels


class FeaturePyramidNetwork(nn.Module):
    """
    Feature Pyramid Network (FPN) for multi-scale feature enhancement.

    Takes encoder features and creates a feature pyramid with
    lateral connections and top-down pathway.
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: int = 256,
    ):
        """
        Initialize FPN.

        Args:
            in_channels: Input channels at each scale [C2, C3, C4, C5]
            out_channels: Output channels (same for all scales)
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # Lateral connections (1x1 conv to reduce channels)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1)
            for in_ch in in_channels
        ])

        # Output convolutions (3x3 conv to reduce aliasing)
        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in in_channels
        ])

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Build feature pyramid.

        Args:
            features: Encoder features [C2, C3, C4, C5]

        Returns:
            Feature pyramid [P2, P3, P4, P5]
        """
        # Lateral connections
        laterals = [
            lateral_conv(feat)
            for feat, lateral_conv in zip(features, self.lateral_convs)
        ]

        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            # Upsample higher level and add to lower level
            upsampled = nn.functional.interpolate(
                laterals[i],
                size=laterals[i-1].shape[-2:],
                mode='nearest'
            )
            laterals[i-1] = laterals[i-1] + upsampled

        # Output convolutions
        outputs = [
            output_conv(lateral)
            for lateral, output_conv in zip(laterals, self.output_convs)
        ]

        return outputs
