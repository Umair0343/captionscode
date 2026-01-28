"""
Model architecture modules.
"""

from .text_guided_segnet import (
    TextGuidedSegNet,
    TextGuidedSegNetLite,
    create_model,
    count_parameters,
)
from .encoders import (
    ImageEncoder,
    ResNet50Encoder,
    FeaturePyramidNetwork,
)
from .decoders import (
    TextGuidedDecoder,
    LightweightDecoder,
    DecoderBlock,
)
from .tokens import (
    LearnableClassTokens,
    LearnableStainTokens,
    LearnableScaleTokens,
    TokenFusionModule,
    ConditioningModule,
)
from .attention import (
    CrossAttentionBlock,
    SpatialCrossAttention,
    MultiScaleCrossAttention,
    TextGuidedAttentionGate,
    FeatureModulation,
)

__all__ = [
    # Main models
    'TextGuidedSegNet',
    'TextGuidedSegNetLite',
    'create_model',
    'count_parameters',
    # Encoders
    'ImageEncoder',
    'ResNet50Encoder',
    'FeaturePyramidNetwork',
    # Decoders
    'TextGuidedDecoder',
    'LightweightDecoder',
    'DecoderBlock',
    # Tokens
    'LearnableClassTokens',
    'LearnableStainTokens',
    'LearnableScaleTokens',
    'TokenFusionModule',
    'ConditioningModule',
    # Attention
    'CrossAttentionBlock',
    'SpatialCrossAttention',
    'MultiScaleCrossAttention',
    'TextGuidedAttentionGate',
    'FeatureModulation',
]
