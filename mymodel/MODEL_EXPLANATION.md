# TextGuidedSegNet: Text-Guided Medical Image Segmentation

## Overview

TextGuidedSegNet is a deep learning architecture designed for **kidney histopathology segmentation** with text-guided attention. The model addresses a critical challenge in medical imaging: **partial labeling**, where only one anatomical structure is annotated per image while other structures are treated as background.

---

## Problem Statement

### Dataset Characteristics
- **Image Size**: 3000×3000 pixels
- **Patch Size**: 512×512 pixels (extracted on-the-fly)
- **Classes**: 6 anatomical structures
- **Stains**: 4 types (HE, PAS, Silver, Trichrome)
- **Scales**: 3 magnifications (5×, 10×, 40×)

### Partial Labeling Challenge
In each image, multiple anatomical structures may be present, but **only ONE class is annotated**. Other structures are labeled as background. This requires the model to:
1. Understand which class to segment (via text/token conditioning)
2. Ignore other structures that are not the target
3. Learn discriminative features for each class

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           TextGuidedSegNet                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   INPUT                           CONDITIONING                               │
│   ─────                           ────────────                               │
│   Image [B,3,512,512]             Text Embedding [B,512] (from CLIP)        │
│         │                         Class ID [B] ──► Learnable Class Token    │
│         │                         Stain ID [B] ──► Learnable Stain Token    │
│         │                         Scale ID [B] ──► Learnable Scale Token    │
│         │                                    │                               │
│         │                                    ▼                               │
│         │                         ┌─────────────────────┐                   │
│         │                         │  Token Fusion       │                   │
│         │                         │  (Self-Attention)   │                   │
│         │                         └──────────┬──────────┘                   │
│         │                                    │                               │
│         ▼                                    │                               │
│   ┌─────────────┐                           │                               │
│   │   ResNet50  │                           │                               │
│   │   Encoder   │                           │                               │
│   └──────┬──────┘                           │                               │
│          │                                   │                               │
│    [C2,C3,C4,C5]                            │                               │
│          │                                   │                               │
│          ▼                                   ▼                               │
│   ┌─────────────────────────────────────────────────────┐                   │
│   │           Multi-Scale Cross-Attention                │                   │
│   │   ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐               │                   │
│   │   │ C2  │  │ C3  │  │ C4  │  │ C5  │               │                   │
│   │   │  ×  │  │  ×  │  │  ×  │  │  ×  │  Conditioning │                   │
│   │   │Attn │  │Attn │  │Attn │  │Attn │               │                   │
│   │   └──┬──┘  └──┬──┘  └──┬──┘  └──┬──┘               │                   │
│   └──────┼────────┼────────┼────────┼───────────────────┘                   │
│          │        │        │        │                                        │
│          ▼        ▼        ▼        ▼                                        │
│   ┌─────────────────────────────────────────────────────┐                   │
│   │              UNet Decoder                            │                   │
│   │   ┌─────────────────────────────────────────────┐   │                   │
│   │   │  Skip Connections with Attention Gates      │   │                   │
│   │   │  (Text-guided gating)                       │   │                   │
│   │   └─────────────────────────────────────────────┘   │                   │
│   │                                                      │                   │
│   │   Deep Supervision Outputs:                          │                   │
│   │   ├── deep_1 (1/8 resolution)                       │                   │
│   │   ├── deep_2 (1/4 resolution)                       │                   │
│   │   └── deep_3 (1/2 resolution)                       │                   │
│   └──────────────────────┬──────────────────────────────┘                   │
│                          │                                                   │
│                          ▼                                                   │
│                    ┌───────────┐                                            │
│                    │  Output   │                                            │
│                    │ [B,1,H,W] │                                            │
│                    └───────────┘                                            │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Detailed Tensor Dimensions Flow

### Complete Forward Pass with Shapes

```
INPUT (B = batch_size, e.g., 16)
═══════════════════════════════════════════════════════════════════════════════

Image Input
───────────
[B, 3, 512, 512]     # RGB image patch
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RESNET50 ENCODER                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   [B, 3, 512, 512]                                                          │
│         │                                                                    │
│         ▼ Stem (Conv 7×7, stride 2 + MaxPool)                               │
│   [B, 64, 128, 128]                                                         │
│         │                                                                    │
│         ▼ Layer1 (3 Bottleneck blocks)                                      │
│   [B, 256, 128, 128]  ─────────────────────────────────────► C2 (1/4 res)   │
│         │                                                                    │
│         ▼ Layer2 (4 Bottleneck blocks, stride 2)                            │
│   [B, 512, 64, 64]    ─────────────────────────────────────► C3 (1/8 res)   │
│         │                                                                    │
│         ▼ Layer3 (6 Bottleneck blocks, stride 2)                            │
│   [B, 1024, 32, 32]   ─────────────────────────────────────► C4 (1/16 res)  │
│         │                                                                    │
│         ▼ Layer4 (3 Bottleneck blocks, stride 2)                            │
│   [B, 2048, 16, 16]   ─────────────────────────────────────► C5 (1/32 res)  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

ENCODER OUTPUT SUMMARY:
┌──────────┬───────────────────┬─────────────┬────────────────┐
│  Feature │      Shape        │  Channels   │   Resolution   │
├──────────┼───────────────────┼─────────────┼────────────────┤
│    C2    │ [B, 256, 128,128] │     256     │   128×128      │
│    C3    │ [B, 512, 64, 64]  │     512     │    64×64       │
│    C4    │ [B, 1024, 32, 32] │    1024     │    32×32       │
│    C5    │ [B, 2048, 16, 16] │    2048     │    16×16       │
└──────────┴───────────────────┴─────────────┴────────────────┘
```

---

## Token Fusion - Detailed Dimension Flow

```
TOKEN FUSION MODULE
═══════════════════════════════════════════════════════════════════════════════

INPUTS:
───────
Text Embedding (from CLIP):     [B, 512]
Class ID:                       [B]       → index into learnable params
Stain ID:                       [B]       → index into learnable params
Scale ID:                       [B]       → index into learnable params


STEP 1: Retrieve Learnable Tokens
─────────────────────────────────

┌─────────────────────────────────────────────────────────────────────────────┐
│  LEARNABLE CLASS TOKENS                                                      │
│  ═══════════════════════                                                     │
│                                                                              │
│  class_tokens = nn.Parameter([6, 256])    # 6 classes, 256 dim each         │
│                                                                              │
│  Class IDs [B] ──► Index ──► [B, 256]                                       │
│                      │                                                       │
│                      ▼                                                       │
│              ┌─────────────────┐                                            │
│              │   MLP Block     │                                            │
│              │  Linear(256→512)│                                            │
│              │     GELU        │                                            │
│              │  Dropout(0.1)   │                                            │
│              │  Linear(512→256)│                                            │
│              │  LayerNorm(256) │                                            │
│              └────────┬────────┘                                            │
│                       │                                                      │
│                       ▼                                                      │
│              Class Token: [B, 256]                                          │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│  LEARNABLE STAIN TOKENS                                                      │
│  ══════════════════════                                                      │
│                                                                              │
│  stain_tokens = nn.Parameter([4, 256])    # 4 stains, 256 dim each          │
│                                                                              │
│  Stain IDs [B] ──► Index ──► [B, 256] ──► MLP ──► [B, 256]                 │
│                                                                              │
│              Stain Token: [B, 256]                                          │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│  LEARNABLE SCALE TOKENS                                                      │
│  ══════════════════════                                                      │
│                                                                              │
│  scale_tokens = nn.Parameter([3, 256])    # 3 scales, 256 dim each          │
│                                                                              │
│  Scale ID mapping: 0→0 (5×), 1→1 (10×), 3→2 (40×)                           │
│                                                                              │
│  Scale IDs [B] ──► Map ──► Index ──► [B, 256] ──► MLP ──► [B, 256]         │
│                                                                              │
│              Scale Token: [B, 256]                                          │
└─────────────────────────────────────────────────────────────────────────────┘


STEP 2: Project All to Same Dimension
─────────────────────────────────────

Text Embedding [B, 512] ──► Linear(512→512) + LayerNorm ──► [B, 512]
Class Token    [B, 256] ──► Linear(256→512) + LayerNorm ──► [B, 512]
Stain Token    [B, 256] ──► Linear(256→512) + LayerNorm ──► [B, 512]
Scale Token    [B, 256] ──► Linear(256→512) + LayerNorm ──► [B, 512]


STEP 3: Stack as Sequence
─────────────────────────

torch.stack([text, class, stain, scale], dim=1)

         Text    Class   Stain   Scale
           │       │       │       │
           ▼       ▼       ▼       ▼
        ┌─────┬─────┬─────┬─────┐
        │ 512 │ 512 │ 512 │ 512 │   ──►  [B, 4, 512]
        └─────┴─────┴─────┴─────┘
           ↑       ↑       ↑       ↑
         pos 0   pos 1   pos 2   pos 3


STEP 4: Self-Attention Fusion
─────────────────────────────

┌─────────────────────────────────────────────────────────────────────────────┐
│  MULTI-HEAD SELF-ATTENTION (8 heads)                                        │
│                                                                              │
│  Input: [B, 4, 512]                                                         │
│                                                                              │
│  Q, K, V = Linear projections                                               │
│                                                                              │
│  Each head: 512 / 8 = 64 dimensions                                         │
│                                                                              │
│  Attention weights: [B, 8, 4, 4]   (each token attends to all others)       │
│                                                                              │
│       Text  Class Stain Scale                                               │
│      ┌─────┬─────┬─────┬─────┐                                              │
│ Text │ a11 │ a12 │ a13 │ a14 │  ◄── How much Text attends to each          │
│      ├─────┼─────┼─────┼─────┤                                              │
│Class │ a21 │ a22 │ a23 │ a24 │  ◄── How much Class attends to each         │
│      ├─────┼─────┼─────┼─────┤                                              │
│Stain │ a31 │ a32 │ a33 │ a34 │  ◄── How much Stain attends to each         │
│      ├─────┼─────┼─────┼─────┤                                              │
│Scale │ a41 │ a42 │ a43 │ a44 │  ◄── How much Scale attends to each         │
│      └─────┴─────┴─────┴─────┘                                              │
│                                                                              │
│  Output: [B, 4, 512]                                                        │
└─────────────────────────────────────────────────────────────────────────────┘


STEP 5: Residual + LayerNorm + FFN
──────────────────────────────────

[B, 4, 512] + Attention Output ──► LayerNorm ──► [B, 4, 512]
                                       │
                                       ▼
                              ┌─────────────────┐
                              │      FFN        │
                              │ Linear(512→2048)│
                              │      GELU       │
                              │  Dropout(0.1)   │
                              │ Linear(2048→512)│
                              └────────┬────────┘
                                       │
                                       ▼
                         [B, 4, 512] + FFN Output ──► LayerNorm ──► [B, 4, 512]


STEP 6: Weighted Combination
────────────────────────────

combination_weights = nn.Parameter([4])  # Learnable weights
weights = softmax(combination_weights)   # e.g., [0.3, 0.4, 0.2, 0.1]

                    [B, 4, 512]
                         │
                         ▼
    ┌───────────────────────────────────────────┐
    │  weighted_sum = Σ (tokens × weights)      │
    │                                           │
    │  = text×w0 + class×w1 + stain×w2 + scale×w3│
    └───────────────────────────────────────────┘
                         │
                         ▼
              FUSED EMBEDDING: [B, 512]

═══════════════════════════════════════════════════════════════════════════════
FINAL OUTPUT: Conditioning Embedding [B, 512]
═══════════════════════════════════════════════════════════════════════════════
```

---

## Cross-Attention Dimension Flow

```
CROSS-ATTENTION AT EACH SCALE
═══════════════════════════════════════════════════════════════════════════════

Example: Cross-Attention at C5 (bottleneck)
───────────────────────────────────────────

Image Features C5: [B, 2048, 16, 16]
Conditioning:      [B, 512]

STEP 1: Project Image Features (Query)
──────────────────────────────────────
Conv2d(2048, 2048, 1×1)
[B, 2048, 16, 16] ──► [B, 2048, 16, 16]
        │
        ▼ Flatten spatial dimensions
[B, 2048, 256] ──► Permute ──► [B, 256, 2048]
                                    │
                                    ▼
                        Query: [B, 256, 2048]  (256 = 16×16 spatial positions)

STEP 2: Project Conditioning (Key, Value)
─────────────────────────────────────────
Key:   Linear(512→2048)  ──► [B, 2048] ──► Unsqueeze ──► [B, 1, 2048]
Value: Linear(512→2048)  ──► [B, 2048] ──► Unsqueeze ──► [B, 1, 2048]

STEP 3: Multi-Head Attention (8 heads)
──────────────────────────────────────
Head dimension = 2048 / 8 = 256

Q: [B, 8, 256, 256]   (256 spatial, 256 head dim)
K: [B, 8, 1, 256]     (1 conditioning token, 256 head dim)
V: [B, 8, 1, 256]

Attention: Q × K^T / √256
[B, 8, 256, 256] × [B, 8, 256, 1] = [B, 8, 256, 1]

Apply softmax ──► [B, 8, 256, 1]  (each spatial position's attention to text)

Output: Attention × V
[B, 8, 256, 1] × [B, 8, 1, 256] = [B, 8, 256, 256]

Concat heads ──► [B, 256, 2048]

STEP 4: Reshape Back to Spatial
───────────────────────────────
[B, 256, 2048] ──► Permute ──► [B, 2048, 256] ──► View ──► [B, 2048, 16, 16]

STEP 5: Residual + LayerNorm + FFN
──────────────────────────────────
Enhanced C5: [B, 2048, 16, 16]


CROSS-ATTENTION SUMMARY FOR ALL SCALES:
┌──────────┬────────────────────┬────────────────────┬───────────────────────┐
│  Feature │    Input Shape     │  Spatial Tokens    │    Output Shape       │
├──────────┼────────────────────┼────────────────────┼───────────────────────┤
│    C2    │ [B, 256, 128, 128] │ 128×128 = 16,384   │ [B, 256, 128, 128]   │
│    C3    │ [B, 512, 64, 64]   │  64×64  =  4,096   │ [B, 512, 64, 64]     │
│    C4    │ [B, 1024, 32, 32]  │  32×32  =  1,024   │ [B, 1024, 32, 32]    │
│    C5    │ [B, 2048, 16, 16]  │  16×16  =    256   │ [B, 2048, 16, 16]    │
└──────────┴────────────────────┴────────────────────┴───────────────────────┘

Note: C2 uses SpatialCrossAttention (more efficient for high resolution)
      C3, C4, C5 use full CrossAttention
```

---

## Decoder Dimension Flow

```
UNET DECODER WITH DEEP SUPERVISION
═══════════════════════════════════════════════════════════════════════════════

Inputs from Encoder (after cross-attention):
  C2: [B, 256, 128, 128]
  C3: [B, 512, 64, 64]
  C4: [B, 1024, 32, 32]
  C5: [B, 2048, 16, 16]

Conditioning: [B, 512]


DECODER STAGE 1: C5 + C4 → D1
─────────────────────────────

C5: [B, 2048, 16, 16]
         │
         ▼ Upsample ×2
    [B, 2048, 32, 32]
         │
         │    C4: [B, 1024, 32, 32]
         │              │
         │              ▼ Attention Gate (text-guided)
         │         [B, 1024, 32, 32]
         │              │
         └──────┬───────┘
                │
                ▼ Concatenate
         [B, 3072, 32, 32]  (2048 + 1024)
                │
                ▼ Conv Block
         ┌──────────────────────────┐
         │ Conv2d(3072, 256, 3×3)   │
         │ BatchNorm2d(256)         │
         │ ReLU                     │
         │ Conv2d(256, 256, 3×3)    │
         │ BatchNorm2d(256)         │
         │ ReLU                     │
         └──────────────────────────┘
                │
                ▼ Feature Modulation (FiLM)
         gamma, beta = MLP(conditioning)  # [B, 256] each
         output = gamma × features + beta
                │
                ▼
         D1: [B, 256, 32, 32]
                │
                └──► Deep Supervision Head 1
                     Conv2d(256, 1, 1×1) ──► [B, 1, 32, 32]
                     Upsample to [B, 1, 512, 512] ──► deep_1


DECODER STAGE 2: D1 + C3 → D2
─────────────────────────────

D1: [B, 256, 32, 32]
         │
         ▼ Upsample ×2
    [B, 256, 64, 64]
         │
         │    C3: [B, 512, 64, 64]
         │              │
         │              ▼ Attention Gate
         │         [B, 512, 64, 64]
         │              │
         └──────┬───────┘
                │
                ▼ Concatenate
         [B, 768, 64, 64]  (256 + 512)
                │
                ▼ Conv Block + FiLM
         D2: [B, 128, 64, 64]
                │
                └──► Deep Supervision Head 2
                     Conv2d(128, 1, 1×1) ──► [B, 1, 64, 64]
                     Upsample to [B, 1, 512, 512] ──► deep_2


DECODER STAGE 3: D2 + C2 → D3
─────────────────────────────

D2: [B, 128, 64, 64]
         │
         ▼ Upsample ×2
    [B, 128, 128, 128]
         │
         │    C2: [B, 256, 128, 128]
         │              │
         │              ▼ Attention Gate
         │         [B, 256, 128, 128]
         │              │
         └──────┬───────┘
                │
                ▼ Concatenate
         [B, 384, 128, 128]  (128 + 256)
                │
                ▼ Conv Block + FiLM
         D3: [B, 64, 128, 128]
                │
                └──► Deep Supervision Head 3
                     Conv2d(64, 1, 1×1) ──► [B, 1, 128, 128]
                     Upsample to [B, 1, 512, 512] ──► deep_3


FINAL OUTPUT STAGE
──────────────────

D3: [B, 64, 128, 128]
         │
         ▼ Upsample ×4
    [B, 64, 512, 512]
         │
         ▼ Conv Block
    ┌──────────────────────────┐
    │ Conv2d(64, 32, 3×3)      │
    │ BatchNorm2d(32)          │
    │ ReLU                     │
    └──────────────────────────┘
         │
         ▼
    [B, 32, 512, 512]
         │
         ▼ Segmentation Head
    ┌──────────────────────────┐
    │ Conv2d(32, 32, 3×3)      │
    │ BatchNorm2d(32)          │
    │ ReLU                     │
    │ Dropout2d(0.1)           │
    │ Conv2d(32, 1, 1×1)       │
    └──────────────────────────┘
         │
         ▼
    FINAL OUTPUT: [B, 1, 512, 512]


═══════════════════════════════════════════════════════════════════════════════
OUTPUT SUMMARY
═══════════════════════════════════════════════════════════════════════════════

┌─────────────┬────────────────────┬─────────────────────────────────────────┐
│   Output    │       Shape        │              Description                 │
├─────────────┼────────────────────┼─────────────────────────────────────────┤
│    pred     │ [B, 1, 512, 512]   │ Main segmentation prediction (logits)   │
│   deep_1    │ [B, 1, 512, 512]   │ Aux output from 1/16 res (upsampled)    │
│   deep_2    │ [B, 1, 512, 512]   │ Aux output from 1/8 res (upsampled)     │
│   deep_3    │ [B, 1, 512, 512]   │ Aux output from 1/4 res (upsampled)     │
└─────────────┴────────────────────┴─────────────────────────────────────────┘

Apply sigmoid to get probabilities: torch.sigmoid(pred) → [0, 1]
Apply threshold (0.5) to get binary mask
```

---

## Components

### 1. Image Encoder (ResNet50)

**Purpose**: Extract multi-scale visual features from input patches.

**Architecture**:
- Pretrained ResNet50 backbone (ImageNet weights)
- Outputs features at 4 scales:
  - C2: 1/4 resolution, 256 channels
  - C3: 1/8 resolution, 512 channels
  - C4: 1/16 resolution, 1024 channels
  - C5: 1/32 resolution, 2048 channels

**Design Choice**: ResNet50 provides a good balance between accuracy and efficiency. The pretrained weights give strong initialization for histopathology images.

---

### 2. Learnable Tokens

#### 2.1 Class Tokens
**Purpose**: Encode class-specific semantic information for discriminative segmentation.

```python
class LearnableClassTokens:
    - 6 learnable embeddings (one per class)
    - Dimension: 256
    - Processed through MLP
    - Includes contrastive projection head for discrimination loss
```

**Why Critical for Partial Labeling**:
- The class token tells the model WHICH structure to segment
- Without it, the model cannot distinguish between target and non-target structures
- Contrastive loss ensures tokens are discriminative

#### 2.2 Stain Tokens
**Purpose**: Encode stain-specific appearance characteristics.

```python
class LearnableStainTokens:
    - 4 learnable embeddings (HE, PAS, Silver, Trichrome)
    - Helps model adapt to different staining protocols
    - Dimension: 256
```

#### 2.3 Scale Tokens
**Purpose**: Encode magnification-specific features.

```python
class LearnableScaleTokens:
    - 3 learnable embeddings (5×, 10×, 40×)
    - Helps model adapt to different structural scales
    - 5×: Larger structures (glomeruli)
    - 10×: Medium structures (tubules)
    - 40×: Fine structures (capillaries)
```

---

### 3. Token Fusion Module

**Purpose**: Combine CLIP text embedding with learnable tokens into a unified conditioning signal.

```
Text Embedding ──┐
                 │
Class Token ─────┼──► Self-Attention ──► Fused Embedding [B, 512]
                 │
Stain Token ─────┤
                 │
Scale Token ─────┘
```

**Mechanism**:
1. Project all inputs to same dimension (512)
2. Stack as sequence: [text, class, stain, scale]
3. Apply self-attention for interaction
4. Weighted combination with learnable weights

---

### 4. Cross-Attention

**Purpose**: Condition image features on the text/token embedding.

**How it works**:
- Image features serve as **Query**
- Fused text/token embedding serves as **Key** and **Value**
- Attention focuses on image regions relevant to the target class

```python
Attention(Q=image_features, K=text_embedding, V=text_embedding)
```

**Multi-Scale Application**:
- Applied at each encoder scale (C2, C3, C4, C5)
- Higher resolution uses efficient spatial attention
- Lower resolution uses full cross-attention

---

### 5. Decoder with Deep Supervision

**Purpose**: Decode features to segmentation mask with multi-scale guidance.

**Components**:
- Upsampling blocks with skip connections
- Text-guided attention gates (filter skip connections based on conditioning)
- Feature modulation using FiLM (Feature-wise Linear Modulation)

**Deep Supervision**:
```
Decoder Stage 1 ──► Auxiliary Output (1/8 resolution)
Decoder Stage 2 ──► Auxiliary Output (1/4 resolution)
Decoder Stage 3 ──► Auxiliary Output (1/2 resolution)
Final Output ────► Main Prediction (full resolution)
```

**Benefits**:
- Better gradient flow during training
- Multi-scale feature learning
- More stable training

---

## Loss Functions

### Combined Loss Formula
```
L_total = L_seg + λ_token × L_token
```

Where:
```
L_seg = w_bce × BCE + w_dice × Dice + Σ(w_i × L_deep_i)
```

### 1. BCE Loss
- Standard binary cross-entropy
- Pixel-wise classification loss

### 2. Dice Loss
- Overlap-based loss
- Handles class imbalance better than BCE alone
```
Dice = 2×|A∩B| / (|A| + |B|)
L_dice = 1 - Dice
```

### 3. Deep Supervision Loss
- Applied at intermediate decoder stages
- Weights: [1.0, 0.5, 0.3, 0.1] for [main, deep_1, deep_2, deep_3]

### 4. Token Discrimination Loss
- Contrastive loss on class tokens
- Encourages same-class tokens to be similar
- Encourages different-class tokens to be dissimilar
- Weight: 0.1

---

## Data Pipeline

### Intelligent Patch Extraction

**Problem**: 3000×3000 images are too large; random patches waste compute on background.

**Solution**: Foreground-aware weighted sampling

```
Foreground Ratio    │ Sampling Weight
────────────────────┼────────────────
0% (background)     │ 0.05 (hard negatives)
1-25% (boundaries)  │ 0.40 (most important!)
25-75% (mixed)      │ 0.35
75-100% (full fg)   │ 0.20
```

**Why prioritize boundaries?**
- Boundaries are where segmentation errors occur
- Model learns to delineate structures precisely

### Stratified Batch Sampling

**Batch Composition** (batch_size=16):
```
├── 4 samples: Same class, same stain (class consistency)
├── 4 samples: Same class, different stain (stain invariance)
├── 4 samples: Different class, same stain (class discrimination)
└── 4 samples: Random (diversity)
```

### Augmentations

**Geometric**:
- Random rotation (360°)
- Horizontal/vertical flip
- Elastic deformation (tissue-like)
- Affine transformations

**Color/Stain**:
- Color jitter (brightness, contrast, saturation)
- Hue shift (small, to preserve stain identity)
- Gaussian noise
- CLAHE

---

## Text Embeddings

### Caption Format
```
"[Class] segmentation in kidney tissue with [Stain] staining at [Scale] magnification"
```

### Examples
| Class | Stain | Caption |
|-------|-------|---------|
| DT | PAS | "Distal tubular segmentation in kidney tissue with Periodic acid-Schiff staining at 10x magnification" |
| TUFT | SIL | "Glomerular tuft segmentation in kidney tissue with Silver staining at 5x magnification" |
| PTC | PAS | "Peritubular capillary segmentation in kidney tissue with Periodic acid-Schiff staining at 40x magnification" |

### Why CLIP?
- Pretrained on diverse image-text pairs
- Provides semantic understanding
- Complements learnable tokens with language knowledge

---

## Training Strategy

### Differential Learning Rates
```python
Encoder:       lr × 0.1  (pretrained, needs less adaptation)
Conditioning:  lr × 1.0  (new, needs full training)
Decoder:       lr × 1.0  (new, needs full training)
```

### Encoder Freezing
- First 5 epochs: Encoder frozen
- After epoch 5: Encoder unfrozen with lower LR
- Prevents catastrophic forgetting of pretrained features

### Scheduler
- Warmup for first 5 epochs
- Cosine annealing to minimum LR

### Mixed Precision
- FP16 training for efficiency
- ~2× speedup with minimal accuracy loss

---

## Class and Scale Information

| Class | Full Name | Task ID | Scale | Magnification | Stains |
|-------|-----------|---------|-------|---------------|--------|
| DT | Distal Tubular | 0 | 1 | 10× | HE, PAS, SIL, TRI |
| PT | Proximal Tubular | 1 | 1 | 10× | HE, PAS, SIL, TRI |
| CAP | Glomerular Unit | 2 | 0 | 5× | PAS, SIL, TRI |
| TUFT | Glomerular Tuft | 3 | 0 | 5× | PAS, SIL, TRI |
| ART | Arteries | 4 | 1 | 10× | PAS |
| PTC | Peritubular Capillaries | 5 | 3 | 40× | PAS |

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Backbone | ResNet50 | Good accuracy/efficiency balance, strong pretrained weights |
| Text Encoder | CLIP ViT-B/32 | Semantic understanding from language |
| Patch Size | 512×512 | Standard for medical imaging, fits GPU memory |
| Attention | Cross-attention | Image queries text, enables text-guided focus |
| Learnable Tokens | Class + Stain + Scale | Captures domain-specific semantics |
| Deep Supervision | Yes | Better gradients, multi-scale learning |
| Token Loss | Contrastive | Ensures discriminative class representations |

---

## Usage

### 1. Generate Embeddings
```bash
cd text_embeddings
python generate_embeddings.py
```

### 2. Train Model
```bash
python train.py --config configs/config.yaml
```

### 3. Inference
```python
from models import TextGuidedSegNet

model = TextGuidedSegNet()
model.load_state_dict(torch.load('best_model.pth')['model_state_dict'])

outputs = model(
    image=image_tensor,
    text_embedding=text_emb,
    class_id=class_id,
    stain_id=stain_id,
    scale_id=scale_id,
)
prediction = torch.sigmoid(outputs['pred'])
```

---

## Expected Performance

With proper training, expect:
- **Dice Score**: 0.75-0.85 (varies by class)
- **IoU**: 0.60-0.75

Performance varies by class due to:
- Structure complexity (PTC is harder than CAP)
- Available training data per class
- Magnification differences

---

## References

1. **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision"
2. **UNet**: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation"
3. **FiLM**: Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer"
4. **Deep Supervision**: Lee et al., "Deeply-Supervised Nets"
