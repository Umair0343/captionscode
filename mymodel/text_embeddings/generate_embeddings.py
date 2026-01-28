"""
Generate CLIP text embeddings for all captions and store them for training.

This script reads captions from captions.txt and generates embeddings using
CLIP ViT-B/32 model. Embeddings are stored as .pt files organized by class and stain.

Usage:
    python generate_embeddings.py
"""

import os
import torch
import clip
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple


# Mapping from class names to task IDs
CLASS_TO_ID = {
    'DT': 0,   # Distal Tubular
    'PT': 1,   # Proximal Tubular
    'CAP': 2,  # Glomerular Unit/Capsule
    'TUFT': 3, # Glomerular Tuft
    'ART': 4,  # Arteries/Vessels
    'PTC': 5,  # Peritubular Capillaries
}

# Mapping from stain names to stain IDs
STAIN_TO_ID = {
    'HE': 0,   # Hematoxylin and Eosin
    'PAS': 1,  # Periodic acid-Schiff
    'SIL': 2,  # Silver
    'TRI': 3,  # Trichrome
}

# Mapping from class to valid stains
CLASS_STAINS = {
    'DT': ['HE', 'PAS', 'SIL', 'TRI'],
    'PT': ['HE', 'PAS', 'SIL', 'TRI'],
    'CAP': ['PAS', 'SIL', 'TRI'],
    'TUFT': ['PAS', 'SIL', 'TRI'],
    'ART': ['PAS'],
    'PTC': ['PAS'],
}


def parse_captions(captions_file: str) -> Dict[Tuple[str, str], List[str]]:
    """
    Parse captions.txt file and organize by (class, stain) pairs.

    Args:
        captions_file: Path to captions.txt

    Returns:
        Dictionary mapping (class_name, stain_name) to list of captions
    """
    captions_dict = defaultdict(list)

    with open(captions_file, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue

            # Parse format: CLASS|STAIN|CAPTION
            parts = line.split('|')
            if len(parts) != 3:
                continue

            class_name, stain_name, caption = parts
            captions_dict[(class_name, stain_name)].append(caption)

    return captions_dict


def generate_embeddings(
    captions_dict: Dict[Tuple[str, str], List[str]],
    output_dir: str,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> None:
    """
    Generate CLIP embeddings for all captions and save them.

    Args:
        captions_dict: Dictionary of captions organized by (class, stain)
        output_dir: Directory to save embeddings
        device: Device to use for CLIP model
    """
    print(f"Loading CLIP model on {device}...")
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    os.makedirs(output_dir, exist_ok=True)

    # Dictionary to store all embeddings for easy access
    all_embeddings = {}

    for (class_name, stain_name), captions in captions_dict.items():
        print(f"Processing {class_name}_{stain_name}: {len(captions)} captions")

        # Tokenize all captions for this class-stain pair
        text_tokens = clip.tokenize(captions, truncate=True).to(device)

        # Generate embeddings
        with torch.no_grad():
            text_embeddings = model.encode_text(text_tokens)
            # Normalize embeddings
            text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)

        # Move to CPU for storage
        text_embeddings = text_embeddings.cpu()

        # Store individual embeddings and mean embedding
        class_id = CLASS_TO_ID[class_name]
        stain_id = STAIN_TO_ID[stain_name]

        embedding_data = {
            'class_name': class_name,
            'class_id': class_id,
            'stain_name': stain_name,
            'stain_id': stain_id,
            'captions': captions,
            'embeddings': text_embeddings,  # [num_captions, 512]
            'mean_embedding': text_embeddings.mean(dim=0),  # [512]
        }

        # Save individual file
        filename = f"{class_name.lower()}_{stain_name.lower()}_embeddings.pt"
        filepath = os.path.join(output_dir, filename)
        torch.save(embedding_data, filepath)
        print(f"  Saved: {filepath}")

        # Add to all_embeddings dict
        all_embeddings[(class_id, stain_id)] = embedding_data

    # Save combined embeddings file for easy loading during training
    combined_path = os.path.join(output_dir, 'all_embeddings.pt')
    torch.save(all_embeddings, combined_path)
    print(f"\nSaved combined embeddings: {combined_path}")

    # Create a lookup tensor for quick access during training
    # Shape: [num_classes, num_stains, embed_dim]
    num_classes = len(CLASS_TO_ID)
    num_stains = len(STAIN_TO_ID)
    embed_dim = 512

    embedding_lookup = torch.zeros(num_classes, num_stains, embed_dim)
    valid_combinations = torch.zeros(num_classes, num_stains, dtype=torch.bool)

    for (class_id, stain_id), data in all_embeddings.items():
        embedding_lookup[class_id, stain_id] = data['mean_embedding']
        valid_combinations[class_id, stain_id] = True

    lookup_data = {
        'embedding_lookup': embedding_lookup,
        'valid_combinations': valid_combinations,
        'class_to_id': CLASS_TO_ID,
        'stain_to_id': STAIN_TO_ID,
        'id_to_class': {v: k for k, v in CLASS_TO_ID.items()},
        'id_to_stain': {v: k for k, v in STAIN_TO_ID.items()},
    }

    lookup_path = os.path.join(output_dir, 'embedding_lookup.pt')
    torch.save(lookup_data, lookup_path)
    print(f"Saved embedding lookup table: {lookup_path}")


def verify_embeddings(output_dir: str) -> None:
    """
    Verify that embeddings were generated correctly.
    """
    print("\n" + "="*60)
    print("Verifying generated embeddings...")
    print("="*60)

    # Load lookup table
    lookup_path = os.path.join(output_dir, 'embedding_lookup.pt')
    lookup_data = torch.load(lookup_path)

    embedding_lookup = lookup_data['embedding_lookup']
    valid_combinations = lookup_data['valid_combinations']
    id_to_class = lookup_data['id_to_class']
    id_to_stain = lookup_data['id_to_stain']

    print(f"\nEmbedding lookup shape: {embedding_lookup.shape}")
    print(f"Valid combinations: {valid_combinations.sum().item()}")

    print("\nValid class-stain combinations:")
    for class_id in range(len(id_to_class)):
        for stain_id in range(len(id_to_stain)):
            if valid_combinations[class_id, stain_id]:
                class_name = id_to_class[class_id]
                stain_name = id_to_stain[stain_id]
                emb_norm = embedding_lookup[class_id, stain_id].norm().item()
                print(f"  {class_name} + {stain_name}: embedding norm = {emb_norm:.4f}")

    # Check similarity between different captions of same class
    print("\nChecking embedding quality (cosine similarities):")
    all_embeddings = torch.load(os.path.join(output_dir, 'all_embeddings.pt'))

    for (class_id, stain_id), data in list(all_embeddings.items())[:3]:
        embeddings = data['embeddings']
        if len(embeddings) > 1:
            # Compute pairwise similarities
            sims = embeddings @ embeddings.T
            mean_sim = (sims.sum() - sims.trace()) / (len(embeddings) * (len(embeddings) - 1))
            print(f"  {data['class_name']}_{data['stain_name']}: "
                  f"mean pairwise similarity = {mean_sim:.4f}")


def main():
    # Get script directory
    script_dir = Path(__file__).parent
    captions_file = script_dir / 'captions.txt'
    output_dir = script_dir / 'embeddings'

    print("="*60)
    print("CLIP Text Embedding Generator")
    print("="*60)

    # Parse captions
    print(f"\nReading captions from: {captions_file}")
    captions_dict = parse_captions(captions_file)

    total_captions = sum(len(caps) for caps in captions_dict.values())
    print(f"Found {len(captions_dict)} class-stain combinations")
    print(f"Total captions: {total_captions}")

    # Generate embeddings
    print(f"\nGenerating embeddings...")
    generate_embeddings(captions_dict, str(output_dir))

    # Verify
    verify_embeddings(str(output_dir))

    print("\n" + "="*60)
    print("Done! Embeddings are ready for training.")
    print("="*60)


if __name__ == '__main__':
    main()
