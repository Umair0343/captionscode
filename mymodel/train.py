"""
Training Script for TextGuidedSegNet.

Usage:
    python train.py --config configs/config.yaml
"""

import os
import sys
import argparse
import yaml
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from data.dataset import KidneySegmentationDataset
from data.sampler import StratifiedBatchSampler
from models.text_guided_segnet import TextGuidedSegNet, count_parameters
from losses.combined_loss import CombinedSegmentationLoss
from utils.metrics import SegmentationMetrics, EarlyStopping, MetricLogger


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_optimizer(model: nn.Module, config: dict):
    """Create optimizer with differential learning rates."""
    lr = config['training']['learning_rate']
    encoder_lr = lr * config['training']['encoder_lr_multiplier']
    weight_decay = config['training']['weight_decay']

    param_groups = [
        {'params': model.encoder.parameters(), 'lr': encoder_lr},
        {'params': model.conditioning.parameters(), 'lr': lr},
        {'params': model.cross_attention.parameters(), 'lr': lr},
        {'params': model.decoder.parameters(), 'lr': lr},
    ]

    if config['training']['optimizer'] == 'adamw':
        optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(param_groups, weight_decay=weight_decay)

    return optimizer


def create_scheduler(optimizer, config: dict, steps_per_epoch: int):
    """Create learning rate scheduler."""
    epochs = config['training']['epochs']
    warmup_epochs = config['training']['warmup_epochs']
    min_lr = config['training']['min_lr']

    if config['training']['scheduler'] == 'cosine_warmup':
        # Warmup + Cosine annealing
        def lr_lambda(step):
            warmup_steps = warmup_epochs * steps_per_epoch
            total_steps = epochs * steps_per_epoch

            if step < warmup_steps:
                return step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                return min_lr / config['training']['learning_rate'] + \
                       (1 - min_lr / config['training']['learning_rate']) * \
                       (1 + np.cos(np.pi * progress)) / 2

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )

    return scheduler


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
    config: dict,
    epoch: int,
) -> dict:
    """Train for one epoch."""
    model.train()
    metrics = SegmentationMetrics()
    running_loss = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for batch_idx, batch in enumerate(pbar):
        # Move to device
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        text_emb = batch['text_embedding'].to(device)
        class_ids = batch['class_id'].to(device)
        stain_ids = batch['stain_id'].to(device)
        scale_ids = batch['scale_id'].to(device)

        # Forward pass with mixed precision
        optimizer.zero_grad()

        with autocast(enabled=config['training']['use_amp']):
            outputs = model(
                image=images,
                text_embedding=text_emb,
                class_id=class_ids,
                stain_id=stain_ids,
                scale_id=scale_ids,
            )

            # Compute loss
            losses = criterion(
                outputs=outputs,
                target=masks,
                model=model,
                class_ids=class_ids,
            )
            loss = losses['total']

        # Backward pass
        scaler.scale(loss).backward()

        # Gradient clipping
        if config['training']['grad_clip'] > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                model.parameters(),
                config['training']['grad_clip']
            )

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # Update metrics
        with torch.no_grad():
            pred = torch.sigmoid(outputs['pred'])
            metrics.update(pred, masks, class_ids, stain_ids)

        running_loss += loss.item()

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'dice': f"{metrics.get_metrics().get('dice', 0):.4f}",
        })

    # Compute epoch metrics
    epoch_metrics = metrics.get_metrics()
    epoch_metrics['loss'] = running_loss / len(dataloader)

    return epoch_metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: dict,
) -> dict:
    """Validate the model."""
    model.eval()
    metrics = SegmentationMetrics()
    running_loss = 0.0

    pbar = tqdm(dataloader, desc="Validation")

    for batch in pbar:
        # Move to device
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        text_emb = batch['text_embedding'].to(device)
        class_ids = batch['class_id'].to(device)
        stain_ids = batch['stain_id'].to(device)
        scale_ids = batch['scale_id'].to(device)

        # Forward pass
        with autocast(enabled=config['training']['use_amp']):
            outputs = model(
                image=images,
                text_embedding=text_emb,
                class_id=class_ids,
                stain_id=stain_ids,
                scale_id=scale_ids,
            )

            losses = criterion(
                outputs=outputs,
                target=masks,
                model=model,
                class_ids=class_ids,
            )

        # Update metrics
        pred = torch.sigmoid(outputs['pred'])
        metrics.update(pred, masks, class_ids, stain_ids)
        running_loss += losses['total'].item()

    # Compute metrics
    val_metrics = metrics.get_metrics()
    val_metrics['loss'] = running_loss / len(dataloader)

    # Per-class metrics
    per_class = metrics.get_per_class_metrics()

    return val_metrics, per_class


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: dict,
    path: str,
):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'metrics': metrics,
    }
    torch.save(checkpoint, path)


def main(config_path: str):
    """Main training function."""
    # Load config
    config = load_config(config_path)

    # Set seed
    set_seed(config['hardware']['seed'])

    # Device
    device = torch.device(
        config['hardware']['device'] if torch.cuda.is_available() else 'cpu'
    )
    print(f"Using device: {device}")

    # Create log directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(config['logging']['log_dir']) / f"{config['logging']['experiment_name']}_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(log_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)

    # Create datasets
    print("Creating datasets...")
    train_dataset = KidneySegmentationDataset(
        csv_path=config['data']['train_csv'],
        embeddings_path=config['data']['embeddings_path'],
        mode='train',
        patch_size=config['data']['patch_size'],
        patches_per_image=config['data']['patches_per_image'],
    )

    val_dataset = KidneySegmentationDataset(
        csv_path=config['data']['val_csv'],
        embeddings_path=config['data']['embeddings_path'],
        mode='val',
        patch_size=config['data']['patch_size'],
        patches_per_image=1,
        use_online_extraction=False,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create dataloaders
    if config['data']['use_stratified_sampler']:
        train_sampler = StratifiedBatchSampler(
            train_dataset,
            batch_size=config['training']['batch_size'],
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=config['data']['num_workers'],
            pin_memory=config['data']['pin_memory'],
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=config['data']['num_workers'],
            pin_memory=config['data']['pin_memory'],
            drop_last=True,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory'],
    )

    # Create model
    print("Creating model...")
    model = TextGuidedSegNet(
        backbone=config['model']['backbone'],
        pretrained=config['model']['pretrained'],
        num_classes=config['model']['num_classes'],
        num_stains=config['model']['num_stains'],
        num_scales=config['model']['num_scales'],
        token_dim=config['model']['token_dim'],
        text_embed_dim=config['model']['text_embed_dim'],
        decoder_channels=config['model']['decoder_channels'],
        use_deep_supervision=config['model']['use_deep_supervision'],
        dropout=config['model']['dropout'],
        use_scale_tokens=config['model'].get('use_scale_tokens', False),
        use_stain_tokens=config['model'].get('use_stain_tokens', False),
    )
    model = model.to(device)

    # Print model info
    params = count_parameters(model)
    print(f"Total parameters: {params['total']:,}")
    print(f"Trainable parameters: {params['trainable']:,}")

    # Create loss function
    criterion = CombinedSegmentationLoss(
        bce_weight=config['loss']['bce_weight'],
        dice_weight=config['loss']['dice_weight'],
        deep_supervision_weights=config['loss']['deep_supervision_weights'],
        token_loss_weight=config['loss']['token_loss_weight'],
        boundary_loss_weight=config['loss']['boundary_loss_weight'],
    )

    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, len(train_loader))

    # Mixed precision scaler
    scaler = GradScaler(enabled=config['training']['use_amp'])

    # Early stopping
    early_stopping = EarlyStopping(
        patience=config['training']['patience'],
        min_delta=config['training']['min_delta'],
        mode='max',
    )

    # Metric logger
    logger = MetricLogger()

    # Training loop
    best_dice = 0.0
    freeze_encoder_epochs = config['training']['freeze_encoder_epochs']

    print("\nStarting training...")
    for epoch in range(1, config['training']['epochs'] + 1):
        # Freeze/unfreeze encoder
        if epoch == 1 and freeze_encoder_epochs > 0:
            print("Freezing encoder for initial epochs...")
            model.freeze_encoder()
        elif epoch == freeze_encoder_epochs + 1:
            print("Unfreezing encoder...")
            model.unfreeze_encoder()

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            scaler, device, config, epoch
        )

        # Validate
        val_metrics, per_class_metrics = validate(
            model, val_loader, criterion, device, config
        )

        # Log metrics
        logger.log(epoch, train_metrics, prefix='train_')
        logger.log(epoch, val_metrics, prefix='val_')

        # Print epoch summary
        print(f"\nEpoch {epoch}/{config['training']['epochs']}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['dice']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['dice']:.4f}")

        # Print per-class metrics
        if config['evaluation']['compute_per_class']:
            print("  Per-class Dice:")
            class_names = {0: 'DT', 1: 'PT', 2: 'CAP', 3: 'TUFT', 4: 'ART', 5: 'PTC'}
            for class_id, metrics in sorted(per_class_metrics.items()):
                name = class_names.get(class_id, f"C{class_id}")
                print(f"    {name}: {metrics.get('dice', 0):.4f}")

        # Save best model
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_metrics,
                str(log_dir / 'best_model.pth')
            )
            print(f"  New best model saved! Dice: {best_dice:.4f}")

        # Save periodic checkpoint
        if epoch % config['logging']['save_interval'] == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_metrics,
                str(log_dir / f'checkpoint_epoch_{epoch}.pth')
            )

        # Early stopping
        if early_stopping(val_metrics['dice']):
            print(f"\nEarly stopping at epoch {epoch}")
            break

    # Save final model
    save_checkpoint(
        model, optimizer, scheduler, epoch, val_metrics,
        str(log_dir / 'final_model.pth')
    )

    print(f"\nTraining complete!")
    print(f"Best validation Dice: {best_dice:.4f}")
    print(f"Logs saved to: {log_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train TextGuidedSegNet')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to config file'
    )
    args = parser.parse_args()

    main(args.config)
