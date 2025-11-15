#!/usr/bin/env python3
"""
Train YOLO11-XS from Scratch

Custom training script for the YOLO11-XS model on chess piece detection.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import argparse
from pathlib import Path
import json
from datetime import datetime

from yolo11_xs_model import create_yolo11_xs
from yolo_dataset import create_dataloaders
from yolo_loss import YOLOLoss


class Trainer:
    """Training manager for YOLO11-XS"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("="*70)
        print("YOLO11-XS Training")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Image size: {config.img_size}")
        print(f"Batch size: {config.batch_size}")
        print(f"Epochs: {config.epochs}")
        print(f"Learning rate: {config.lr}")
        
        # Create output directory
        self.output_dir = Path(config.output_dir) / config.name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir = self.output_dir / 'weights'
        self.weights_dir.mkdir(exist_ok=True)
        
        # Setup tensorboard
        self.writer = SummaryWriter(self.output_dir / 'logs')
        
        # Create model
        print("\n📦 Creating model...")
        self.model = create_yolo11_xs(
            num_classes=config.num_classes,
            alpha=config.alpha,
            img_size=config.img_size
        ).to(self.device)
        
        model_info = self.model.get_model_info()
        print(f"   Parameters: {model_info['total_params']:,}")
        print(f"   Model size: {model_info['model_size_mb']:.2f} MB")
        
        # Create dataloaders
        print("\n📊 Loading data...")
        self.train_loader, self.val_loader, self.train_dataset, self.val_dataset = \
            create_dataloaders(
                data_root=config.data_root,
                batch_size=config.batch_size,
                img_size=config.img_size,
                num_workers=config.num_workers
            )
        
        print(f"   Train: {len(self.train_dataset)} images")
        print(f"   Val: {len(self.val_dataset)} images")
        
        # Create loss function
        self.criterion = YOLOLoss(
            num_classes=config.num_classes,
            img_size=config.img_size,
            strides=self.model.strides
        )
        
        # Create optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.epochs,
            eta_min=config.lr * 0.01
        )
        
        # Training state
        self.start_epoch = 0
        self.best_loss = float('inf')
        self.global_step = 0
        
        # Save config
        with open(self.output_dir / 'config.json', 'w') as f:
            json.dump(vars(config), f, indent=2)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config.epochs}")
        epoch_losses = {
            'loss': 0,
            'box_loss': 0,
            'cls_loss': 0,
            'dfl_loss': 0,
        }
        
        for batch_idx, (images, targets, num_objects) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)
            num_objects = num_objects.to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            
            # Compute loss
            losses = self.criterion(predictions, targets, num_objects)
            loss = losses['loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            
            self.optimizer.step()
            
            # Update metrics
            for key in epoch_losses.keys():
                value = losses[key]
                epoch_losses[key] += value.item() if torch.is_tensor(value) else value
            
            # Update progress bar
            loss_val = losses['loss'].item() if torch.is_tensor(losses['loss']) else losses['loss']
            box_val = losses['box_loss'].item() if torch.is_tensor(losses['box_loss']) else losses['box_loss']
            cls_val = losses['cls_loss'].item() if torch.is_tensor(losses['cls_loss']) else losses['cls_loss']
            
            pbar.set_postfix({
                'loss': f"{loss_val:.4f}",
                'box': f"{box_val:.4f}",
                'cls': f"{cls_val:.4f}",
            })
            
            # Log to tensorboard
            if batch_idx % 10 == 0:
                for key, value in losses.items():
                    scalar_val = value.item() if torch.is_tensor(value) else value
                    self.writer.add_scalar(f'train/{key}', scalar_val, self.global_step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], 
                                     self.global_step)
            
            self.global_step += 1
        
        # Average losses
        num_batches = len(self.train_loader)
        for key in epoch_losses.keys():
            epoch_losses[key] /= num_batches
        
        return epoch_losses
    
    @torch.no_grad()
    def validate(self, epoch):
        """Validate the model"""
        self.model.eval()
        
        val_losses = {
            'loss': 0,
            'box_loss': 0,
            'cls_loss': 0,
            'dfl_loss': 0,
        }
        
        pbar = tqdm(self.val_loader, desc=f"Validation")
        
        for images, targets, num_objects in pbar:
            images = images.to(self.device)
            targets = targets.to(self.device)
            num_objects = num_objects.to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            
            # Compute loss
            losses = self.criterion(predictions, targets, num_objects)
            
            # Update metrics
            for key in val_losses.keys():
                value = losses[key]
                val_losses[key] += value.item() if torch.is_tensor(value) else value
            
            loss_val = losses['loss'].item() if torch.is_tensor(losses['loss']) else losses['loss']
            pbar.set_postfix({'loss': f"{loss_val:.4f}"})
        
        # Average losses
        num_batches = len(self.val_loader)
        for key in val_losses.keys():
            val_losses[key] /= num_batches
        
        # Log to tensorboard
        for key, value in val_losses.items():
            self.writer.add_scalar(f'val/{key}', value, epoch)
        
        return val_losses
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'config': vars(self.config),
        }
        
        # Save last checkpoint
        last_path = self.weights_dir / 'last.pt'
        torch.save(checkpoint, last_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.weights_dir / 'best.pt'
            torch.save(checkpoint, best_path)
            print(f"✅ Saved best model (val_loss: {val_loss:.4f})")
    
    def train(self):
        """Main training loop"""
        print("\n🚀 Starting training...")
        print("="*70)
        
        for epoch in range(self.start_epoch, self.config.epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.epochs}")
            print("-"*70)
            
            # Train
            train_losses = self.train_epoch(epoch)
            
            # Validate
            val_losses = self.validate(epoch)
            
            # Update learning rate
            self.scheduler.step()
            
            # Print epoch summary
            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"  Train loss: {train_losses['loss']:.4f} "
                  f"(box: {train_losses['box_loss']:.4f}, "
                  f"cls: {train_losses['cls_loss']:.4f})")
            print(f"  Val loss: {val_losses['loss']:.4f} "
                  f"(box: {val_losses['box_loss']:.4f}, "
                  f"cls: {val_losses['cls_loss']:.4f})")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint
            is_best = val_losses['loss'] < self.best_loss
            if is_best:
                self.best_loss = val_losses['loss']
            
            self.save_checkpoint(epoch, val_losses['loss'], is_best)
        
        print("\n" + "="*70)
        print("✅ Training complete!")
        print("="*70)
        print(f"Best val loss: {self.best_loss:.4f}")
        print(f"Weights saved to: {self.weights_dir}")
        print(f"Logs saved to: {self.output_dir / 'logs'}")
        
        self.writer.close()


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train YOLO11-XS from scratch')
    
    # Model
    parser.add_argument('--num-classes', type=int, default=12,
                       help='Number of object classes')
    parser.add_argument('--alpha', type=float, default=0.5,
                       help='Width multiplier for model channels')
    parser.add_argument('--img-size', type=int, default=512,
                       help='Input image size')
    
    # Data
    parser.add_argument('--data-root', type=str, default='positions_out',
                       help='Root directory of dataset')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                       help='Weight decay')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='runs/train',
                       help='Output directory')
    parser.add_argument('--name', type=str, default='yolo11xs',
                       help='Experiment name')
    
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_args()
    
    # Check if data exists
    if not os.path.exists(args.data_root):
        print(f"❌ Data directory not found: {args.data_root}")
        print("\nPlease generate data first:")
        print("  python generate_data.py")
        return
    
    # Create trainer and train
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    main()

