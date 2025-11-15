#!/usr/bin/env python3
"""
Train SVD-Compressed YOLO Model

This script trains (fine-tunes) a compressed YOLO model that has been
compressed using SVD rank reduction.
"""

import os
import sys
from ultralytics import YOLO
import torch


def train_compressed_model(compressed_model_path, data_config='chess_dataset.yaml',
                          epochs=50, imgsz=512, batch=16, **kwargs):
    """
    Train/fine-tune a compressed model.
    
    Args:
        compressed_model_path: Path to compressed model weights
        data_config: Path to dataset YAML
        epochs: Number of training epochs (usually fewer than initial training)
        imgsz: Image size
        batch: Batch size
        **kwargs: Additional training arguments
    
    Returns:
        Training results
    """
    
    print("="*70)
    print("Training SVD-Compressed Model")
    print("="*70)
    
    if not os.path.exists(compressed_model_path):
        print(f"\n❌ Compressed model not found: {compressed_model_path}")
        print("\nPlease run compression first:")
        print("  python compress_model_svd.py")
        return None
    
    print(f"\n📂 Loading compressed model: {compressed_model_path}")
    
    # Load the compressed model
    try:
        model = YOLO(compressed_model_path)
    except Exception as e:
        print(f"\n⚠️  Failed to load as YOLO model: {e}")
        print("Trying to load as PyTorch state dict...")
        
        # Load base model and apply compressed weights
        model = YOLO('yolo11n.yaml')  # Start with architecture
        checkpoint = torch.load(compressed_model_path)
        
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            model.model.load_state_dict(checkpoint['model'])
        else:
            model.model.load_state_dict(checkpoint)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.model.parameters())
    print(f"📊 Model parameters: {total_params:,}")
    print(f"📏 Model size: {total_params * 4 / (1024**2):.2f} MB")
    
    # Training configuration
    config = {
        'data': data_config,
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch,
        'patience': 20,  # Early stopping
        'optimizer': 'AdamW',
        'lr0': 0.0005,  # Lower learning rate for fine-tuning
        'lrf': 0.01,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'project': 'runs/detect',
        'name': 'chess_compressed',
        'exist_ok': False,
        'pretrained': False,  # Already have weights
        'verbose': True,
        'val': True,
        'save': True,
        'plots': True,
    }
    
    # Override with user arguments
    config.update(kwargs)
    
    print(f"\n🏋️  Training Configuration:")
    print(f"   Dataset: {config['data']}")
    print(f"   Epochs: {config['epochs']}")
    print(f"   Image size: {config['imgsz']}")
    print(f"   Batch size: {config['batch']}")
    print(f"   Learning rate: {config['lr0']}")
    print(f"   Output: {config['project']}/{config['name']}")
    
    # Train
    print("\n🚀 Starting fine-tuning...\n")
    results = model.train(**config)
    
    print("\n" + "="*70)
    print("✅ Training Complete!")
    print("="*70)
    print(f"\n📁 Results saved to: {config['project']}/{config['name']}")
    print(f"🎯 Best model: {config['project']}/{config['name']}/weights/best.pt")
    
    return results


def validate_compressed_model(model_path, data_config='chess_dataset.yaml'):
    """Validate a compressed model."""
    print("="*70)
    print("Validating Compressed Model")
    print("="*70)
    
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found: {model_path}")
        return None
    
    print(f"\n📂 Loading model: {model_path}")
    model = YOLO(model_path)
    
    print(f"📊 Running validation on {data_config}...\n")
    results = model.val(data=data_config)
    
    print("\n" + "="*70)
    print("Validation Results")
    print("="*70)
    print(f"   mAP50: {results.box.map50:.4f}")
    print(f"   mAP50-95: {results.box.map:.4f}")
    print(f"   Precision: {results.box.mp:.4f}")
    print(f"   Recall: {results.box.mr:.4f}")
    
    return results


def compress_and_train_pipeline(original_model_path, energy_threshold=0.95,
                                fine_tune_epochs=50, data_config='chess_dataset.yaml'):
    """
    Complete pipeline: compress model and then fine-tune it.
    
    Args:
        original_model_path: Path to original trained model
        energy_threshold: Energy preservation for SVD (0-1)
        fine_tune_epochs: Number of epochs for fine-tuning
        data_config: Dataset configuration
    """
    import compress_model_svd
    
    print("="*70)
    print("Complete Compression + Fine-tuning Pipeline")
    print("="*70)
    
    # Step 1: Compress model
    print("\n📦 Step 1: Compressing model with SVD...\n")
    
    yolo_model = YOLO(original_model_path)
    compressed_model, stats = compress_model_svd.compress_model(
        yolo_model.model,
        energy_threshold=energy_threshold,
        verbose=True
    )
    
    # Save compressed model
    compressed_path = original_model_path.replace('.pt', f'_compressed_{int(energy_threshold*100)}.pt')
    compress_model_svd.save_compressed_model(
        yolo_model, 
        compressed_model, 
        compressed_path,
        metadata={'energy_threshold': energy_threshold}
    )
    
    print(f"\n✅ Compression complete!")
    print(f"   Original params: {stats['original_params']:,}")
    print(f"   Compressed params: {stats['compressed_params']:,}")
    print(f"   Compression ratio: {stats['total_compression_ratio']*100:.1f}%")
    
    # Step 2: Validate compressed model (before fine-tuning)
    print("\n" + "="*70)
    print("📊 Step 2: Validating compressed model (before fine-tuning)...\n")
    
    results_before = validate_compressed_model(compressed_path, data_config)
    
    # Step 3: Fine-tune compressed model
    print("\n" + "="*70)
    print("🏋️  Step 3: Fine-tuning compressed model...\n")
    
    results_train = train_compressed_model(
        compressed_path,
        data_config=data_config,
        epochs=fine_tune_epochs,
        imgsz=512,
        batch=16
    )
    
    # Step 4: Validate fine-tuned model
    fine_tuned_path = f"runs/detect/chess_compressed/weights/best.pt"
    
    if os.path.exists(fine_tuned_path):
        print("\n" + "="*70)
        print("📊 Step 4: Validating fine-tuned model...\n")
        
        results_after = validate_compressed_model(fine_tuned_path, data_config)
        
        # Compare results
        print("\n" + "="*70)
        print("📈 Performance Comparison")
        print("="*70)
        print(f"   Before fine-tuning - mAP50: {results_before.box.map50:.4f}")
        print(f"   After fine-tuning  - mAP50: {results_after.box.map50:.4f}")
        print(f"   Improvement: {(results_after.box.map50 - results_before.box.map50):.4f}")
    
    print("\n" + "="*70)
    print("🎉 Pipeline Complete!")
    print("="*70)
    print(f"\n📁 Compressed model: {compressed_path}")
    print(f"📁 Fine-tuned model: {fine_tuned_path}")
    
    return compressed_path, fine_tuned_path


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train SVD-compressed YOLO model')
    parser.add_argument('command', choices=['train', 'validate', 'pipeline'],
                       help='Command to run')
    parser.add_argument('--model', type=str, 
                       default='runs/detect/chess_piece_detection/weights/best_compressed.pt',
                       help='Path to compressed model')
    parser.add_argument('--data', type=str, default='chess_dataset.yaml',
                       help='Path to dataset YAML')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--imgsz', type=int, default=512,
                       help='Image size')
    parser.add_argument('--energy', type=float, default=0.95,
                       help='Energy threshold for compression (pipeline only)')
    parser.add_argument('--original', type=str,
                       default='runs/detect/chess_piece_detection/weights/best.pt',
                       help='Original model path (for pipeline)')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_compressed_model(
            args.model,
            data_config=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz
        )
    
    elif args.command == 'validate':
        validate_compressed_model(args.model, args.data)
    
    elif args.command == 'pipeline':
        compress_and_train_pipeline(
            args.original,
            energy_threshold=args.energy,
            fine_tune_epochs=args.epochs,
            data_config=args.data
        )


if __name__ == '__main__':
    if len(sys.argv) == 1:
        # Default: run pipeline
        print("Running default pipeline...\n")
        original_model = 'runs/detect/chess_piece_detection/weights/best.pt'
        
        if not os.path.exists(original_model):
            print(f"❌ Original model not found: {original_model}")
            print("\nPlease train the original model first:")
            print("  python train_chess_model.py")
            print("\nOr specify a model path:")
            print("  python train_compressed_model.py pipeline --original your_model.pt")
        else:
            compress_and_train_pipeline(original_model)
    else:
        main()

