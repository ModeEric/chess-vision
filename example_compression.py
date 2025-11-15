#!/usr/bin/env python3
"""
Example: Complete Model Compression Workflow

This script demonstrates the entire process of compressing a YOLO model
using SVD and fine-tuning it.
"""

import os
from ultralytics import YOLO
from compress_model_svd import compress_model, save_compressed_model
from train_compressed_model import train_compressed_model, validate_compressed_model
from compare_models import compare_models


def example_compression_workflow():
    """
    Complete example of model compression workflow.
    """
    
    # Configuration
    original_model_path = 'runs/detect/chess_piece_detection/weights/best.pt'
    compressed_model_path = 'runs/detect/chess_piece_detection/weights/best_compressed_example.pt'
    data_config = 'chess_dataset.yaml'
    energy_threshold = 0.95  # Keep 95% of energy
    
    print("="*70)
    print("Example: Complete Model Compression Workflow")
    print("="*70)
    
    # Check if original model exists
    if not os.path.exists(original_model_path):
        print(f"\n❌ Original model not found: {original_model_path}")
        print("\nPlease train the original model first:")
        print("  python train_chess_model.py")
        return
    
    # -------------------------------------------------------------------------
    # Step 1: Load and Inspect Original Model
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("Step 1: Load Original Model")
    print("="*70)
    
    print(f"\n📂 Loading: {original_model_path}")
    yolo_model = YOLO(original_model_path)
    original_params = sum(p.numel() for p in yolo_model.model.parameters())
    print(f"✓ Original model parameters: {original_params:,}")
    print(f"✓ Original model size: {original_params * 4 / (1024**2):.2f} MB")
    
    # -------------------------------------------------------------------------
    # Step 2: Compress Model with SVD
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("Step 2: Compress Model with SVD")
    print("="*70)
    
    print(f"\n🔄 Applying SVD compression (energy threshold: {energy_threshold*100:.0f}%)...")
    
    compressed_model, stats = compress_model(
        yolo_model.model,
        energy_threshold=energy_threshold,
        max_rank=None,
        min_channels=16,
        verbose=True
    )
    
    print(f"\n✅ Compression complete!")
    print(f"   Layers compressed: {stats['layers_compressed']}")
    print(f"   Parameter reduction: {stats['total_compression_ratio']*100:.2f}%")
    
    # -------------------------------------------------------------------------
    # Step 3: Save Compressed Model
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("Step 3: Save Compressed Model")
    print("="*70)
    
    save_compressed_model(
        yolo_model,
        compressed_model,
        compressed_model_path,
        metadata={
            'energy_threshold': energy_threshold,
            'original_params': stats['original_params'],
            'compressed_params': stats['compressed_params'],
            'compression_ratio': stats['total_compression_ratio'],
        }
    )
    
    # -------------------------------------------------------------------------
    # Step 4: Validate Compressed Model (Before Fine-tuning)
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("Step 4: Validate Compressed Model (Before Fine-tuning)")
    print("="*70)
    
    print("\n📊 Evaluating compressed model on validation set...")
    results_before = validate_compressed_model(compressed_model_path, data_config)
    
    print(f"\n📈 Results (before fine-tuning):")
    print(f"   mAP50: {results_before.box.map50:.4f}")
    print(f"   mAP50-95: {results_before.box.map:.4f}")
    
    # -------------------------------------------------------------------------
    # Step 5: Fine-tune Compressed Model
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("Step 5: Fine-tune Compressed Model")
    print("="*70)
    
    print("\n🏋️  Starting fine-tuning (this may take several minutes)...")
    print("   Epochs: 30 (fewer than original training)")
    print("   Learning rate: 0.0005 (lower than original)")
    
    train_results = train_compressed_model(
        compressed_model_path,
        data_config=data_config,
        epochs=30,  # Fewer epochs for example
        imgsz=512,
        batch=16,
        name='chess_compressed_example'
    )
    
    # -------------------------------------------------------------------------
    # Step 6: Validate Fine-tuned Model
    # -------------------------------------------------------------------------
    fine_tuned_path = 'runs/detect/chess_compressed_example/weights/best.pt'
    
    if os.path.exists(fine_tuned_path):
        print("\n" + "="*70)
        print("Step 6: Validate Fine-tuned Model")
        print("="*70)
        
        print("\n📊 Evaluating fine-tuned model...")
        results_after = validate_compressed_model(fine_tuned_path, data_config)
        
        print(f"\n📈 Results (after fine-tuning):")
        print(f"   mAP50: {results_after.box.map50:.4f}")
        print(f"   mAP50-95: {results_after.box.map:.4f}")
        
        # Compare before and after
        print("\n" + "="*70)
        print("Fine-tuning Impact")
        print("="*70)
        print(f"   Before: mAP50 = {results_before.box.map50:.4f}")
        print(f"   After:  mAP50 = {results_after.box.map50:.4f}")
        print(f"   Improvement: {(results_after.box.map50 - results_before.box.map50):.4f}")
    
    # -------------------------------------------------------------------------
    # Step 7: Compare Original vs Compressed
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("Step 7: Compare Original vs Compressed Models")
    print("="*70)
    
    if os.path.exists(fine_tuned_path):
        print("\n🔍 Running comprehensive comparison...")
        comparison = compare_models(
            original_model_path,
            fine_tuned_path,
            data_config,
            num_benchmark_runs=50
        )
        
        # Summary
        print("\n" + "="*70)
        print("🎉 Compression Workflow Complete!")
        print("="*70)
        
        print(f"\n📊 Final Results:")
        print(f"   Parameter reduction: {comparison['param_reduction']*100:.1f}%")
        print(f"   Size reduction: {comparison['size_reduction']*100:.1f}%")
        
        if 'speedup' in comparison:
            print(f"   Speed improvement: {comparison['speedup']:.2f}x")
        
        if 'accuracy' in comparison['model1'] and 'accuracy' in comparison['model2']:
            map_diff = comparison['model2']['accuracy']['map50'] - comparison['model1']['accuracy']['map50']
            print(f"   mAP50 difference: {map_diff:+.4f} ({map_diff/comparison['model1']['accuracy']['map50']*100:+.1f}%)")
            
            if abs(map_diff) < 0.01:
                print("\n   ✅ Excellent! Accuracy maintained with smaller model.")
            elif abs(map_diff) < 0.03:
                print("\n   ✅ Good! Minor accuracy drop for significant size reduction.")
            else:
                print("\n   ⚠️  Noticeable accuracy drop. Consider:")
                print("      - Increasing energy threshold (e.g., 0.99)")
                print("      - Fine-tuning for more epochs")
                print("      - Generating more training data")
        
        print(f"\n📁 Models saved:")
        print(f"   Original: {original_model_path}")
        print(f"   Compressed: {compressed_model_path}")
        print(f"   Fine-tuned: {fine_tuned_path}")
        
        print(f"\n💡 Next steps:")
        print(f"   1. Test on real images: python inference_demo.py image.png {fine_tuned_path}")
        print(f"   2. Export for deployment: yolo export model={fine_tuned_path} format=onnx")
        print(f"   3. Deploy to your application!")


if __name__ == '__main__':
    example_compression_workflow()

