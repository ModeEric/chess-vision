#!/usr/bin/env python3
"""
Model Comparison Tool

Compare two YOLO models in terms of:
- Model size (parameters, disk size)
- Inference speed
- Accuracy metrics (mAP, precision, recall)
- Visual results
"""

import os
import time
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def get_model_info(model_path):
    """Get basic information about a model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Load model
    model = YOLO(model_path)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    
    # Get file size
    file_size_mb = os.path.getsize(model_path) / (1024**2)
    
    # Get model size in memory (float32)
    memory_size_mb = total_params * 4 / (1024**2)
    
    info = {
        'path': model_path,
        'model': model,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'file_size_mb': file_size_mb,
        'memory_size_mb': memory_size_mb,
    }
    
    return info


def benchmark_inference_speed(model, image_path, num_runs=100, warmup_runs=10):
    """Benchmark inference speed."""
    print(f"   Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        _ = model(image_path, verbose=False)
    
    print(f"   Benchmarking {num_runs} iterations...")
    times = []
    
    for _ in range(num_runs):
        start = time.time()
        _ = model(image_path, verbose=False)
        end = time.time()
        times.append(end - start)
    
    times = np.array(times)
    
    return {
        'mean_ms': np.mean(times) * 1000,
        'std_ms': np.std(times) * 1000,
        'min_ms': np.min(times) * 1000,
        'max_ms': np.max(times) * 1000,
        'median_ms': np.median(times) * 1000,
    }


def evaluate_model(model, data_config='chess_dataset.yaml'):
    """Evaluate model on validation set."""
    print(f"   Running validation on {data_config}...")
    results = model.val(data=data_config, verbose=False)
    
    return {
        'map50': results.box.map50,
        'map50_95': results.box.map,
        'precision': results.box.mp,
        'recall': results.box.mr,
        'fitness': results.fitness,
    }


def compare_models(model1_path, model2_path, data_config='chess_dataset.yaml',
                  benchmark_image=None, num_benchmark_runs=100):
    """
    Comprehensive comparison of two models.
    
    Args:
        model1_path: Path to first model (e.g., original)
        model2_path: Path to second model (e.g., compressed)
        data_config: Dataset configuration for evaluation
        benchmark_image: Image for speed benchmarking
        num_benchmark_runs: Number of runs for benchmarking
    
    Returns:
        Comparison results dictionary
    """
    print("="*70)
    print("Model Comparison")
    print("="*70)
    
    # Load models
    print(f"\n📂 Loading models...")
    print(f"   Model 1: {model1_path}")
    info1 = get_model_info(model1_path)
    print(f"   Model 2: {model2_path}")
    info2 = get_model_info(model2_path)
    
    results = {
        'model1': {'path': model1_path},
        'model2': {'path': model2_path},
    }
    
    # Compare model sizes
    print(f"\n📊 Model Size Comparison")
    print("="*70)
    print(f"{'Metric':<30} {'Model 1':>20} {'Model 2':>20}")
    print("-"*70)
    
    print(f"{'Total Parameters':<30} {info1['total_params']:>20,} {info2['total_params']:>20,}")
    print(f"{'Trainable Parameters':<30} {info1['trainable_params']:>20,} {info2['trainable_params']:>20,}")
    print(f"{'File Size (MB)':<30} {info1['file_size_mb']:>20.2f} {info2['file_size_mb']:>20.2f}")
    print(f"{'Memory Size (MB)':<30} {info1['memory_size_mb']:>20.2f} {info2['memory_size_mb']:>20.2f}")
    
    param_reduction = 1 - (info2['total_params'] / info1['total_params'])
    size_reduction = 1 - (info2['file_size_mb'] / info1['file_size_mb'])
    
    print("-"*70)
    print(f"{'Parameter Reduction':<30} {param_reduction*100:>19.2f}%")
    print(f"{'Size Reduction':<30} {size_reduction*100:>19.2f}%")
    
    results['model1']['params'] = info1['total_params']
    results['model1']['size_mb'] = info1['file_size_mb']
    results['model2']['params'] = info2['total_params']
    results['model2']['size_mb'] = info2['file_size_mb']
    results['param_reduction'] = param_reduction
    results['size_reduction'] = size_reduction
    
    # Benchmark inference speed
    if benchmark_image is None:
        # Try to find a validation image
        possible_images = [
            'positions_out/images/val/pos_0080.png',
            'positions_out/images/val/pos_0081.png',
            'positions_out/pos_0001.png',
        ]
        for img in possible_images:
            if os.path.exists(img):
                benchmark_image = img
                break
    
    if benchmark_image and os.path.exists(benchmark_image):
        print(f"\n⚡ Inference Speed Comparison")
        print("="*70)
        print(f"Benchmark image: {benchmark_image}")
        print(f"Number of runs: {num_benchmark_runs}\n")
        
        print("Model 1:")
        speed1 = benchmark_inference_speed(info1['model'], benchmark_image, num_benchmark_runs)
        
        print("Model 2:")
        speed2 = benchmark_inference_speed(info2['model'], benchmark_image, num_benchmark_runs)
        
        print(f"\n{'Metric':<30} {'Model 1':>20} {'Model 2':>20}")
        print("-"*70)
        print(f"{'Mean (ms)':<30} {speed1['mean_ms']:>20.2f} {speed2['mean_ms']:>20.2f}")
        print(f"{'Std (ms)':<30} {speed1['std_ms']:>20.2f} {speed2['std_ms']:>20.2f}")
        print(f"{'Median (ms)':<30} {speed1['median_ms']:>20.2f} {speed2['median_ms']:>20.2f}")
        print(f"{'Min (ms)':<30} {speed1['min_ms']:>20.2f} {speed2['min_ms']:>20.2f}")
        print(f"{'Max (ms)':<30} {speed1['max_ms']:>20.2f} {speed2['max_ms']:>20.2f}")
        
        speedup = speed1['mean_ms'] / speed2['mean_ms']
        print("-"*70)
        print(f"{'Speedup':<30} {speedup:>20.2f}x")
        
        results['model1']['speed'] = speed1
        results['model2']['speed'] = speed2
        results['speedup'] = speedup
    else:
        print(f"\n⚠️  No benchmark image found. Skipping speed comparison.")
    
    # Evaluate accuracy
    if data_config and os.path.exists(data_config):
        print(f"\n🎯 Accuracy Comparison")
        print("="*70)
        
        print("\nModel 1:")
        accuracy1 = evaluate_model(info1['model'], data_config)
        
        print("\nModel 2:")
        accuracy2 = evaluate_model(info2['model'], data_config)
        
        print(f"\n{'Metric':<30} {'Model 1':>20} {'Model 2':>20} {'Difference':>15}")
        print("-"*85)
        print(f"{'mAP50':<30} {accuracy1['map50']:>20.4f} {accuracy2['map50']:>20.4f} "
              f"{accuracy2['map50']-accuracy1['map50']:>15.4f}")
        print(f"{'mAP50-95':<30} {accuracy1['map50_95']:>20.4f} {accuracy2['map50_95']:>20.4f} "
              f"{accuracy2['map50_95']-accuracy1['map50_95']:>15.4f}")
        print(f"{'Precision':<30} {accuracy1['precision']:>20.4f} {accuracy2['precision']:>20.4f} "
              f"{accuracy2['precision']-accuracy1['precision']:>15.4f}")
        print(f"{'Recall':<30} {accuracy1['recall']:>20.4f} {accuracy2['recall']:>20.4f} "
              f"{accuracy2['recall']-accuracy1['recall']:>15.4f}")
        
        results['model1']['accuracy'] = accuracy1
        results['model2']['accuracy'] = accuracy2
    else:
        print(f"\n⚠️  Dataset config not found. Skipping accuracy comparison.")
    
    # Summary
    print("\n" + "="*70)
    print("📈 Summary")
    print("="*70)
    print(f"Parameter Reduction: {param_reduction*100:.1f}%")
    print(f"Size Reduction: {size_reduction*100:.1f}%")
    
    if 'speedup' in results:
        print(f"Speed Improvement: {results['speedup']:.2f}x")
    
    if 'accuracy' in results['model1'] and 'accuracy' in results['model2']:
        map_diff = results['model2']['accuracy']['map50'] - results['model1']['accuracy']['map50']
        print(f"mAP50 Difference: {map_diff:+.4f}")
        
        if map_diff >= -0.01:  # Less than 1% drop
            print("✅ Accuracy maintained!")
        elif map_diff >= -0.05:  # Less than 5% drop
            print("⚠️  Minor accuracy drop (acceptable)")
        else:
            print("❌ Significant accuracy drop (consider retraining)")
    
    return results


def plot_comparison(results, output_path='model_comparison.png'):
    """Create visualization of model comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
    
    # 1. Model Size Comparison
    ax = axes[0, 0]
    models = ['Model 1', 'Model 2']
    params = [results['model1']['params'] / 1e6, results['model2']['params'] / 1e6]
    bars = ax.bar(models, params, color=['#1f77b4', '#ff7f0e'])
    ax.set_ylabel('Parameters (Millions)')
    ax.set_title('Model Size (Parameters)')
    ax.bar_label(bars, fmt='%.2fM')
    
    # 2. File Size Comparison
    ax = axes[0, 1]
    sizes = [results['model1']['size_mb'], results['model2']['size_mb']]
    bars = ax.bar(models, sizes, color=['#1f77b4', '#ff7f0e'])
    ax.set_ylabel('Size (MB)')
    ax.set_title('File Size')
    ax.bar_label(bars, fmt='%.2f MB')
    
    # 3. Inference Speed Comparison
    if 'speed' in results['model1']:
        ax = axes[1, 0]
        speeds = [results['model1']['speed']['mean_ms'], results['model2']['speed']['mean_ms']]
        bars = ax.bar(models, speeds, color=['#1f77b4', '#ff7f0e'])
        ax.set_ylabel('Inference Time (ms)')
        ax.set_title('Inference Speed')
        ax.bar_label(bars, fmt='%.2f ms')
    else:
        axes[1, 0].text(0.5, 0.5, 'Speed data not available', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Inference Speed')
    
    # 4. Accuracy Comparison
    if 'accuracy' in results['model1']:
        ax = axes[1, 1]
        metrics = ['mAP50', 'mAP50-95', 'Precision', 'Recall']
        model1_acc = [
            results['model1']['accuracy']['map50'],
            results['model1']['accuracy']['map50_95'],
            results['model1']['accuracy']['precision'],
            results['model1']['accuracy']['recall'],
        ]
        model2_acc = [
            results['model2']['accuracy']['map50'],
            results['model2']['accuracy']['map50_95'],
            results['model2']['accuracy']['precision'],
            results['model2']['accuracy']['recall'],
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, model1_acc, width, label='Model 1', color='#1f77b4')
        bars2 = ax.bar(x + width/2, model2_acc, width, label='Model 2', color='#ff7f0e')
        
        ax.set_ylabel('Score')
        ax.set_title('Accuracy Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.0])
    else:
        axes[1, 1].text(0.5, 0.5, 'Accuracy data not available', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Accuracy Metrics')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Comparison plot saved to: {output_path}")
    
    return fig


def main():
    """Main function."""
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python compare_models.py <model1_path> <model2_path> [data_config]")
        print("\nExample:")
        print("  python compare_models.py \\")
        print("    runs/detect/chess_piece_detection/weights/best.pt \\")
        print("    runs/detect/chess_compressed/weights/best.pt \\")
        print("    chess_dataset.yaml")
        return
    
    model1_path = sys.argv[1]
    model2_path = sys.argv[2]
    data_config = sys.argv[3] if len(sys.argv) > 3 else 'chess_dataset.yaml'
    
    # Run comparison
    results = compare_models(model1_path, model2_path, data_config, num_benchmark_runs=50)
    
    # Create visualization
    plot_comparison(results)
    
    print("\n✅ Comparison complete!")


if __name__ == '__main__':
    main()

