#!/usr/bin/env python3
"""
Example: Programmatic Performance Benchmarking

This script demonstrates how to use the benchmarking functions
programmatically in your own code.
"""

import os
from benchmark_performance import (
    benchmark_model,
    MemoryMonitor,
    benchmark_single_inference,
    print_comparison_table,
    plot_comparison
)
from ultralytics import YOLO


def example_single_model_benchmark():
    """Example: Benchmark a single model."""
    
    print("="*70)
    print("Example 1: Single Model Benchmark")
    print("="*70)
    
    model_path = 'runs/detect/chess_piece_detection/weights/best.pt'
    image_path = 'positions_out/images/val/pos_0080.png'
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first: python train_chess_model.py")
        return
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Benchmark the model
    results = benchmark_model(
        model_path,
        image_path,
        batch_sizes=[1, 2, 4, 8],
        num_inference_runs=50,
        num_batch_runs=10
    )
    
    # Print results
    print("\n📊 Results:")
    print(f"   Model size: {results['file_size_mb']:.2f} MB")
    print(f"   Parameters: {results['total_params']:,}")
    print(f"   Loading time: {results['loading']['mean']:.3f} s")
    print(f"   Mean latency: {results['inference']['mean_ms']:.2f} ms")
    print(f"   Throughput: {results['inference']['throughput_fps']:.2f} FPS")
    
    if results['inference']['peak_gpu_memory_mb'] > 0:
        print(f"   Peak GPU memory: {results['inference']['peak_gpu_memory_mb']:.2f} MB")
    
    # Batch results
    if results['batch']:
        print(f"\n📦 Batch Processing:")
        for batch_size, batch_results in sorted(results['batch'].items()):
            print(f"   Batch {batch_size}: {batch_results['throughput_fps']:.2f} FPS")


def example_memory_monitoring():
    """Example: Monitor memory during inference."""
    
    print("\n" + "="*70)
    print("Example 2: Memory Monitoring")
    print("="*70)
    
    model_path = 'runs/detect/chess_piece_detection/weights/best.pt'
    image_path = 'positions_out/images/val/pos_0080.png'
    
    if not os.path.exists(model_path) or not os.path.exists(image_path):
        print("❌ Model or image not found")
        return
    
    # Create memory monitor
    monitor = MemoryMonitor()
    
    # Load model and measure memory
    print("\n📂 Loading model...")
    cpu_before_load = monitor.get_cpu_memory_mb()
    gpu_before_load = monitor.get_gpu_memory_mb()
    
    model = YOLO(model_path)
    
    cpu_after_load = monitor.get_cpu_memory_mb()
    gpu_after_load = monitor.get_gpu_memory_mb()
    
    print(f"   CPU memory for model: {cpu_after_load - cpu_before_load:.2f} MB")
    if monitor.gpu_available:
        print(f"   GPU memory for model: {gpu_after_load - gpu_before_load:.2f} MB")
    
    # Run inference and measure memory
    print("\n⚡ Running inference...")
    monitor.reset_peak_stats()
    
    cpu_before_infer = monitor.get_cpu_memory_mb()
    gpu_before_infer = monitor.get_gpu_memory_mb()
    
    results = model(image_path, verbose=False)
    
    cpu_after_infer = monitor.get_cpu_memory_mb()
    gpu_after_infer = monitor.get_gpu_memory_mb()
    peak_gpu = monitor.get_peak_gpu_memory_mb()
    
    print(f"   CPU memory delta: {cpu_after_infer - cpu_before_infer:.2f} MB")
    if monitor.gpu_available:
        print(f"   GPU memory delta: {gpu_after_infer - gpu_before_infer:.2f} MB")
        print(f"   Peak GPU memory: {peak_gpu:.2f} MB")


def example_compare_two_models():
    """Example: Compare two models."""
    
    print("\n" + "="*70)
    print("Example 3: Compare Two Models")
    print("="*70)
    
    model1_path = 'runs/detect/chess_piece_detection/weights/best.pt'
    model2_path = 'runs/detect/chess_compressed/weights/best.pt'
    image_path = 'positions_out/images/val/pos_0080.png'
    
    # Check if models exist
    if not os.path.exists(model1_path):
        print(f"❌ Model 1 not found: {model1_path}")
        return
    
    if not os.path.exists(model2_path):
        print(f"❌ Model 2 not found: {model2_path}")
        print("Run compression first: python train_compressed_model.py pipeline")
        return
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    print("\n📊 Benchmarking models...")
    
    # Benchmark both models
    results1 = benchmark_model(
        model1_path,
        image_path,
        batch_sizes=[1, 4, 8],
        num_inference_runs=50,
        num_batch_runs=10
    )
    
    results2 = benchmark_model(
        model2_path,
        image_path,
        batch_sizes=[1, 4, 8],
        num_inference_runs=50,
        num_batch_runs=10
    )
    
    # Print comparison
    print_comparison_table(results1, results2, "Original", "Compressed")
    
    # Create plots
    plot_comparison(results1, results2, "Original", "Compressed", 
                   output_path='example_comparison.png')
    
    # Calculate improvements
    size_reduction = (1 - results2['file_size_mb'] / results1['file_size_mb']) * 100
    speedup = results1['inference']['mean_ms'] / results2['inference']['mean_ms']
    
    print("\n🎯 Summary:")
    print(f"   Size reduction: {size_reduction:.1f}%")
    print(f"   Speed improvement: {speedup:.2f}x")
    print(f"   Compressed model is {speedup:.2f}x faster and {size_reduction:.1f}% smaller!")


def example_quick_speed_test():
    """Example: Quick speed test of a model."""
    
    print("\n" + "="*70)
    print("Example 4: Quick Speed Test")
    print("="*70)
    
    model_path = 'runs/detect/chess_piece_detection/weights/best.pt'
    image_path = 'positions_out/images/val/pos_0080.png'
    
    if not os.path.exists(model_path) or not os.path.exists(image_path):
        print("❌ Model or image not found")
        return
    
    print("\n⚡ Running quick speed test (10 runs)...")
    
    model = YOLO(model_path)
    
    # Benchmark with fewer runs for quick test
    results = benchmark_single_inference(
        model,
        image_path,
        num_runs=10,
        warmup_runs=3
    )
    
    print(f"\n📊 Results:")
    print(f"   Mean latency: {results['mean_ms']:.2f} ms")
    print(f"   Std dev: {results['std_ms']:.2f} ms")
    print(f"   Min: {results['min_ms']:.2f} ms")
    print(f"   Max: {results['max_ms']:.2f} ms")
    print(f"   Throughput: {results['throughput_fps']:.2f} FPS")


def main():
    """Run all examples."""
    
    print("="*70)
    print("Performance Benchmarking Examples")
    print("="*70)
    print()
    print("This script demonstrates how to use benchmarking functions")
    print("programmatically in your own code.")
    print()
    
    # Run examples
    example_single_model_benchmark()
    example_memory_monitoring()
    example_compare_two_models()
    example_quick_speed_test()
    
    print("\n" + "="*70)
    print("✅ All Examples Complete!")
    print("="*70)
    print()
    print("💡 Next steps:")
    print("   - Adapt these examples for your own use case")
    print("   - Integrate benchmarking into your training pipeline")
    print("   - Use for model selection and optimization")
    print("   - Profile on target deployment hardware")
    print()


if __name__ == '__main__':
    main()


