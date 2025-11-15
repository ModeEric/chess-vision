#!/usr/bin/env python3
"""
Performance Benchmarking Tool

Comprehensive benchmarking of YOLO models focusing on:
- Inference speed (latency)
- Memory usage (RAM and VRAM)
- Throughput (images/second)
- Batch processing performance
- Model loading time

Usage:
    python benchmark_performance.py model1.pt model2.pt
"""

import os
import sys
import time
import torch
import psutil
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path
import gc


class MemoryMonitor:
    """Monitor memory usage during inference."""
    
    def __init__(self):
        self.process = psutil.Process()
        self.gpu_available = torch.cuda.is_available()
    
    def get_cpu_memory_mb(self):
        """Get current CPU memory usage in MB."""
        return self.process.memory_info().rss / (1024 ** 2)
    
    def get_gpu_memory_mb(self):
        """Get current GPU memory usage in MB."""
        if self.gpu_available:
            return torch.cuda.memory_allocated() / (1024 ** 2)
        return 0.0
    
    def get_gpu_memory_reserved_mb(self):
        """Get reserved GPU memory in MB."""
        if self.gpu_available:
            return torch.cuda.memory_reserved() / (1024 ** 2)
        return 0.0
    
    def reset_peak_stats(self):
        """Reset peak memory statistics."""
        if self.gpu_available:
            torch.cuda.reset_peak_memory_stats()
    
    def get_peak_gpu_memory_mb(self):
        """Get peak GPU memory usage in MB."""
        if self.gpu_available:
            return torch.cuda.max_memory_allocated() / (1024 ** 2)
        return 0.0


def benchmark_loading_time(model_path, num_runs=5):
    """Benchmark model loading time."""
    print(f"   Benchmarking loading time ({num_runs} runs)...")
    
    times = []
    for _ in range(num_runs):
        # Clear any cached models
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        start = time.time()
        model = YOLO(model_path)
        end = time.time()
        times.append(end - start)
        
        # Clean up
        del model
        gc.collect()
    
    return {
        'mean': np.mean(times),
        'std': np.std(times),
        'min': np.min(times),
        'max': np.max(times),
    }


def benchmark_single_inference(model, image_path, num_runs=100, warmup_runs=10):
    """Benchmark single image inference speed and memory."""
    print(f"   Running {warmup_runs} warmup iterations...")
    
    memory_monitor = MemoryMonitor()
    
    # Warmup
    for _ in range(warmup_runs):
        _ = model(image_path, verbose=False)
    
    # Reset memory stats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    memory_monitor.reset_peak_stats()
    
    # Benchmark
    print(f"   Benchmarking {num_runs} iterations...")
    times = []
    cpu_memory_before = memory_monitor.get_cpu_memory_mb()
    gpu_memory_before = memory_monitor.get_gpu_memory_mb()
    
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = model(image_path, verbose=False)
        end = time.perf_counter()
        times.append(end - start)
    
    cpu_memory_after = memory_monitor.get_cpu_memory_mb()
    gpu_memory_after = memory_monitor.get_gpu_memory_mb()
    peak_gpu_memory = memory_monitor.get_peak_gpu_memory_mb()
    
    times = np.array(times) * 1000  # Convert to milliseconds
    
    return {
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'median_ms': np.median(times),
        'p95_ms': np.percentile(times, 95),
        'p99_ms': np.percentile(times, 99),
        'throughput_fps': 1000.0 / np.mean(times),
        'cpu_memory_delta_mb': cpu_memory_after - cpu_memory_before,
        'gpu_memory_delta_mb': gpu_memory_after - gpu_memory_before,
        'peak_gpu_memory_mb': peak_gpu_memory,
    }


def benchmark_batch_inference(model, image_path, batch_sizes=[1, 2, 4, 8, 16], num_runs=20):
    """Benchmark batch inference performance."""
    print(f"   Benchmarking batch processing...")
    
    results = {}
    
    for batch_size in batch_sizes:
        print(f"      Batch size {batch_size}...")
        
        # Create batch by duplicating image paths
        batch = [image_path] * batch_size
        
        # Warmup
        for _ in range(5):
            try:
                _ = model(batch, verbose=False)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"         Skipping (OOM)")
                    break
        else:
            # Benchmark
            times = []
            for _ in range(num_runs):
                try:
                    start = time.perf_counter()
                    _ = model(batch, verbose=False)
                    end = time.perf_counter()
                    times.append(end - start)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(f"         OOM during benchmark")
                        break
            
            if times:
                times = np.array(times) * 1000  # Convert to ms
                results[batch_size] = {
                    'mean_ms': np.mean(times),
                    'std_ms': np.std(times),
                    'throughput_fps': batch_size * 1000.0 / np.mean(times),
                    'latency_per_image_ms': np.mean(times) / batch_size,
                }
        
        # Clean up memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return results


def get_model_info(model_path):
    """Get model size and parameter information."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # File size
    file_size_mb = os.path.getsize(model_path) / (1024 ** 2)
    
    # Load model and count parameters
    model = YOLO(model_path)
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    
    return {
        'path': model_path,
        'file_size_mb': file_size_mb,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model': model,
    }


def print_comparison_table(results1, results2, model1_name="Model 1", model2_name="Model 2"):
    """Print comparison table."""
    
    def format_speedup(val1, val2):
        """Calculate and format speedup (lower is better for time)."""
        if val2 > 0:
            speedup = val1 / val2
            return f"{speedup:.2f}x"
        return "N/A"
    
    print("\n" + "="*90)
    print(f"{'Metric':<35} {model1_name:>20} {model2_name:>20} {'Speedup':>10}")
    print("="*90)
    
    # Model size
    print(f"{'File Size (MB)':<35} {results1['file_size_mb']:>20.2f} {results2['file_size_mb']:>20.2f} "
          f"{results1['file_size_mb']/results2['file_size_mb']:>9.2f}x")
    print(f"{'Parameters':<35} {results1['total_params']:>20,} {results2['total_params']:>20,} "
          f"{results1['total_params']/results2['total_params']:>9.2f}x")
    
    # Loading time
    print()
    print(f"{'Loading Time (s)':<35} {results1['loading']['mean']:>20.3f} {results2['loading']['mean']:>20.3f} "
          f"{format_speedup(results1['loading']['mean'], results2['loading']['mean']):>10}")
    
    # Inference speed
    print()
    print(f"{'Mean Latency (ms)':<35} {results1['inference']['mean_ms']:>20.2f} {results2['inference']['mean_ms']:>20.2f} "
          f"{format_speedup(results1['inference']['mean_ms'], results2['inference']['mean_ms']):>10}")
    print(f"{'Median Latency (ms)':<35} {results1['inference']['median_ms']:>20.2f} {results2['inference']['median_ms']:>20.2f} "
          f"{format_speedup(results1['inference']['median_ms'], results2['inference']['median_ms']):>10}")
    print(f"{'Std Dev (ms)':<35} {results1['inference']['std_ms']:>20.2f} {results2['inference']['std_ms']:>20.2f}")
    print(f"{'Min Latency (ms)':<35} {results1['inference']['min_ms']:>20.2f} {results2['inference']['min_ms']:>20.2f}")
    print(f"{'Max Latency (ms)':<35} {results1['inference']['max_ms']:>20.2f} {results2['inference']['max_ms']:>20.2f}")
    print(f"{'P95 Latency (ms)':<35} {results1['inference']['p95_ms']:>20.2f} {results2['inference']['p95_ms']:>20.2f}")
    print(f"{'P99 Latency (ms)':<35} {results1['inference']['p99_ms']:>20.2f} {results2['inference']['p99_ms']:>20.2f}")
    
    # Throughput
    print()
    print(f"{'Throughput (FPS)':<35} {results1['inference']['throughput_fps']:>20.2f} {results2['inference']['throughput_fps']:>20.2f} "
          f"{results2['inference']['throughput_fps']/results1['inference']['throughput_fps']:>9.2f}x")
    
    # Memory
    print()
    print(f"{'CPU Memory Delta (MB)':<35} {results1['inference']['cpu_memory_delta_mb']:>20.2f} "
          f"{results2['inference']['cpu_memory_delta_mb']:>20.2f}")
    
    if torch.cuda.is_available():
        print(f"{'GPU Memory Delta (MB)':<35} {results1['inference']['gpu_memory_delta_mb']:>20.2f} "
              f"{results2['inference']['gpu_memory_delta_mb']:>20.2f}")
        print(f"{'Peak GPU Memory (MB)':<35} {results1['inference']['peak_gpu_memory_mb']:>20.2f} "
              f"{results2['inference']['peak_gpu_memory_mb']:>20.2f} "
              f"{results1['inference']['peak_gpu_memory_mb']/results2['inference']['peak_gpu_memory_mb']:>9.2f}x")
    
    print("="*90)


def print_batch_comparison(batch_results1, batch_results2, model1_name="Model 1", model2_name="Model 2"):
    """Print batch inference comparison."""
    
    if not batch_results1 or not batch_results2:
        return
    
    print("\n" + "="*90)
    print("Batch Processing Performance")
    print("="*90)
    print(f"{'Batch Size':<12} {model1_name + ' Latency (ms)':>20} {model2_name + ' Latency (ms)':>20} "
          f"{'Speedup':>10} {'Throughput Gain':>15}")
    print("-"*90)
    
    for batch_size in sorted(set(batch_results1.keys()) & set(batch_results2.keys())):
        r1 = batch_results1[batch_size]
        r2 = batch_results2[batch_size]
        speedup = r1['mean_ms'] / r2['mean_ms']
        throughput_gain = r2['throughput_fps'] / r1['throughput_fps']
        
        print(f"{batch_size:<12} {r1['mean_ms']:>20.2f} {r2['mean_ms']:>20.2f} "
              f"{speedup:>9.2f}x {throughput_gain:>14.2f}x")
    
    print("="*90)


def plot_comparison(results1, results2, model1_name="Model 1", model2_name="Model 2", 
                   output_path='performance_comparison.png'):
    """Create comprehensive comparison plots."""
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    model_names = [model1_name, model2_name]
    colors = ['#1f77b4', '#ff7f0e']
    
    # 1. Model Size Comparison
    ax = fig.add_subplot(gs[0, 0])
    sizes = [results1['file_size_mb'], results2['file_size_mb']]
    bars = ax.bar(model_names, sizes, color=colors)
    ax.set_ylabel('File Size (MB)')
    ax.set_title('Model Size')
    ax.bar_label(bars, fmt='%.2f MB')
    
    # 2. Parameter Count
    ax = fig.add_subplot(gs[0, 1])
    params = [results1['total_params']/1e6, results2['total_params']/1e6]
    bars = ax.bar(model_names, params, color=colors)
    ax.set_ylabel('Parameters (Millions)')
    ax.set_title('Parameter Count')
    ax.bar_label(bars, fmt='%.2fM')
    
    # 3. Loading Time
    ax = fig.add_subplot(gs[0, 2])
    loading_times = [results1['loading']['mean'], results2['loading']['mean']]
    bars = ax.bar(model_names, loading_times, color=colors)
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Model Loading Time')
    ax.bar_label(bars, fmt='%.3f s')
    
    # 4. Inference Latency
    ax = fig.add_subplot(gs[1, 0])
    latencies = [results1['inference']['mean_ms'], results2['inference']['mean_ms']]
    bars = ax.bar(model_names, latencies, color=colors)
    ax.set_ylabel('Latency (ms)')
    ax.set_title('Mean Inference Latency')
    ax.bar_label(bars, fmt='%.2f ms')
    
    # 5. Throughput
    ax = fig.add_subplot(gs[1, 1])
    throughputs = [results1['inference']['throughput_fps'], results2['inference']['throughput_fps']]
    bars = ax.bar(model_names, throughputs, color=colors)
    ax.set_ylabel('Images per Second')
    ax.set_title('Throughput (FPS)')
    ax.bar_label(bars, fmt='%.1f FPS')
    
    # 6. Latency Distribution (Box Plot)
    ax = fig.add_subplot(gs[1, 2])
    latency_data = [
        [results1['inference']['min_ms'], results1['inference']['median_ms'], 
         results1['inference']['max_ms']],
        [results2['inference']['min_ms'], results2['inference']['median_ms'], 
         results2['inference']['max_ms']]
    ]
    bp = ax.boxplot([latency_data[0], latency_data[1]], labels=model_names, 
                     patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax.set_ylabel('Latency (ms)')
    ax.set_title('Latency Distribution')
    
    # 7. Memory Usage
    if torch.cuda.is_available():
        ax = fig.add_subplot(gs[2, 0])
        gpu_memory = [results1['inference']['peak_gpu_memory_mb'], 
                     results2['inference']['peak_gpu_memory_mb']]
        bars = ax.bar(model_names, gpu_memory, color=colors)
        ax.set_ylabel('GPU Memory (MB)')
        ax.set_title('Peak GPU Memory')
        ax.bar_label(bars, fmt='%.1f MB')
    
    # 8. Batch Processing Performance
    if results1.get('batch') and results2.get('batch'):
        ax = fig.add_subplot(gs[2, 1])
        batch_sizes = sorted(set(results1['batch'].keys()) & set(results2['batch'].keys()))
        if batch_sizes:
            throughputs1 = [results1['batch'][bs]['throughput_fps'] for bs in batch_sizes]
            throughputs2 = [results2['batch'][bs]['throughput_fps'] for bs in batch_sizes]
            
            x = np.arange(len(batch_sizes))
            width = 0.35
            ax.bar(x - width/2, throughputs1, width, label=model1_name, color=colors[0])
            ax.bar(x + width/2, throughputs2, width, label=model2_name, color=colors[1])
            ax.set_xlabel('Batch Size')
            ax.set_ylabel('Throughput (FPS)')
            ax.set_title('Batch Processing Throughput')
            ax.set_xticks(x)
            ax.set_xticklabels(batch_sizes)
            ax.legend()
    
    # 9. Speedup Summary
    ax = fig.add_subplot(gs[2, 2])
    speedup_latency = results1['inference']['mean_ms'] / results2['inference']['mean_ms']
    speedup_throughput = results2['inference']['throughput_fps'] / results1['inference']['throughput_fps']
    speedup_memory = results1['inference']['peak_gpu_memory_mb'] / results2['inference']['peak_gpu_memory_mb'] if torch.cuda.is_available() else 1.0
    size_reduction = results1['file_size_mb'] / results2['file_size_mb']
    
    metrics = ['Latency\nSpeedup', 'Throughput\nGain', 'Memory\nReduction', 'Size\nReduction']
    values = [speedup_latency, speedup_throughput, speedup_memory, size_reduction]
    bars = ax.bar(metrics, values, color=['green' if v > 1 else 'orange' for v in values])
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    ax.set_ylabel('Improvement Factor')
    ax.set_title('Overall Speedup')
    ax.bar_label(bars, fmt='%.2fx')
    
    plt.suptitle('Performance Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Comparison plots saved to: {output_path}")


def benchmark_model(model_path, image_path, batch_sizes=[1, 2, 4, 8], 
                   num_inference_runs=100, num_batch_runs=20):
    """Complete benchmark suite for a model."""
    
    print(f"\n{'='*70}")
    print(f"Benchmarking: {model_path}")
    print(f"{'='*70}")
    
    # Get model info
    print("\n📊 Loading model information...")
    info = get_model_info(model_path)
    print(f"   File size: {info['file_size_mb']:.2f} MB")
    print(f"   Parameters: {info['total_params']:,}")
    
    # Benchmark loading time
    print("\n⏱️  Benchmarking loading time...")
    loading_results = benchmark_loading_time(model_path, num_runs=5)
    print(f"   Mean: {loading_results['mean']:.3f} s")
    
    # Benchmark inference
    print("\n⚡ Benchmarking inference speed...")
    inference_results = benchmark_single_inference(
        info['model'], image_path, 
        num_runs=num_inference_runs, warmup_runs=10
    )
    print(f"   Mean latency: {inference_results['mean_ms']:.2f} ms")
    print(f"   Throughput: {inference_results['throughput_fps']:.2f} FPS")
    if torch.cuda.is_available():
        print(f"   Peak GPU memory: {inference_results['peak_gpu_memory_mb']:.2f} MB")
    
    # Benchmark batch processing
    print("\n📦 Benchmarking batch processing...")
    batch_results = benchmark_batch_inference(
        info['model'], image_path, 
        batch_sizes=batch_sizes, num_runs=num_batch_runs
    )
    
    # Clean up
    del info['model']
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return {
        'file_size_mb': info['file_size_mb'],
        'total_params': info['total_params'],
        'trainable_params': info['trainable_params'],
        'loading': loading_results,
        'inference': inference_results,
        'batch': batch_results,
    }


def main():
    """Main benchmarking function."""
    
    if len(sys.argv) < 3:
        print("Usage: python benchmark_performance.py <model1_path> <model2_path> [image_path]")
        print("\nExample:")
        print("  python benchmark_performance.py \\")
        print("    runs/detect/chess_piece_detection/weights/best.pt \\")
        print("    runs/detect/chess_compressed/weights/best.pt \\")
        print("    positions_out/images/val/pos_0080.png")
        return
    
    model1_path = sys.argv[1]
    model2_path = sys.argv[2]
    
    # Find benchmark image
    if len(sys.argv) > 3:
        image_path = sys.argv[3]
    else:
        possible_images = [
            'positions_out/images/val/pos_0080.png',
            'positions_out/images/val/pos_0081.png',
            'positions_out/pos_0001.png',
        ]
        image_path = None
        for img in possible_images:
            if os.path.exists(img):
                image_path = img
                break
        
        if image_path is None:
            print("❌ No benchmark image found!")
            print("Please specify an image path as the third argument.")
            return
    
    print("="*70)
    print("YOLO Model Performance Benchmark")
    print("="*70)
    print(f"\nModel 1: {model1_path}")
    print(f"Model 2: {model2_path}")
    print(f"Benchmark image: {image_path}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # Benchmark both models
    results1 = benchmark_model(model1_path, image_path, batch_sizes=[1, 2, 4, 8, 16])
    results2 = benchmark_model(model2_path, image_path, batch_sizes=[1, 2, 4, 8, 16])
    
    # Print comparison
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    
    model1_name = Path(model1_path).stem
    model2_name = Path(model2_path).stem
    
    print_comparison_table(results1, results2, model1_name, model2_name)
    print_batch_comparison(results1['batch'], results2['batch'], model1_name, model2_name)
    
    # Create plots
    plot_comparison(results1, results2, model1_name, model2_name)
    
    # Summary
    print("\n" + "="*70)
    print("🎯 KEY FINDINGS")
    print("="*70)
    
    size_reduction = (1 - results2['file_size_mb'] / results1['file_size_mb']) * 100
    param_reduction = (1 - results2['total_params'] / results1['total_params']) * 100
    latency_speedup = results1['inference']['mean_ms'] / results2['inference']['mean_ms']
    throughput_gain = results2['inference']['throughput_fps'] / results1['inference']['throughput_fps']
    
    print(f"\n📦 Model Size:")
    print(f"   {results1['file_size_mb']:.2f} MB → {results2['file_size_mb']:.2f} MB "
          f"({size_reduction:+.1f}% reduction)")
    print(f"   {results1['total_params']:,} → {results2['total_params']:,} params "
          f"({param_reduction:+.1f}% reduction)")
    
    print(f"\n⚡ Speed:")
    print(f"   Latency: {results1['inference']['mean_ms']:.2f} ms → {results2['inference']['mean_ms']:.2f} ms "
          f"({latency_speedup:.2f}x faster)")
    print(f"   Throughput: {results1['inference']['throughput_fps']:.1f} FPS → {results2['inference']['throughput_fps']:.1f} FPS "
          f"({throughput_gain:.2f}x improvement)")
    
    if torch.cuda.is_available():
        memory_reduction = (1 - results2['inference']['peak_gpu_memory_mb'] / results1['inference']['peak_gpu_memory_mb']) * 100
        print(f"\n💾 Memory:")
        print(f"   Peak GPU: {results1['inference']['peak_gpu_memory_mb']:.1f} MB → {results2['inference']['peak_gpu_memory_mb']:.1f} MB "
              f"({memory_reduction:+.1f}% reduction)")
    
    print("\n" + "="*70)
    print("✅ Benchmark Complete!")
    print("="*70)


if __name__ == '__main__':
    main()

