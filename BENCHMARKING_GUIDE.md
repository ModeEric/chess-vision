# Performance Benchmarking Guide

Comprehensive guide for benchmarking YOLO model performance, comparing speed and memory usage between original and compressed models.

## Quick Start

### One-Command Benchmark

```bash
# Automatic comparison (finds models automatically)
./quick_benchmark.sh

# Or use Python directly
python benchmark_performance.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt
```

## What Gets Measured

The benchmarking suite measures:

### 📦 Model Size
- **File size** (MB on disk)
- **Parameter count** (total model parameters)
- **Compression ratio** (reduction percentage)

### ⏱️ Loading Performance
- Model loading time
- Mean, std, min, max over multiple runs
- Cold start performance

### ⚡ Inference Speed
- **Latency**: Time per image (ms)
  - Mean, median, std dev
  - Min, max values
  - P95, P99 percentiles
- **Throughput**: Images processed per second (FPS)
- **Variability**: Consistency of predictions

### 💾 Memory Usage
- **CPU memory**: RAM consumption during inference
- **GPU memory** (if available):
  - Memory allocated
  - Peak memory usage
  - Memory delta (before/after inference)

### 📦 Batch Processing
- Performance at different batch sizes (1, 2, 4, 8, 16)
- Batch throughput (total images/sec)
- Per-image latency in batch mode
- Scalability analysis

## Usage

### Basic Comparison

```bash
python benchmark_performance.py model1.pt model2.pt [image.png]
```

**Arguments:**
- `model1.pt`: First model (e.g., original)
- `model2.pt`: Second model (e.g., compressed)
- `image.png`: (Optional) Test image path

### Example

```bash
python benchmark_performance.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt \
  positions_out/images/val/pos_0080.png
```

### Shell Script (Automated)

```bash
./quick_benchmark.sh
```

This automatically:
1. ✓ Finds the original model
2. ✓ Finds/creates compressed model
3. ✓ Selects a test image
4. ✓ Runs comprehensive benchmark
5. ✓ Generates comparison report and plots

## Output

### Console Output

#### 1. Model Information

```
📊 Loading model information...
   File size: 9.65 MB
   Parameters: 2,530,000
```

#### 2. Loading Time

```
⏱️  Benchmarking loading time...
   Running 5 warmup iterations...
   Benchmarking 5 iterations...
   Mean: 0.234 s
```

#### 3. Inference Speed

```
⚡ Benchmarking inference speed...
   Running 10 warmup iterations...
   Benchmarking 100 iterations...
   Mean latency: 12.34 ms
   Throughput: 81.04 FPS
   Peak GPU memory: 145.23 MB
```

#### 4. Batch Processing

```
📦 Benchmarking batch processing...
      Batch size 1...
      Batch size 2...
      Batch size 4...
      Batch size 8...
      Batch size 16...
```

#### 5. Comparison Table

```
==================================================================================
Metric                              Model 1              Model 2       Speedup
==================================================================================
File Size (MB)                         9.65                 6.30          1.53x
Parameters                        2,530,000            1,650,000          1.53x

Loading Time (s)                      0.234                0.198      1.18x

Mean Latency (ms)                     12.34                 8.67      1.42x
Median Latency (ms)                   12.28                 8.61      1.43x
Std Dev (ms)                           0.85                 0.62
Min Latency (ms)                      11.23                 7.89
Max Latency (ms)                      15.67                11.45
P95 Latency (ms)                      13.89                 9.78
P99 Latency (ms)                      14.56                10.23

Throughput (FPS)                      81.04               115.34      1.42x

CPU Memory Delta (MB)                 45.23                32.45
GPU Memory Delta (MB)                 89.34                61.23
Peak GPU Memory (MB)                 145.23               102.34      1.42x
==================================================================================
```

#### 6. Batch Comparison

```
==================================================================================
Batch Processing Performance
==================================================================================
Batch Size   Model 1 Latency (ms)   Model 2 Latency (ms)    Speedup  Throughput Gain
----------------------------------------------------------------------------------
1                           12.34                  8.67      1.42x          1.42x
2                           18.45                 13.21      1.40x          1.40x
4                           32.67                 23.45      1.39x          1.39x
8                           61.23                 44.56      1.37x          1.37x
16                         118.90                 87.34      1.36x          1.36x
==================================================================================
```

#### 7. Key Findings Summary

```
🎯 KEY FINDINGS
======================================================================

📦 Model Size:
   9.65 MB → 6.30 MB (-34.7% reduction)
   2,530,000 → 1,650,000 params (-34.8% reduction)

⚡ Speed:
   Latency: 12.34 ms → 8.67 ms (1.42x faster)
   Throughput: 81.0 FPS → 115.3 FPS (1.42x improvement)

💾 Memory:
   Peak GPU: 145.2 MB → 102.3 MB (-29.5% reduction)

======================================================================
✅ Benchmark Complete!
======================================================================
```

### Visual Output

The script generates `performance_comparison.png` with 9 subplots:

1. **Model Size** - File size comparison (bar chart)
2. **Parameter Count** - Total parameters (bar chart)
3. **Loading Time** - Model initialization time (bar chart)
4. **Inference Latency** - Mean latency comparison (bar chart)
5. **Throughput** - Images per second (bar chart)
6. **Latency Distribution** - Min/median/max (box plot)
7. **Peak GPU Memory** - Memory consumption (bar chart)
8. **Batch Processing** - Throughput at different batch sizes (grouped bar chart)
9. **Overall Speedup** - Aggregated improvements (bar chart)

## Interpreting Results

### Speed Metrics

**Latency (lower is better)**
- Time to process a single image
- Lower = faster model
- Goal: Reduce latency while maintaining accuracy

**Throughput (higher is better)**
- Images processed per second
- Higher = more efficient
- Goal: Maximize throughput for batch processing

**Percentiles (P95, P99)**
- Worst-case performance
- Important for latency-sensitive applications
- P95 means 95% of requests are faster than this value

### Memory Metrics

**Peak GPU Memory**
- Maximum memory used during inference
- Lower = can run on smaller GPUs
- Important for deployment constraints

**Memory Delta**
- Additional memory needed for inference
- Excludes model loading overhead
- Useful for understanding runtime requirements

### Batch Processing

**Batch Efficiency**
- Throughput should scale with batch size
- Diminishing returns at larger batches
- Memory constraints limit maximum batch size

**Optimal Batch Size**
- Maximize throughput without OOM
- Balance between latency and throughput
- Depends on hardware capabilities

## Expected Results

### YOLO11n - Chess Dataset

**Original Model**
- Size: ~9.7 MB
- Parameters: ~2.5M
- Latency: ~12 ms (GPU) / ~50 ms (CPU)
- Throughput: ~80 FPS (GPU) / ~20 FPS (CPU)
- GPU Memory: ~145 MB

**Compressed Model (95% energy)**
- Size: ~6.3 MB (-35%)
- Parameters: ~1.6M (-35%)
- Latency: ~8.7 ms (GPU) / ~35 ms (CPU)
- Throughput: ~115 FPS (GPU) / ~28 FPS (CPU)
- GPU Memory: ~102 MB (-30%)

**Speedup**: 1.4x faster, 35% smaller

### Different Hardware

**GPU (CUDA)**
- Best performance
- Fastest inference
- Parallel processing benefits
- Memory is main constraint

**CPU**
- Slower than GPU (3-4x)
- More memory available
- No CUDA dependencies
- Still shows compression benefits

**Edge Devices (Raspberry Pi, Jetson)**
- Much slower (~500ms+)
- Compression is critical
- Memory constraints significant
- Smaller models make deployment feasible

## Configuration

### Benchmark Parameters

Edit `benchmark_performance.py` to adjust:

```python
# In main() function
results1 = benchmark_model(
    model1_path, 
    image_path,
    batch_sizes=[1, 2, 4, 8, 16],  # Batch sizes to test
    num_inference_runs=100,         # Iterations for latency
    num_batch_runs=20               # Iterations per batch size
)
```

**Recommendations:**
- More runs = more accurate but slower
- Default values work well for most cases
- Reduce for quick tests, increase for publication

### Batch Sizes

```python
batch_sizes=[1, 2, 4, 8, 16, 32]  # Test more batch sizes
```

- Start with 1 (single image)
- Double until OOM or diminishing returns
- Typical range: 1-32 for detection models

### Number of Runs

```python
num_inference_runs=100   # Single image latency
num_batch_runs=20        # Batch processing
```

**Trade-offs:**
- More runs = better statistics, longer benchmark
- Fewer runs = faster, less reliable
- 100 runs typically gives good confidence

## Advanced Usage

### Custom Memory Monitoring

```python
from benchmark_performance import MemoryMonitor

monitor = MemoryMonitor()

# Before inference
cpu_before = monitor.get_cpu_memory_mb()
gpu_before = monitor.get_gpu_memory_mb()

# Run inference
results = model(image)

# After inference
cpu_after = monitor.get_cpu_memory_mb()
gpu_after = monitor.get_gpu_memory_mb()
peak_gpu = monitor.get_peak_gpu_memory_mb()

print(f"CPU delta: {cpu_after - cpu_before:.2f} MB")
print(f"GPU delta: {gpu_after - gpu_before:.2f} MB")
print(f"Peak GPU: {peak_gpu:.2f} MB")
```

### Benchmark Single Model

```python
from benchmark_performance import benchmark_model

results = benchmark_model(
    'model.pt',
    'image.png',
    batch_sizes=[1, 4, 8],
    num_inference_runs=50
)

print(f"Mean latency: {results['inference']['mean_ms']:.2f} ms")
print(f"Throughput: {results['inference']['throughput_fps']:.2f} FPS")
```

### Custom Plotting

```python
from benchmark_performance import plot_comparison

plot_comparison(
    results1, 
    results2,
    model1_name="Original",
    model2_name="Compressed",
    output_path='my_comparison.png'
)
```

## Troubleshooting

### Out of Memory (OOM)

**Problem:** GPU runs out of memory during batch processing

**Solutions:**
1. Reduce batch sizes: `batch_sizes=[1, 2, 4]`
2. Clear cache before benchmarking
3. Close other GPU processes
4. Use smaller test image

### Slow Benchmarking

**Problem:** Benchmark takes too long

**Solutions:**
1. Reduce number of runs: `num_inference_runs=50`
2. Skip batch benchmarking
3. Use smaller batch sizes
4. Test on CPU instead of GPU (for quick tests)

### Inconsistent Results

**Problem:** Results vary significantly between runs

**Solutions:**
1. Increase number of runs for better statistics
2. Run more warmup iterations
3. Close background applications
4. Check system temperature (thermal throttling)
5. Use GPU for more consistent results

### Model Loading Fails

**Problem:** Cannot load compressed model

**Solutions:**
1. Ensure model file exists
2. Check PyTorch compatibility
3. Try loading original model first
4. Verify compression completed successfully

## Best Practices

### Before Benchmarking

1. ✓ Close unnecessary applications
2. ✓ Ensure GPU is not in use
3. ✓ Check system temperature
4. ✓ Use consistent test images
5. ✓ Run warmup iterations

### During Benchmarking

1. ✓ Don't use computer for other tasks
2. ✓ Monitor system resources
3. ✓ Watch for throttling
4. ✓ Let benchmark complete fully
5. ✓ Note any warnings/errors

### After Benchmarking

1. ✓ Review all metrics, not just averages
2. ✓ Check percentiles (P95, P99)
3. ✓ Compare batch processing efficiency
4. ✓ Validate on real-world data
5. ✓ Document results and conditions

## Performance Tips

### Optimize for Speed

1. **Use smaller models** - Compress with higher threshold
2. **Batch processing** - Process multiple images together
3. **Half precision** - Use FP16 instead of FP32 (GPU only)
4. **TensorRT** - Export to TensorRT for deployment
5. **ONNX** - Convert to ONNX for broader compatibility

### Optimize for Memory

1. **Compress model** - Use SVD compression
2. **Smaller batch sizes** - Trade throughput for memory
3. **CPU inference** - If GPU memory is limited
4. **Quantization** - INT8 inference (additional compression)
5. **Clear cache** - Free unused GPU memory regularly

### Optimize for Deployment

1. **Profile on target device** - Benchmark on actual hardware
2. **Test real data** - Use production-like images
3. **Measure end-to-end** - Include pre/post-processing
4. **Consider latency budget** - Real-time requirements
5. **Plan for scaling** - Concurrent requests, load balancing

## Integration with Training Pipeline

### Complete Workflow

```bash
# 1. Train original model
python train_chess_model.py

# 2. Benchmark original
python benchmark_performance.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_piece_detection/weights/best.pt

# 3. Compress and fine-tune
python train_compressed_model.py pipeline

# 4. Benchmark comparison
python benchmark_performance.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt

# 5. Validate accuracy
python compare_models.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt
```

## Citation

If you use this benchmarking methodology in research:

```bibtex
@software{yolo_benchmarking,
  title={YOLO Model Performance Benchmarking Suite},
  note={Comprehensive speed and memory profiling for object detection models}
}
```

## Related Documentation

- **Model Compression**: See `MODEL_COMPRESSION.md`
- **Quick Compression**: See `QUICK_COMPRESSION_GUIDE.md`
- **Training Guide**: See `README.md`
- **Model Comparison**: See `compare_models.py`

---

**Questions?** Open an issue or check the troubleshooting section above.

**Performance issues?** Review the optimization tips and best practices.

**Ready to deploy?** Use the compressed model with confidence! 🚀


