# Quick Compression Guide

A step-by-step guide to compress your YOLO11 chess detection model using SVD.

## 🚀 Quick Start (3 Commands)

```bash
# 1. Inspect the model architecture
python inspect_model.py

# 2. Compress and fine-tune (automated pipeline)
python train_compressed_model.py pipeline

# 3. Compare results
python compare_models.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt
```

That's it! Your compressed model will be smaller, faster, and nearly as accurate.

## 📋 Prerequisites

Make sure you have a trained model:

```bash
# Train if you haven't already
python train_chess_model.py
```

The model should be at: `runs/detect/chess_piece_detection/weights/best.pt`

## 🔍 Step-by-Step Workflow

### Step 1: Inspect Model Architecture

Understand what can be compressed:

```bash
python inspect_model.py runs/detect/chess_piece_detection/weights/best.pt
```

**What to look for:**
- Total parameters (e.g., 2.5M)
- Compressible layers (usually Conv2d and Linear)
- Singular value distribution
- Estimated compression ratios

**Example output:**
```
📊 Model Information:
   Total parameters: 2,530,000
   Model size: 9.65 MB

💾 Compressible Layers: 45
   Compressible parameters: 2,200,000
   Compression ratio: 87.0% of total

📊 Layer: model.9.conv
   Rank for 95% energy: 112/128 (compression: 12.5%)
```

### Step 2: Compress the Model

Apply SVD compression:

```bash
python compress_model_svd.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_piece_detection/weights/best_compressed.pt
```

**What happens:**
- Decomposes Conv2d and Linear layers using SVD
- Keeps singular values preserving 95% of energy (default)
- Creates low-rank approximations
- Saves compressed model

**Expected output:**
```
✓ Compressed model.0.conv
  Conv2d: 6,912 → 4,320 params (compression=37.5%)

Compression Summary:
  Original: 2,530,000 params (9.65 MB)
  Compressed: 1,650,000 params (6.30 MB)
  Total compression: 34.78%
```

### Step 3: Validate Compressed Model

Check accuracy before fine-tuning:

```bash
python train_compressed_model.py validate \
  --model runs/detect/chess_piece_detection/weights/best_compressed.pt
```

**Typical results:**
- mAP50 drops 3-5% initially
- This is normal and expected
- Fine-tuning will recover most accuracy

### Step 4: Fine-tune Compressed Model

Recover accuracy through fine-tuning:

```bash
python train_compressed_model.py train \
  --model runs/detect/chess_piece_detection/weights/best_compressed.pt \
  --epochs 50 \
  --batch 16
```

**Fine-tuning tips:**
- Uses lower learning rate (0.0005 vs 0.001)
- Fewer epochs needed (50 vs 100)
- Early stopping prevents overfitting
- Typically takes 5-10 minutes on GPU

**Output location:**
```
runs/detect/chess_compressed/weights/best.pt
```

### Step 5: Compare Models

Comprehensive comparison:

```bash
python compare_models.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt
```

**Compares:**
- ✓ Model size (parameters, disk space)
- ✓ Inference speed (runs 100 benchmarks)
- ✓ Accuracy metrics (mAP, precision, recall)
- ✓ Generates visualization plots

**Example results:**
```
📊 Model Size:
   Original: 2,530,000 params (9.65 MB)
   Compressed: 1,650,000 params (6.30 MB)
   Reduction: 34.78%

⚡ Speed:
   Original: 12.34 ms
   Compressed: 8.67 ms
   Speedup: 1.42x

🎯 Accuracy:
   Original mAP50: 0.9234
   Compressed mAP50: 0.9189
   Difference: -0.0045 (0.5% drop)
   
✅ Accuracy maintained!
```

## 🎯 One-Command Solution

Run everything automatically:

```bash
python train_compressed_model.py pipeline
```

This single command:
1. ✓ Compresses the model
2. ✓ Validates before fine-tuning
3. ✓ Fine-tunes for 50 epochs
4. ✓ Validates after fine-tuning
5. ✓ Shows before/after comparison

## ⚙️ Customization Options

### Adjust Compression Level

More aggressive compression (90% energy):
```bash
python train_compressed_model.py pipeline --energy 0.90
```

More conservative (99% energy):
```bash
python train_compressed_model.py pipeline --energy 0.99
```

**Energy threshold guide:**
- `0.90`: ~50-70% compression, 5-10% accuracy drop
- `0.95`: ~30-50% compression, 1-3% accuracy drop ⭐ **Recommended**
- `0.99`: ~10-30% compression, <1% accuracy drop

### Adjust Fine-tuning

More epochs for better recovery:
```bash
python train_compressed_model.py pipeline --epochs 100
```

Smaller batch for limited memory:
```bash
python train_compressed_model.py pipeline --batch 8
```

Use different model:
```bash
python train_compressed_model.py pipeline \
  --original path/to/your/model.pt \
  --energy 0.95 \
  --epochs 50
```

## 📊 Interpreting Results

### Good Compression Results ✅

```
Parameter Reduction: 35%
Size Reduction: 35%
Speed Improvement: 1.4x
mAP50 Difference: -0.005 (0.5% drop)
```

**Action:** Deploy the compressed model!

### Acceptable Results ⚠️

```
Parameter Reduction: 40%
Speed Improvement: 1.5x
mAP50 Difference: -0.03 (3% drop)
```

**Action:** Consider if accuracy trade-off is acceptable for your use case.

### Poor Results ❌

```
Parameter Reduction: 50%
mAP50 Difference: -0.10 (10% drop)
```

**Action:**
1. Increase energy threshold (0.90 → 0.95)
2. Fine-tune for more epochs
3. Generate more training data
4. Try again with less aggressive compression

## 🔧 Troubleshooting

### "Model not found"

**Problem:** Original model doesn't exist

**Solution:**
```bash
python train_chess_model.py  # Train first
```

### "Out of memory" during fine-tuning

**Solution:**
```bash
python train_compressed_model.py train --batch 8  # Smaller batch
```

### Accuracy drops too much

**Solutions:**
```bash
# Try 1: Less aggressive compression
python train_compressed_model.py pipeline --energy 0.99

# Try 2: More fine-tuning epochs
python train_compressed_model.py pipeline --epochs 100

# Try 3: Generate more training data
# Edit generate_data.py: NUM_POSITIONS = 500
python generate_data.py
python train_chess_model.py  # Retrain original
python train_compressed_model.py pipeline  # Compress again
```

### Compressed model doesn't load

**Solution:** Use the training script which handles loading automatically:
```bash
python train_compressed_model.py train --model compressed.pt
```

## 📈 Performance Expectations

### YOLO11n (Nano) on Chess Dataset

| Model | Params | Size | Speed | mAP50 |
|-------|--------|------|-------|-------|
| Original | 2.5M | 9.7 MB | 12.3 ms | 0.923 |
| Compressed (95%) | 1.6M | 6.3 MB | 8.7 ms | 0.875 |
| After Fine-tuning | 1.6M | 6.3 MB | 8.7 ms | 0.919 |

**Summary:**
- ✅ 35% smaller
- ✅ 1.4x faster
- ✅ <1% accuracy loss
- ✅ Ready for deployment!

## 🎯 Use Cases

### When to Use Compression

- ✓ Deploying to edge devices (Raspberry Pi, Jetson)
- ✓ Mobile applications
- ✓ Need faster inference
- ✓ Limited storage/memory
- ✓ Batch processing large datasets

### When NOT to Use Compression

- ✗ Accuracy is absolutely critical
- ✗ Model is already very small
- ✗ Have unlimited compute resources
- ✗ Training from scratch (compress after training)

## 🚀 Next Steps

After compression:

1. **Test on real images:**
   ```bash
   python inference_demo.py path/to/chess_board.png \
     runs/detect/chess_compressed/weights/best.pt
   ```

2. **Deploy to production:**
   ```python
   from ultralytics import YOLO
   model = YOLO('runs/detect/chess_compressed/weights/best.pt')
   results = model('image.jpg')
   ```

3. **Export for deployment:**
   ```bash
   yolo export model=runs/detect/chess_compressed/weights/best.pt format=onnx
   ```

4. **Benchmark on your hardware:**
   ```bash
   python compare_models.py original.pt compressed.pt
   ```

## 📚 Additional Resources

- **Detailed guide:** See `MODEL_COMPRESSION.md`
- **Main README:** See `README.md`
- **YOLO docs:** https://docs.ultralytics.com/

## 💡 Pro Tips

1. **Always validate before deploying:** Run validation to ensure accuracy
2. **Save checkpoints:** Keep both compressed and fine-tuned versions
3. **Try multiple thresholds:** Test 0.90, 0.95, 0.99 to find best trade-off
4. **Monitor metrics:** Watch for overfitting during fine-tuning
5. **Document results:** Keep track of compression settings and results

## ✅ Checklist

Before deploying compressed model:

- [ ] Original model trained and validated
- [ ] Compression completed successfully
- [ ] Fine-tuning finished (50+ epochs)
- [ ] Accuracy drop < 3%
- [ ] Speed improvement verified
- [ ] Tested on validation set
- [ ] Tested on real images
- [ ] Comparison plots generated
- [ ] Results documented

---

**Questions?** Check `MODEL_COMPRESSION.md` for detailed explanations.

**Issues?** Review the Troubleshooting section above.

**Success?** Your compressed model is ready to deploy! 🎉

