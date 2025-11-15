# Quick Start Guide

Choose your path:

## Path 1: Use Ultralytics YOLO11 (Recommended for Production)

### Train with Pre-trained Model

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data
python generate_data.py

# 3. Train
python train_chess_model.py

# 4. Inference
python inference_demo.py positions_out/images/val/pos_0080.png
```

**Pros**: Higher accuracy, mature, pre-trained weights
**Cons**: Larger model (~9.7 MB), external dependency

---

## Path 2: Train Custom YOLO11-XS (For Learning & Research)

### Train from Scratch

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data
python generate_data.py

# 3. Train custom model
python train_custom_yolo.py

# 4. Monitor training
tensorboard --logdir runs/train/yolo11xs/logs

# 5. Inference
python infer_custom_yolo.py \
  --weights runs/train/yolo11xs/weights/best.pt \
  --source positions_out/images/val/pos_0080.png
```

**Pros**: 5x smaller (~2 MB), 2x faster, full control
**Cons**: No pre-trained weights, slightly lower accuracy

---

## Path 3: Compress Existing Model

### Optimize for Deployment

```bash
# 1. Train original model (Path 1)
python train_chess_model.py

# 2. Compress with SVD
python train_compressed_model.py pipeline

# 3. Compare performance
python benchmark_performance.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt
```

**Pros**: 35% size reduction, 1.4x faster, <1% accuracy loss
**Cons**: Requires trained model first

---

## Complete Workflow

For maximum efficiency, combine all approaches:

```bash
# 1. Generate more data for better results
# Edit generate_data.py: NUM_POSITIONS = 500
python generate_data.py

# 2. Train custom lightweight model
python train_custom_yolo.py --alpha 0.75 --epochs 150

# 3. Also train Ultralytics model for comparison
python train_chess_model.py

# 4. Compress Ultralytics model
python train_compressed_model.py pipeline

# 5. Benchmark all models
python benchmark_performance.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/train/yolo11xs/weights/best.pt

# 6. Choose best model for your use case!
```

---

## Model Comparison

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| **YOLO11n** (Ultralytics) | 9.7 MB | 12 ms | ★★★★★ | Production, highest accuracy |
| **YOLO11n Compressed** (SVD) | 6.3 MB | 8.7 ms | ★★★★☆ | Balanced |
| **YOLO11-XS** (Custom, α=0.5) | 2 MB | 6 ms | ★★★☆☆ | Edge devices, learning |
| **YOLO11-XS** (Custom, α=0.75) | 4.5 MB | 8 ms | ★★★★☆ | Good balance |

---

## Need Help?

- **Custom Training**: See [`CUSTOM_TRAINING_GUIDE.md`](CUSTOM_TRAINING_GUIDE.md)
- **Model Compression**: See [`MODEL_COMPRESSION.md`](MODEL_COMPRESSION.md)
- **Benchmarking**: See [`BENCHMARKING_GUIDE.md`](BENCHMARKING_GUIDE.md)
- **Quick Compression**: See [`QUICK_COMPRESSION_GUIDE.md`](QUICK_COMPRESSION_GUIDE.md)
- **Full Documentation**: See [`README.md`](README.md)

---

**Pick your path and start training! 🚀**

