# Chess Vision - Chess Piece Detection with YOLO11

This project trains a YOLO11 object detection model to detect and classify chess pieces on a chess board.

## Overview

The model can identify 12 different classes:
- **White pieces**: Pawn, Knight, Bishop, Rook, Queen, King
- **Black pieces**: Pawn, Knight, Bishop, Rook, Queen, King

### ✨ Features

**🆕 Custom YOLO11-XS Training**: Train an ultra-lightweight model from scratch! 
- 537K params (~2 MB) - 5x smaller than YOLO11n
- 2x faster inference
- Full control over architecture
- See [`CUSTOM_TRAINING_GUIDE.md`](CUSTOM_TRAINING_GUIDE.md)

**Model Compression with SVD**: Compress trained models by 30-70% using Singular Value Decomposition while maintaining accuracy! See [`MODEL_COMPRESSION.md`](MODEL_COMPRESSION.md)

**Performance Benchmarking**: Comprehensive speed and memory profiling tools. See [`BENCHMARKING_GUIDE.md`](BENCHMARKING_GUIDE.md)

## Project Structure

```
chess-vision/
├── generate_data.py          # Generate training data with random chess positions
├── train_chess_model.py      # Train YOLO model on chess piece detection
├── chess_dataset.yaml        # YOLO dataset configuration
├── inspect_model.py          # 🆕 Inspect model architecture
├── compress_model_svd.py     # 🆕 Compress model with SVD
├── train_compressed_model.py # 🆕 Fine-tune compressed model
├── compare_models.py         # 🆕 Compare original vs compressed
├── positions_out/            # Generated dataset
│   ├── images/
│   │   ├── train/           # Training images
│   │   └── val/             # Validation images
│   ├── labels/
│   │   ├── train/           # Training labels (YOLO format)
│   │   └── val/             # Validation labels (YOLO format)
│   └── positions.csv        # Metadata (FEN, material count, etc.)
└── runs/detect/              # Training results (created after training)
    ├── chess_piece_detection/
    │   ├── weights/
    │   │   ├── best.pt      # Best model weights
    │   │   └── last.pt      # Last epoch weights
    │   └── results.png      # Training metrics
    └── chess_compressed/     # 🆕 Compressed model results
        └── weights/
            └── best.pt       # Compressed & fine-tuned model
```

## Installation

Install all dependencies:

```bash
pip install -r requirements.txt
```

This includes:
- Ultralytics YOLO (for pre-trained models)
- PyTorch (deep learning framework)
- Albumentations (data augmentation)
- TensorBoard (training visualization)
- Chess libraries (board generation)
- Benchmarking tools (psutil)

Verify installation:
```bash
python -c "import torch; import ultralytics; print('✅ Ready!')"
```

## Usage

### Step 1: Generate Training Data

Generate synthetic chess board images with bounding box labels:

```bash
python generate_data.py
```

This will create:
- 100 chess position images (512x512 pixels)
- YOLO format labels for each image
- 80/20 train/validation split
- Metadata CSV with FEN notation

You can modify the configuration in `generate_data.py`:
```python
NUM_POSITIONS = 100      # Number of images to generate
MIN_PLIES = 10          # Minimum moves from start position
MAX_PLIES = 80          # Maximum moves from start position
BOARD_SIZE = 512        # Image size in pixels
TRAIN_RATIO = 0.8       # 80% train, 20% validation
```

### Step 2: Train the Model

Train the YOLO11 model on the generated dataset:

```bash
python train_chess_model.py
```

Or explicitly:
```bash
python train_chess_model.py train
```

Training configuration can be modified in `train_chess_model.py`:
```python
CONFIG = {
    'model_size': 'yolo11n.pt',  # Model size (n/s/m/l/x)
    'epochs': 100,                # Training epochs
    'imgsz': 512,                 # Image size
    'batch': 16,                  # Batch size
    # ... more options
}
```

### Step 3: Validate the Model

After training, validate the model performance:

```bash
python train_chess_model.py validate
```

Or specify a custom model path:
```bash
python train_chess_model.py validate runs/detect/chess_piece_detection/weights/best.pt
```

### Step 4: Run Inference

Test the model on a chess board image:

```bash
python train_chess_model.py infer
```

Or specify custom paths:
```bash
python train_chess_model.py infer runs/detect/chess_piece_detection/weights/best.pt path/to/image.png
```

### Step 5: (Optional) Compress Model

Reduce model size by 30-70% using SVD compression:

```bash
# Quick method: automated pipeline
python train_compressed_model.py pipeline

# Or manual steps:
python inspect_model.py                    # Inspect architecture
python compress_model_svd.py              # Compress model
python train_compressed_model.py train    # Fine-tune
python compare_models.py original.pt compressed.pt  # Compare
```

**Benefits:**
- 🔽 30-70% smaller model size
- ⚡ 1.3-2x faster inference
- 📱 Better for edge/mobile deployment
- ✅ <1% accuracy loss after fine-tuning

See [`QUICK_COMPRESSION_GUIDE.md`](QUICK_COMPRESSION_GUIDE.md) for detailed instructions.

### Step 6: (Optional) Benchmark Performance

Compare speed and memory usage between models:

```bash
# Quick benchmark (automated)
./quick_benchmark.sh

# Or specify models manually
python benchmark_performance.py \
  runs/detect/chess_piece_detection/weights/best.pt \
  runs/detect/chess_compressed/weights/best.pt
```

**Metrics measured:**
- ⚡ Inference speed (latency, throughput)
- 💾 Memory usage (CPU/GPU)
- 📦 Batch processing performance
- 🔄 Model loading time

See [`BENCHMARKING_GUIDE.md`](BENCHMARKING_GUIDE.md) for detailed documentation.

## Using the Trained Model

### Python API

```python
from ultralytics import YOLO

# Load trained model
model = YOLO('runs/detect/chess_piece_detection/weights/best.pt')

# Run inference
results = model('path/to/chess_board.png')

# Process results
for result in results:
    boxes = result.boxes
    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = result.names[class_id]
        x, y, w, h = box.xywh[0]  # Bounding box
        print(f"{class_name}: {confidence:.2%} at ({x}, {y})")
    
    # Visualize
    result.show()  # Display
    result.save('output.jpg')  # Save
```

### Command Line

```bash
yolo detect predict model=runs/detect/chess_piece_detection/weights/best.pt source=path/to/image.png
```

## Model Performance

The model performance depends on:
- **Dataset size**: More training images = better accuracy
- **Model size**: Larger models (yolo11m, yolo11l) = higher accuracy but slower
- **Training epochs**: More epochs = better convergence (with early stopping)

Expected performance with default settings (100 images):
- **mAP50**: ~0.85-0.95 (good detection accuracy)
- **Inference speed**: ~10-20ms per image on GPU

To improve performance:
1. Generate more training data (increase `NUM_POSITIONS`)
2. Use a larger model (`yolo11s` or `yolo11m`)
3. Train for more epochs
4. Add more diverse chess positions

## Dataset Format

### YOLO Label Format

Each label file contains one line per chess piece:
```
class_id x_center y_center width height
```

All values are normalized to [0, 1]:
- `class_id`: 0-11 (see chess_dataset.yaml)
- `x_center, y_center`: Piece center coordinates
- `width, height`: Bounding box dimensions

Example:
```
5 0.5625 0.9375 0.125 0.125    # White King at e1
11 0.5625 0.0625 0.125 0.125   # Black King at e8
```

### Class Mapping

```
0: white_pawn      6: black_pawn
1: white_knight    7: black_knight
2: white_bishop    8: black_bishop
3: white_rook      9: black_rook
4: white_queen    10: black_queen
5: white_king     11: black_king
```

## Tips and Tricks

### Increase Dataset Size
```python
# In generate_data.py
NUM_POSITIONS = 1000  # Generate 1000 images instead of 100
```

### Use Different Model Sizes
```python
# In train_chess_model.py
'model_size': 'yolo11s.pt',  # Nano (fastest)
'model_size': 'yolo11m.pt',  # Small
'model_size': 'yolo11l.pt',  # Medium (good balance)
'model_size': 'yolo11x.pt',  # Large
                              # Extra Large (most accurate)
```

### Resume Training
```python
model = YOLO('runs/detect/chess_piece_detection/weights/last.pt')
model.train(resume=True)
```

### Multi-GPU Training
```python
# In train_chess_model.py
'device': '0,1,2,3',  # Use GPUs 0-3
```

## Troubleshooting

### Out of Memory Error
- Reduce batch size: `'batch': 8`
- Use smaller model: `'model_size': 'yolo11n.pt'`
- Reduce image size: `'imgsz': 416`

### Poor Detection Accuracy
- Generate more data (increase `NUM_POSITIONS`)
- Train for more epochs
- Use a larger model
- Check label quality

### Model Not Found
- Make sure to run `python generate_data.py` first
- Check that `chess_dataset.yaml` exists
- Verify dataset paths in YAML file

## References

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [YOLO11 Documentation](https://docs.ultralytics.com/)
- [Python Chess Library](https://python-chess.readthedocs.io/)

## License

This project is for educational purposes. Please check licenses for dependencies.

