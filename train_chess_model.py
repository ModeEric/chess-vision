"""
Chess Piece Detection Model Training Script

This script trains a YOLO11 model to detect and classify chess pieces on a board.
The model can identify 12 different classes:
- 6 white pieces (pawn, knight, bishop, rook, queen, king)
- 6 black pieces (pawn, knight, bishop, rook, queen, king)

Usage:
    python train_chess_model.py
"""

import os
from ultralytics import YOLO

# --------------------
# Training Configuration
# --------------------
CONFIG = {
    # Model configuration
    'model_size': 'yolo11n.pt',  # Options: yolo11n, yolo11s, yolo11m, yolo11l, yolo11x
                                  # n = nano (fastest), x = extra large (most accurate)
    
    # Dataset
    'data': 'chess_dataset.yaml',
    
    # Training hyperparameters
    'epochs': 100,               # Number of training epochs
    'imgsz': 512,                # Image size (matches our generated data)
    'batch': 16,                 # Batch size (adjust based on GPU memory)
    'patience': 20,              # Early stopping patience
    
    # Optimization
    'optimizer': 'AdamW',        # Optimizer (AdamW, SGD, Adam)
    'lr0': 0.001,                # Initial learning rate
    'lrf': 0.01,                 # Final learning rate (lr0 * lrf)
    'momentum': 0.937,           # SGD momentum/Adam beta1
    'weight_decay': 0.0005,      # Optimizer weight decay
    
    # Augmentation (data augmentation settings)
    'hsv_h': 0.015,              # Hue augmentation
    'hsv_s': 0.7,                # Saturation augmentation
    'hsv_v': 0.4,                # Value augmentation
    'degrees': 0.0,              # Rotation (0 = no rotation, good for chess)
    'translate': 0.1,            # Translation
    'scale': 0.5,                # Scale
    'flipud': 0.0,               # Vertical flip probability (0 = no flip)
    'fliplr': 0.0,               # Horizontal flip probability (0 = no flip, chess boards are orientation-specific)
    'mosaic': 1.0,               # Mosaic augmentation probability
    
    # Hardware
    'device': '',                # Device to use ('' = auto-detect, 'cpu', '0' for GPU 0, '0,1' for multi-GPU)
    'workers': 8,                # Number of worker threads for data loading
    
    # Output
    'project': 'runs/detect',    # Project directory
    'name': 'chess_piece_detection',  # Experiment name
    'exist_ok': False,           # Overwrite existing experiment
    'pretrained': True,          # Use pretrained weights
    'verbose': True,             # Verbose output
    
    # Validation
    'val': True,                 # Validate during training
    'save': True,                # Save checkpoints
    'save_period': -1,           # Save checkpoint every x epochs (-1 = only last)
    'cache': False,              # Cache images for faster training (uses more RAM)
}


def train_model():
    """Train the chess piece detection model."""
    
    print("=" * 70)
    print("Chess Piece Detection Model Training")
    print("=" * 70)
    
    # Check if dataset exists
    if not os.path.exists(CONFIG['data']):
        print(f"\n❌ Error: Dataset configuration file '{CONFIG['data']}' not found!")
        print("Please run 'python generate_data.py' first to create the dataset.")
        return
    
    # Check if data directory exists
    data_dir = 'positions_out'
    if not os.path.exists(data_dir):
        print(f"\n❌ Error: Data directory '{data_dir}' not found!")
        print("Please run 'python generate_data.py' first to create the dataset.")
        return
    
    print(f"\n📊 Dataset: {CONFIG['data']}")
    print(f"🏗️  Model: {CONFIG['model_size']}")
    print(f"📈 Epochs: {CONFIG['epochs']}")
    print(f"🖼️  Image Size: {CONFIG['imgsz']}x{CONFIG['imgsz']}")
    print(f"📦 Batch Size: {CONFIG['batch']}")
    print(f"💾 Output: {CONFIG['project']}/{CONFIG['name']}")
    print()
    
    # Load model
    print("Loading YOLO model...")
    model = YOLO(CONFIG['model_size'])
    
    # Train model
    print("\nStarting training...\n")
    results = model.train(
        data=CONFIG['data'],
        epochs=CONFIG['epochs'],
        imgsz=CONFIG['imgsz'],
        batch=CONFIG['batch'],
        patience=CONFIG['patience'],
        optimizer=CONFIG['optimizer'],
        lr0=CONFIG['lr0'],
        lrf=CONFIG['lrf'],
        momentum=CONFIG['momentum'],
        weight_decay=CONFIG['weight_decay'],
        hsv_h=CONFIG['hsv_h'],
        hsv_s=CONFIG['hsv_s'],
        hsv_v=CONFIG['hsv_v'],
        degrees=CONFIG['degrees'],
        translate=CONFIG['translate'],
        scale=CONFIG['scale'],
        flipud=CONFIG['flipud'],
        fliplr=CONFIG['fliplr'],
        mosaic=CONFIG['mosaic'],
        device=CONFIG['device'],
        workers=CONFIG['workers'],
        project=CONFIG['project'],
        name=CONFIG['name'],
        exist_ok=CONFIG['exist_ok'],
        pretrained=CONFIG['pretrained'],
        verbose=CONFIG['verbose'],
        val=CONFIG['val'],
        save=CONFIG['save'],
        save_period=CONFIG['save_period'],
        cache=CONFIG['cache'],
    )
    
    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {CONFIG['project']}/{CONFIG['name']}")
    print(f"🎯 Best model: {CONFIG['project']}/{CONFIG['name']}/weights/best.pt")
    print(f"📊 Metrics: {CONFIG['project']}/{CONFIG['name']}/results.png")
    print("\n💡 To use the model for inference:")
    print(f"   from ultralytics import YOLO")
    print(f"   model = YOLO('{CONFIG['project']}/{CONFIG['name']}/weights/best.pt')")
    print(f"   results = model('path/to/chess_board.png')")
    print()
    
    return results


def validate_model(model_path=None):
    """
    Validate a trained model on the validation set.
    
    Args:
        model_path: Path to the trained model weights. If None, uses the latest trained model.
    """
    if model_path is None:
        model_path = f"{CONFIG['project']}/{CONFIG['name']}/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found at {model_path}")
        return
    
    print(f"\n🔍 Validating model: {model_path}")
    model = YOLO(model_path)
    results = model.val(data=CONFIG['data'])
    
    print("\n📊 Validation Results:")
    print(f"   mAP50: {results.box.map50:.4f}")
    print(f"   mAP50-95: {results.box.map:.4f}")
    
    return results


def inference_example(model_path=None, image_path='positions_out/images/val/pos_0080.png'):
    """
    Run inference on a sample image.
    
    Args:
        model_path: Path to the trained model weights
        image_path: Path to the image to run inference on
    """
    if model_path is None:
        model_path = f"{CONFIG['project']}/{CONFIG['name']}/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found at {model_path}")
        print("Please train the model first by running: python train_chess_model.py")
        return
    
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return
    
    print(f"\n🔮 Running inference on: {image_path}")
    model = YOLO(model_path)
    results = model(image_path)
    
    # Display results
    for result in results:
        boxes = result.boxes
        print(f"\n✅ Detected {len(boxes)} pieces:")
        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]
            print(f"   - {class_name}: {confidence:.2%}")
        
        # Save result image
        output_path = 'inference_result.jpg'
        result.save(filename=output_path)
        print(f"\n💾 Result saved to: {output_path}")
    
    return results


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == 'train':
            train_model()
        
        elif command == 'validate':
            model_path = sys.argv[2] if len(sys.argv) > 2 else None
            validate_model(model_path)
        
        elif command == 'infer':
            model_path = sys.argv[2] if len(sys.argv) > 2 else None
            image_path = sys.argv[3] if len(sys.argv) > 3 else 'positions_out/images/val/pos_0080.png'
            inference_example(model_path, image_path)
        
        else:
            print(f"❌ Unknown command: {command}")
            print("Usage:")
            print("  python train_chess_model.py train                    # Train the model")
            print("  python train_chess_model.py validate [model_path]    # Validate model")
            print("  python train_chess_model.py infer [model_path] [img] # Run inference")
    
    else:
        # Default: train the model
        train_model()

