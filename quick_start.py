#!/usr/bin/env python3
"""
Quick Start Script for Chess Vision

This script provides an interactive setup and training pipeline for the chess piece detection project.
"""

import os
import sys
import subprocess


def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def check_dependencies():
    """Check if required packages are installed."""
    print_header("Checking Dependencies")
    
    required_packages = {
        'ultralytics': 'YOLO11',
        'chess': 'Python Chess',
        'cairosvg': 'CairoSVG',
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {name} is installed")
        except ImportError:
            print(f"❌ {name} is missing")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        response = input("\nWould you like to install missing packages? (y/n): ")
        if response.lower() == 'y':
            print("\nInstalling dependencies...")
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
            print("\n✅ Dependencies installed!")
        else:
            print("\nPlease install dependencies manually:")
            print("  pip install -r requirements.txt")
            return False
    
    return True


def generate_dataset():
    """Generate the chess dataset."""
    print_header("Step 1: Generate Training Data")
    
    if os.path.exists('positions_out/images/train'):
        response = input("Dataset already exists. Regenerate? (y/n): ")
        if response.lower() != 'y':
            print("Using existing dataset.")
            return True
    
    print("\n📊 Generating chess position dataset...")
    print("This will create 100 images with YOLO format labels.\n")
    
    try:
        subprocess.run([sys.executable, 'generate_data.py'], check=True)
        print("\n✅ Dataset generated successfully!")
        return True
    except subprocess.CalledProcessError:
        print("\n❌ Failed to generate dataset.")
        return False


def train_model():
    """Train the YOLO model."""
    print_header("Step 2: Train YOLO Model")
    
    print("🏋️  Training configuration:")
    print("  - Model: YOLO11n (nano - fastest)")
    print("  - Epochs: 100")
    print("  - Image size: 512x512")
    print("  - Batch size: 16")
    print("  - Classes: 12 (6 white + 6 black pieces)")
    
    print("\n⏱️  Expected training time:")
    print("  - GPU: ~10-20 minutes")
    print("  - CPU: ~1-2 hours")
    
    response = input("\nStart training? (y/n): ")
    if response.lower() != 'y':
        print("Training skipped.")
        return False
    
    print("\n🚀 Starting training...\n")
    
    try:
        subprocess.run([sys.executable, 'train_chess_model.py', 'train'], check=True)
        print("\n✅ Training completed!")
        return True
    except subprocess.CalledProcessError:
        print("\n❌ Training failed.")
        return False


def run_inference():
    """Run inference on a sample image."""
    print_header("Step 3: Test Model (Inference)")
    
    model_path = "runs/detect/chess_piece_detection/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Trained model not found at: {model_path}")
        print("Please train the model first.")
        return False
    
    print("🔮 Running inference on a validation image...\n")
    
    try:
        subprocess.run([
            sys.executable, 
            'train_chess_model.py', 
            'infer',
            model_path
        ], check=True)
        print("\n✅ Inference completed!")
        print("Check 'inference_result.jpg' for the output.")
        return True
    except subprocess.CalledProcessError:
        print("\n❌ Inference failed.")
        return False


def main():
    """Main quick start workflow."""
    print_header("Chess Vision - Quick Start")
    
    print("🎯 This script will:")
    print("  1. Check and install dependencies")
    print("  2. Generate training dataset")
    print("  3. Train YOLO model")
    print("  4. Run inference test")
    
    input("\nPress Enter to continue...")
    
    # Step 0: Check dependencies
    if not check_dependencies():
        print("\n❌ Please install dependencies before continuing.")
        return
    
    # Step 1: Generate dataset
    if not generate_dataset():
        print("\n❌ Dataset generation failed. Exiting.")
        return
    
    # Step 2: Train model
    if not train_model():
        print("\n⚠️  Training skipped or failed.")
        response = input("\nContinue to inference test? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Step 3: Run inference
    run_inference()
    
    print_header("🎉 Quick Start Complete!")
    
    print("📚 Next steps:")
    print("  - Review results in: runs/detect/chess_piece_detection/")
    print("  - Improve accuracy by generating more data (edit NUM_POSITIONS in generate_data.py)")
    print("  - Try different model sizes (edit model_size in train_chess_model.py)")
    print("  - Use your model: model = YOLO('runs/detect/chess_piece_detection/weights/best.pt')")
    print("\n📖 See README.md for detailed documentation.\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user. Exiting...")
        sys.exit(0)

