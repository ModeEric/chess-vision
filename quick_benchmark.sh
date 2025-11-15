#!/bin/bash
# Quick Benchmark Script
# Compare original vs compressed model performance

echo "🔍 Quick Performance Benchmark"
echo "=============================="
echo ""

# Check if models exist
ORIGINAL="runs/detect/chess_piece_detection/weights/best.pt"
COMPRESSED="runs/detect/chess_compressed/weights/best.pt"

if [ ! -f "$ORIGINAL" ]; then
    echo "❌ Original model not found: $ORIGINAL"
    echo "Please train the model first: python train_chess_model.py"
    exit 1
fi

if [ ! -f "$COMPRESSED" ]; then
    echo "⚠️  Compressed model not found: $COMPRESSED"
    echo "Running compression pipeline first..."
    python train_compressed_model.py pipeline
    echo ""
fi

# Find a test image
IMAGE=""
for img in positions_out/images/val/pos_0080.png positions_out/images/val/pos_0081.png positions_out/pos_0001.png; do
    if [ -f "$img" ]; then
        IMAGE="$img"
        break
    fi
done

if [ -z "$IMAGE" ]; then
    echo "❌ No test image found. Please generate data first."
    exit 1
fi

echo "📊 Comparing models:"
echo "   Original: $ORIGINAL"
echo "   Compressed: $COMPRESSED"
echo "   Test image: $IMAGE"
echo ""

# Run benchmark
python benchmark_performance.py "$ORIGINAL" "$COMPRESSED" "$IMAGE"

