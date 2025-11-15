#!/usr/bin/env python3
"""
Chess Piece Detection - Inference Demo

This script demonstrates how to use the trained YOLO model to detect
chess pieces in images and extract board state.
"""

import os
from ultralytics import YOLO
import chess


# Class ID to piece mapping
CLASS_TO_PIECE = {
    0: 'P',   # white pawn
    1: 'N',   # white knight
    2: 'B',   # white bishop
    3: 'R',   # white rook
    4: 'Q',   # white queen
    5: 'K',   # white king
    6: 'p',   # black pawn
    7: 'n',   # black knight
    8: 'b',   # black bishop
    9: 'r',   # black rook
    10: 'q',  # black queen
    11: 'k',  # black king
}


def detect_pieces(model_path, image_path, conf_threshold=0.25, save_result=True):
    """
    Detect chess pieces in an image.
    
    Args:
        model_path: Path to trained YOLO model weights
        image_path: Path to chess board image
        conf_threshold: Confidence threshold for detections (0-1)
        save_result: Whether to save annotated image
    
    Returns:
        List of detections with format: [(class_id, confidence, x, y, w, h), ...]
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Load model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Run inference
    print(f"Running inference on: {image_path}")
    results = model(image_path, conf=conf_threshold, verbose=False)
    
    detections = []
    for result in results:
        boxes = result.boxes
        
        print(f"\n✅ Detected {len(boxes)} pieces:")
        print("-" * 60)
        
        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x, y, w, h = box.xywh[0].tolist()  # Center x, y, width, height
            
            piece = CLASS_TO_PIECE.get(class_id, '?')
            color = "White" if class_id < 6 else "Black"
            piece_name = result.names[class_id]
            
            print(f"  {piece_name:20s} | Conf: {confidence:.2%} | Pos: ({x:.0f}, {y:.0f})")
            
            detections.append((class_id, confidence, x, y, w, h))
        
        # Save annotated image
        if save_result:
            output_path = image_path.replace('.png', '_detected.jpg').replace('.jpg', '_detected.jpg')
            result.save(filename=output_path)
            print(f"\n💾 Annotated image saved: {output_path}")
    
    return detections


def coords_to_square(x, y, board_size=512):
    """
    Convert pixel coordinates to chess square notation.
    
    Args:
        x, y: Pixel coordinates (assuming 0,0 is top-left)
        board_size: Size of the board image in pixels
    
    Returns:
        Chess square notation (e.g., 'e4')
    """
    # Normalize to 0-8 range
    file = int(x / board_size * 8)  # a-h (0-7)
    rank = 7 - int(y / board_size * 8)  # 1-8 (0-7), flipped
    
    # Clamp to valid range
    file = max(0, min(7, file))
    rank = max(0, min(7, rank))
    
    # Convert to chess notation
    file_letter = chr(ord('a') + file)
    rank_number = str(rank + 1)
    
    return f"{file_letter}{rank_number}"


def detections_to_board(detections, board_size=512):
    """
    Convert detections to a chess.Board object.
    
    Args:
        detections: List of detections from detect_pieces()
        board_size: Size of the board image in pixels
    
    Returns:
        chess.Board object with detected position
    """
    board = chess.Board.empty()
    
    print("\n📋 Reconstructing board position:")
    print("-" * 60)
    
    for class_id, confidence, x, y, w, h in detections:
        piece_symbol = CLASS_TO_PIECE.get(class_id, '?')
        square_notation = coords_to_square(x, y, board_size)
        square = chess.parse_square(square_notation)
        
        # Determine piece type and color
        piece_type_map = {
            'P': chess.PAWN, 'N': chess.KNIGHT, 'B': chess.BISHOP,
            'R': chess.ROOK, 'Q': chess.QUEEN, 'K': chess.KING,
            'p': chess.PAWN, 'n': chess.KNIGHT, 'b': chess.BISHOP,
            'r': chess.ROOK, 'q': chess.QUEEN, 'k': chess.KING,
        }
        
        piece_type = piece_type_map.get(piece_symbol, chess.PAWN)
        color = chess.WHITE if piece_symbol.isupper() else chess.BLACK
        
        piece = chess.Piece(piece_type, color)
        board.set_piece_at(square, piece)
        
        print(f"  {piece_symbol} at {square_notation} (confidence: {confidence:.2%})")
    
    return board


def main():
    """Example usage."""
    import sys
    
    # Default paths
    model_path = "runs/detect/chess_piece_detection/weights/best.pt"
    image_path = "positions_out/images/val/pos_0080.png"
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    if len(sys.argv) > 2:
        model_path = sys.argv[2]
    
    print("=" * 70)
    print("  Chess Piece Detection - Inference Demo")
    print("=" * 70)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found: {model_path}")
        print("\nPlease train the model first:")
        print("  python train_chess_model.py")
        return
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"\n❌ Image not found: {image_path}")
        print("\nUsage:")
        print("  python inference_demo.py <image_path> [model_path]")
        return
    
    try:
        # Detect pieces
        detections = detect_pieces(model_path, image_path, conf_threshold=0.25)
        
        # Reconstruct board
        board = detections_to_board(detections, board_size=512)
        
        # Print board
        print("\n♟️  Detected Board Position:")
        print("=" * 70)
        print(board)
        print()
        
        # Print FEN
        fen = board.board_fen()  # Board FEN without move info
        print(f"📝 FEN: {fen}")
        
        # Count pieces
        piece_counts = {}
        for piece_symbol in CLASS_TO_PIECE.values():
            count = str(board).count(piece_symbol)
            if count > 0:
                piece_counts[piece_symbol] = count
        
        print(f"\n📊 Piece Count:")
        white_pieces = {k: v for k, v in piece_counts.items() if k.isupper()}
        black_pieces = {k: v for k, v in piece_counts.items() if k.islower()}
        
        print(f"  White: {dict(white_pieces)}")
        print(f"  Black: {dict(black_pieces)}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

