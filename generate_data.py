import os
import random
import csv
import chess
import chess.svg
import cairosvg

# --------------------
# Config
# --------------------
NUM_POSITIONS = 100         # how many images to generate
MIN_PLIES = 10              # min number of half-moves from the start
MAX_PLIES = 80              # max number of half-moves from the start
OUT_DIR = "positions_out"   # folder to save images + metadata
BOARD_SIZE = 512            # PNG size (pixels)
TRAIN_RATIO = 0.8           # 80% training, 20% validation

# Chess piece classes for YOLO (12 classes total)
PIECE_CLASSES = {
    'P': 0,  # white pawn
    'N': 1,  # white knight
    'B': 2,  # white bishop
    'R': 3,  # white rook
    'Q': 4,  # white queen
    'K': 5,  # white king
    'p': 6,  # black pawn
    'n': 7,  # black knight
    'b': 8,  # black bishop
    'r': 9,  # black rook
    'q': 10, # black queen
    'k': 11  # black king
}

os.makedirs(OUT_DIR, exist_ok=True)

random.seed(42)

# --------------------
# Helper functions
# --------------------

def material_count(board: chess.Board):
    """Return simple material counts for each side (no piece-square tables)."""
    piece_values = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9
    }
    white_score = 0
    black_score = 0
    for square, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        value = piece_values.get(piece.piece_type, 0)
        if piece.color == chess.WHITE:
            white_score += value
        else:
            black_score += value
    return white_score, black_score

def is_reasonable(board: chess.Board) -> bool:
    """Heuristics for 'reasonable' positions."""
    # Must be a valid legal position and not game over
    if not board.is_valid():
        return False
    if board.is_game_over():
        return False

    # Kings must be present (python-chess should already enforce, but just in case)
    if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
        return False

    # Avoid totally empty / trivial positions: some material for both sides
    w_mat, b_mat = material_count(board)
    if w_mat < 2 and b_mat < 2:
        return False

    # Avoid totally insane material imbalances (optional)
    if max(w_mat, b_mat) > 25:
        return False

    return True

def random_reasonable_position(min_plies=10, max_plies=80, max_tries=50) -> chess.Board:
    """Play random legal moves from start until we get a 'reasonable' position."""
    for _ in range(max_tries):
        board = chess.Board()
        num_plies = random.randint(min_plies, max_plies)

        for _ in range(num_plies):
            if board.is_game_over():
                break
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            move = random.choice(legal_moves)
            board.push(move)

        if is_reasonable(board):
            return board

    # Fallback: just return startpos if we fail to find something after many tries
    return chess.Board()

def save_board_as_png(board: chess.Board, filename: str, size: int = 512):
    """Render a board as an SVG then convert to PNG."""
    svg_str = chess.svg.board(
        board=board,
        size=size,
        coordinates=True,
        lastmove=board.move_stack[-1] if board.move_stack else None
    )
    cairosvg.svg2png(bytestring=svg_str.encode("utf-8"), write_to=filename)

def create_yolo_labels(board: chess.Board, label_file: str):
    """
    Create YOLO format labels for chess pieces.
    Format: class_id x_center y_center width height (all normalized 0-1)
    
    The chess board coordinates with rank/file:
    Rank 8 (top) -> y = 0-0.125
    Rank 1 (bottom) -> y = 0.875-1.0
    File a (left) -> x = 0-0.125
    File h (right) -> x = 0.875-1.0
    """
    labels = []
    square_size = 1.0 / 8.0  # Each square is 1/8 of the board
    
    for square, piece in board.piece_map().items():
        # Get piece class
        piece_symbol = piece.symbol()
        if piece_symbol not in PIECE_CLASSES:
            continue
        class_id = PIECE_CLASSES[piece_symbol]
        
        # Get square coordinates (0-63)
        file = chess.square_file(square)  # 0-7 (a-h)
        rank = chess.square_rank(square)  # 0-7 (1-8)
        
        # Convert to YOLO format (normalized coordinates)
        # Chess rank 0 (rank 1) is at the bottom, YOLO y=1 is at bottom
        # So we need to flip: rank 7 -> y_center around 0.0625, rank 0 -> y_center around 0.9375
        x_center = (file + 0.5) * square_size
        y_center = ((7 - rank) + 0.5) * square_size  # Flip vertically
        width = square_size
        height = square_size
        
        labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    # Write labels to file
    with open(label_file, 'w') as f:
        f.write('\n'.join(labels) + '\n' if labels else '')

# --------------------
# Main generation loop
# --------------------

# Create dataset directories for YOLO
train_images_dir = os.path.join(OUT_DIR, "images", "train")
val_images_dir = os.path.join(OUT_DIR, "images", "val")
train_labels_dir = os.path.join(OUT_DIR, "labels", "train")
val_labels_dir = os.path.join(OUT_DIR, "labels", "val")

os.makedirs(train_images_dir, exist_ok=True)
os.makedirs(val_images_dir, exist_ok=True)
os.makedirs(train_labels_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)

metadata_path = os.path.join(OUT_DIR, "positions.csv")
with open(metadata_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "fen", "turn", "white_material", "black_material", "split"])

    for i in range(NUM_POSITIONS):
        board = random_reasonable_position(MIN_PLIES, MAX_PLIES)
        
        # Determine train/val split
        is_train = i < int(NUM_POSITIONS * TRAIN_RATIO)
        split = "train" if is_train else "val"
        
        # Save to appropriate directory
        if is_train:
            img_path = os.path.join(train_images_dir, f"pos_{i:04d}.png")
            label_path = os.path.join(train_labels_dir, f"pos_{i:04d}.txt")
        else:
            img_path = os.path.join(val_images_dir, f"pos_{i:04d}.png")
            label_path = os.path.join(val_labels_dir, f"pos_{i:04d}.txt")
        
        # Save image and labels
        save_board_as_png(board, img_path, size=BOARD_SIZE)
        create_yolo_labels(board, label_path)

        w_mat, b_mat = material_count(board)
        writer.writerow([
            i,
            board.fen(),
            "white" if board.turn == chess.WHITE else "black",
            w_mat,
            b_mat,
            split
        ])

        print(f"Saved {img_path} ({split}): FEN={board.fen()}")

num_train = int(NUM_POSITIONS * TRAIN_RATIO)
num_val = NUM_POSITIONS - num_train
print(f"\nDone! Generated {NUM_POSITIONS} positions:")
print(f"  - Training: {num_train} images in {train_images_dir}")
print(f"  - Validation: {num_val} images in {val_images_dir}")
print(f"  - Labels saved to {OUT_DIR}/labels/")
