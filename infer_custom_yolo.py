#!/usr/bin/env python3
"""
Inference with Custom YOLO11-XS

Run inference on images using the trained custom YOLO11-XS model.
"""

import torch
import cv2
import numpy as np
import argparse
from pathlib import Path

from yolo11_xs_model import create_yolo11_xs


# Chess piece class names
CLASS_NAMES = {
    0: 'white_pawn',
    1: 'white_knight',
    2: 'white_bishop',
    3: 'white_rook',
    4: 'white_queen',
    5: 'white_king',
    6: 'black_pawn',
    7: 'black_knight',
    8: 'black_bishop',
    9: 'black_rook',
    10: 'black_queen',
    11: 'black_king',
}


def load_model(checkpoint_path, num_classes=12, alpha=0.5, img_size=512, device='cuda'):
    """Load trained model from checkpoint"""
    model = create_yolo11_xs(num_classes=num_classes, alpha=alpha, img_size=img_size)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✅ Loaded model from {checkpoint_path}")
    print(f"   Trained for {checkpoint['epoch']} epochs")
    print(f"   Val loss: {checkpoint['val_loss']:.4f}")
    
    return model


def preprocess_image(image_path, img_size=512):
    """Load and preprocess image"""
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Store original size
    orig_h, orig_w = image.shape[:2]
    
    # Resize
    image_resized = cv2.resize(image, (img_size, img_size))
    
    # Normalize
    image_normalized = image_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_normalized = (image_normalized - mean) / std
    
    # Convert to tensor
    image_tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)
    
    return image_tensor, image, (orig_h, orig_w)


def decode_predictions(predictions, img_size=512, conf_threshold=0.25, iou_threshold=0.45):
    """
    Decode predictions from model output (simplified version).
    
    Args:
        predictions: List of model outputs at different scales
        img_size: Image size used for inference
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
    
    Returns:
        detections: List of detected boxes (class, conf, x, y, w, h)
    """
    detections = []
    strides = [8, 16, 32]
    
    for pred, stride in zip(predictions, strides):
        bs, num_out, h, w = pred.shape
        pred = pred.permute(0, 2, 3, 1).contiguous()  # (1, H, W, num_out)
        pred = pred[0]  # Remove batch dimension
        
        # Split predictions
        num_classes = 12
        pred_cls = pred[..., :num_classes]  # (H, W, num_classes)
        pred_box = pred[..., num_classes:]   # (H, W, 4*dfl_size)
        
        # Get class scores and predicted class
        class_scores, class_ids = pred_cls.max(dim=-1)  # (H, W)
        class_probs = torch.sigmoid(class_scores)
        
        # Filter by confidence
        mask = class_probs > conf_threshold
        
        if mask.sum() == 0:
            continue
        
        # Get grid coordinates
        grid_y, grid_x = torch.meshgrid(
            torch.arange(h, device=pred.device),
            torch.arange(w, device=pred.device),
            indexing='ij'
        )
        
        # Extract detections
        for i in range(h):
            for j in range(w):
                if not mask[i, j]:
                    continue
                
                conf = class_probs[i, j].item()
                class_id = class_ids[i, j].item()
                
                # Decode box (simplified)
                box_data = pred_box[i, j]
                x_offset = torch.sigmoid(box_data[0]).item()
                y_offset = torch.sigmoid(box_data[1]).item()
                w_pred = torch.exp(box_data[2]).item()
                h_pred = torch.exp(box_data[3]).item()
                
                # Convert to absolute coordinates
                x_center = (j + x_offset) * stride
                y_center = (i + y_offset) * stride
                width = w_pred * stride
                height = h_pred * stride
                
                # Normalize to [0, 1]
                x_center /= img_size
                y_center /= img_size
                width /= img_size
                height /= img_size
                
                detections.append([class_id, conf, x_center, y_center, width, height])
    
    return detections


def draw_detections(image, detections, orig_size):
    """Draw bounding boxes on image"""
    orig_h, orig_w = orig_size
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    colors = {
        0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255),
        3: (255, 255, 0), 4: (255, 0, 255), 5: (0, 255, 255),
        6: (128, 0, 0), 7: (0, 128, 0), 8: (0, 0, 128),
        9: (128, 128, 0), 10: (128, 0, 128), 11: (0, 128, 128),
    }
    
    for det in detections:
        class_id, conf, x_center, y_center, width, height = det
        
        # Convert to pixel coordinates
        x1 = int((x_center - width / 2) * orig_w)
        y1 = int((y_center - height / 2) * orig_h)
        x2 = int((x_center + width / 2) * orig_w)
        y2 = int((y_center + height / 2) * orig_h)
        
        # Draw box
        color = colors.get(int(class_id), (255, 255, 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"{CLASS_NAMES[int(class_id)]}: {conf:.2f}"
        cv2.putText(image, label, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return image


def main():
    parser = argparse.ArgumentParser(description='Inference with custom YOLO11-XS')
    parser.add_argument('--weights', type=str, default='runs/train/yolo11xs/weights/best.pt',
                       help='Path to model weights')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--output', type=str, default='output.jpg',
                       help='Path to save output image')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--img-size', type=int, default=512,
                       help='Inference image size')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Load model
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = load_model(args.weights, img_size=args.img_size, device=device)
    
    # Load and preprocess image
    print(f"\n📷 Loading image: {args.source}")
    image_tensor, image_orig, orig_size = preprocess_image(args.source, args.img_size)
    image_tensor = image_tensor.to(device)
    
    # Run inference
    print("🔮 Running inference...")
    with torch.no_grad():
        predictions = model(image_tensor)
    
    # Decode predictions
    print("📦 Decoding predictions...")
    detections = decode_predictions(predictions, args.img_size, args.conf)
    
    print(f"\n✅ Detected {len(detections)} objects:")
    for i, det in enumerate(detections, 1):
        class_id, conf, x, y, w, h = det
        print(f"   {i}. {CLASS_NAMES[int(class_id)]}: {conf:.2%}")
    
    # Draw and save results
    print(f"\n💾 Saving results to: {args.output}")
    result_image = draw_detections(image_orig, detections, orig_size)
    cv2.imwrite(args.output, result_image)
    
    print("\n✅ Done!")


if __name__ == '__main__':
    main()

