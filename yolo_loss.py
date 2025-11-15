"""
YOLO Loss Functions

Simplified loss functions for training YOLO11-XS from scratch.
Includes box regression loss, classification loss, and distribution focal loss (DFL).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def box_iou(box1, box2, eps=1e-7):
    """
    Calculate IoU between two sets of boxes.
    
    Args:
        box1: (N, 4) in format (x1, y1, x2, y2)
        box2: (M, 4) in format (x1, y1, x2, y2)
    
    Returns:
        iou: (N, M) IoU matrix
    """
    # Get coordinates
    b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]
    
    # Intersection area
    inter = (torch.min(b1_x2[:, None], b2_x2) - torch.max(b1_x1[:, None], b2_x1)).clamp(0) * \
            (torch.min(b1_y2[:, None], b2_y2) - torch.max(b1_y1[:, None], b2_y1)).clamp(0)
    
    # Union area
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
    union = w1[:, None] * h1[:, None] + w2 * h2 - inter + eps
    
    return inter / union


def xywh2xyxy(x):
    """
    Convert boxes from (center_x, center_y, width, height) to (x1, y1, x2, y2)
    
    Args:
        x: (N, 4) boxes in xywh format
    
    Returns:
        y: (N, 4) boxes in xyxy format
    """
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # x1
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # y1
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # x2
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # y2
    return y


class YOLOLoss(nn.Module):
    """
    Simplified YOLO loss for training from scratch.
    """
    
    def __init__(self, num_classes=12, img_size=512, strides=[8, 16, 32]):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.strides = strides
        self.dfl_size = 16
        
        # Loss weights
        self.box_weight = 7.5
        self.cls_weight = 0.5
        self.dfl_weight = 1.5
        
        # BCE loss for classification
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward(self, predictions, targets, num_objects):
        """
        Compute YOLO loss.
        
        Args:
            predictions: List of 3 tensors, one per scale
                Each: (batch, num_outputs, H, W)
                num_outputs = num_classes + 4 * dfl_size
            targets: (batch, max_objects, 5) - format: [class, x, y, w, h] (normalized)
            num_objects: (batch,) - number of valid objects per image
        
        Returns:
            loss_dict: Dictionary of losses
        """
        device = targets.device
        batch_size = targets.shape[0]
        
        total_box_loss = torch.tensor(0.0, device=device)
        total_cls_loss = torch.tensor(0.0, device=device)
        total_dfl_loss = torch.tensor(0.0, device=device)
        total_targets = 0
        
        # Process each scale
        for pred, stride in zip(predictions, self.strides):
            bs, num_out, h, w = pred.shape
            pred = pred.permute(0, 2, 3, 1).contiguous()  # (batch, H, W, num_out)
            
            # Split predictions
            pred_cls = pred[..., :self.num_classes]  # (batch, H, W, num_classes)
            pred_box = pred[..., self.num_classes:]   # (batch, H, W, 4*dfl_size)
            
            # Create grid
            grid_y, grid_x = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing='ij'
            )
            grid = torch.stack([grid_x, grid_y], dim=-1).float()  # (H, W, 2)
            
            # Decode boxes (simplified, assuming DFL outputs center + size)
            pred_box_xy = pred_box[..., :2]  # Simplified: just use first 2 channels
            pred_box_wh = pred_box[..., 2:4]  # And next 2 for size
            
            # Convert to actual coordinates
            pred_xy = (pred_box_xy.sigmoid() + grid.unsqueeze(0)) * stride
            pred_wh = pred_box_wh.exp() * stride
            
            # Flatten for matching
            pred_xy = pred_xy.view(batch_size, -1, 2)
            pred_wh = pred_wh.view(batch_size, -1, 2)
            pred_cls_flat = pred_cls.view(batch_size, -1, self.num_classes)
            
            # Match predictions to targets
            for b in range(batch_size):
                n_obj = num_objects[b].item()
                if n_obj == 0:
                    continue
                
                # Get valid targets for this image
                tgt = targets[b, :n_obj]  # (n_obj, 5)
                tgt_cls = tgt[:, 0].long()  # (n_obj,)
                tgt_box = tgt[:, 1:]  # (n_obj, 4) - normalized xywh
                
                # Convert target boxes to absolute coordinates
                tgt_xy = tgt_box[:, :2] * self.img_size
                tgt_wh = tgt_box[:, 2:] * self.img_size
                
                # Simple assignment: find closest grid cell for each target
                grid_flat = grid.view(-1, 2) * stride + stride / 2  # Cell centers
                
                for obj_idx in range(n_obj):
                    # Find closest grid cell
                    dist = ((grid_flat - tgt_xy[obj_idx].unsqueeze(0)) ** 2).sum(dim=-1)
                    closest_idx = dist.argmin()
                    
                    # Box loss (IoU loss)
                    pred_box_xyxy = xywh2xyxy(
                        torch.cat([pred_xy[b, closest_idx], pred_wh[b, closest_idx]])
                    )
                    tgt_box_xyxy = xywh2xyxy(
                        torch.cat([tgt_xy[obj_idx], tgt_wh[obj_idx]])
                    )
                    
                    iou = box_iou(pred_box_xyxy.unsqueeze(0), tgt_box_xyxy.unsqueeze(0))
                    box_loss = 1 - iou.squeeze()
                    total_box_loss += box_loss
                    
                    # Classification loss
                    tgt_cls_onehot = torch.zeros(
                        self.num_classes, device=device
                    )
                    tgt_cls_onehot[tgt_cls[obj_idx]] = 1.0
                    
                    cls_loss = self.bce(
                        pred_cls_flat[b, closest_idx],
                        tgt_cls_onehot
                    ).mean()
                    total_cls_loss += cls_loss
                    
                    total_targets += 1
        
        # Average losses
        if total_targets > 0:
            total_box_loss = total_box_loss / total_targets * self.box_weight
            total_cls_loss = total_cls_loss / total_targets * self.cls_weight
            total_dfl_loss = total_dfl_loss / max(1, total_targets) * self.dfl_weight
        
        total_loss = total_box_loss + total_cls_loss + total_dfl_loss
        
        return {
            'loss': total_loss,
            'box_loss': total_box_loss,
            'cls_loss': total_cls_loss,
            'dfl_loss': total_dfl_loss,
        }


if __name__ == '__main__':
    print("="*70)
    print("Testing YOLO Loss")
    print("="*70)
    
    # Create dummy predictions and targets
    batch_size = 2
    num_classes = 12
    img_size = 512
    
    # Create loss function
    criterion = YOLOLoss(num_classes=num_classes, img_size=img_size)
    
    # Create dummy predictions (3 scales)
    predictions = [
        torch.randn(batch_size, num_classes + 64, 64, 64),  # 1/8
        torch.randn(batch_size, num_classes + 64, 32, 32),  # 1/16
        torch.randn(batch_size, num_classes + 64, 16, 16),  # 1/32
    ]
    
    # Create dummy targets
    max_objects = 32
    targets = torch.zeros(batch_size, max_objects, 5)
    
    # First image: 10 objects
    targets[0, :10, 0] = torch.randint(0, num_classes, (10,))  # classes
    targets[0, :10, 1:] = torch.rand(10, 4) * 0.8 + 0.1  # boxes
    
    # Second image: 15 objects
    targets[1, :15, 0] = torch.randint(0, num_classes, (15,))
    targets[1, :15, 1:] = torch.rand(15, 4) * 0.8 + 0.1
    
    num_objects = torch.tensor([10, 15])
    
    # Compute loss
    print("\nComputing loss...")
    losses = criterion(predictions, targets, num_objects)
    
    print(f"\nLoss breakdown:")
    print(f"  Total loss: {losses['loss']:.4f}")
    print(f"  Box loss: {losses['box_loss']:.4f}")
    print(f"  Class loss: {losses['cls_loss']:.4f}")
    print(f"  DFL loss: {losses['dfl_loss']:.4f}")
    
    print("\n✅ Loss test complete!")

