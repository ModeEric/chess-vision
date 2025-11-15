"""
YOLO Dataset Loader for Chess Piece Detection

Loads images and YOLO format labels for training custom YOLO models.
"""

import os
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ChessYOLODataset(Dataset):
    """Dataset class for YOLO format chess piece detection"""
    
    def __init__(self, img_dir, label_dir, img_size=512, augment=False, max_objects=100):
        """
        Args:
            img_dir: Directory containing images
            label_dir: Directory containing YOLO format labels
            img_size: Target image size
            augment: Whether to apply data augmentation
            max_objects: Maximum number of objects per image
        """
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.augment = augment
        self.max_objects = max_objects
        
        # Get all image files
        self.img_files = sorted(list(self.img_dir.glob('*.png')) + 
                               list(self.img_dir.glob('*.jpg')))
        
        if len(self.img_files) == 0:
            raise ValueError(f"No images found in {img_dir}")
        
        print(f"Found {len(self.img_files)} images in {img_dir}")
        
        # Setup augmentation
        self.setup_augmentation()
    
    def setup_augmentation(self):
        """Setup data augmentation pipelines"""
        
        if self.augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.0),  # Don't flip chess boards
                A.VerticalFlip(p=0.0),     # Don't flip chess boards
                A.RandomBrightnessContrast(p=0.3),
                A.HueSaturationValue(p=0.3),
                A.GaussNoise(p=0.2),
                A.Blur(blur_limit=3, p=0.1),
                A.Resize(self.img_size, self.img_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
        else:
            self.transform = A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.img_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels
        label_path = self.label_dir / f"{img_path.stem}.txt"
        
        boxes = []
        class_labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        x_center, y_center, width, height = map(float, parts[1:])
                        boxes.append([x_center, y_center, width, height])
                        class_labels.append(class_id)
        
        # Apply transformations
        if len(boxes) > 0:
            transformed = self.transform(image=image, bboxes=boxes, class_labels=class_labels)
            image = transformed['image']
            boxes = transformed['bboxes']
            class_labels = transformed['class_labels']
        else:
            transformed = self.transform(image=image, bboxes=[[0,0,0,0]], class_labels=[0])
            image = transformed['image']
            boxes = []
            class_labels = []
        
        # Convert to tensor format
        num_objects = len(boxes)
        target = torch.zeros((self.max_objects, 5))  # class, x, y, w, h
        
        if num_objects > 0:
            for i, (box, cls) in enumerate(zip(boxes[:self.max_objects], class_labels[:self.max_objects])):
                target[i, 0] = cls
                target[i, 1:] = torch.tensor(box)
        
        return image, target, num_objects
    
    @staticmethod
    def collate_fn(batch):
        """Custom collate function for batching"""
        images, targets, num_objects = zip(*batch)
        images = torch.stack(images, 0)
        targets = torch.stack(targets, 0)
        num_objects = torch.tensor(num_objects)
        return images, targets, num_objects


def create_dataloaders(data_root='positions_out', batch_size=16, img_size=512, 
                      num_workers=4, pin_memory=True):
    """
    Create train and validation dataloaders.
    
    Args:
        data_root: Root directory containing images/ and labels/ folders
        batch_size: Batch size
        img_size: Input image size
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for faster GPU transfer
    
    Returns:
        train_loader, val_loader, train_dataset, val_dataset
    """
    
    train_img_dir = os.path.join(data_root, 'images', 'train')
    train_label_dir = os.path.join(data_root, 'labels', 'train')
    val_img_dir = os.path.join(data_root, 'images', 'val')
    val_label_dir = os.path.join(data_root, 'labels', 'val')
    
    # Create datasets
    train_dataset = ChessYOLODataset(
        train_img_dir, 
        train_label_dir,
        img_size=img_size,
        augment=True
    )
    
    val_dataset = ChessYOLODataset(
        val_img_dir,
        val_label_dir,
        img_size=img_size,
        augment=False
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=ChessYOLODataset.collate_fn,
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=ChessYOLODataset.collate_fn,
        drop_last=False
    )
    
    return train_loader, val_loader, train_dataset, val_dataset


if __name__ == '__main__':
    print("="*70)
    print("Testing YOLO Dataset")
    print("="*70)
    
    # Test dataset
    train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(
        batch_size=4,
        img_size=512,
        num_workers=0
    )
    
    print(f"\nTrain dataset: {len(train_dataset)} images")
    print(f"Val dataset: {len(val_dataset)} images")
    
    # Test loading a batch
    print("\nLoading a batch...")
    images, targets, num_objects = next(iter(train_loader))
    
    print(f"Images shape: {images.shape}")
    print(f"Targets shape: {targets.shape}")
    print(f"Num objects: {num_objects}")
    
    # Check first sample
    print(f"\nFirst sample:")
    print(f"  Image: {images[0].shape}, range: [{images[0].min():.2f}, {images[0].max():.2f}]")
    print(f"  Objects: {num_objects[0]}")
    print(f"  Target boxes (first 5):")
    for i in range(min(5, num_objects[0])):
        cls, x, y, w, h = targets[0, i]
        print(f"    Class {int(cls)}: ({x:.3f}, {y:.3f}, {w:.3f}, {h:.3f})")
    
    print("\n✅ Dataset test complete!")

