#!/usr/bin/env python3
"""
SVD-based Model Compression for YOLO11

This script applies Singular Value Decomposition (SVD) to compress Conv2d and Linear layers
by keeping only the most important singular values (highest eigenvalues).

The compression works by decomposing weight matrices:
  W ≈ U * Σ * V^T

Where we keep only the top-k singular values, reducing the rank of the weight matrix.
"""

import torch
import torch.nn as nn
import numpy as np
from ultralytics import YOLO
import copy
import os


class SVDConv2d(nn.Module):
    """
    SVD-compressed Conv2d layer.
    
    Decomposes Conv2d(Cin, Cout, k, k) into two layers:
      Conv2d(Cin, rank, k, k) + Conv2d(rank, Cout, 1, 1)
    
    This reduces parameters from Cin*Cout*k*k to rank*(Cin*k*k + Cout)
    """
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, 
                 padding=0, bias=False, rank=None):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.rank = rank
        
        # First conv: spatial decomposition
        self.conv1 = nn.Conv2d(
            in_channels, rank, kernel_size, 
            stride=stride, padding=padding, bias=False
        )
        
        # Second conv: 1x1 pointwise
        self.conv2 = nn.Conv2d(rank, out_channels, 1, bias=bias)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class SVDLinear(nn.Module):
    """
    SVD-compressed Linear layer.
    
    Decomposes Linear(in, out) into two layers:
      Linear(in, rank) + Linear(rank, out)
    
    This reduces parameters from in*out to rank*(in + out)
    """
    
    def __init__(self, in_features, out_features, bias=True, rank=None):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        
        self.linear1 = nn.Linear(in_features, rank, bias=False)
        self.linear2 = nn.Linear(rank, out_features, bias=bias)
    
    def forward(self, x):
        x = self.linear1(x)
        x = self.linear2(x)
        return x


def compute_svd_rank(singular_values, energy_threshold=0.95, max_rank=None):
    """
    Compute the rank needed to preserve a given energy threshold.
    
    Args:
        singular_values: Array of singular values (sorted descending)
        energy_threshold: Fraction of energy to preserve (0-1)
        max_rank: Maximum rank to use (optional)
    
    Returns:
        Rank (number of singular values to keep)
    """
    total_energy = np.sum(singular_values**2)
    cumsum_energy = np.cumsum(singular_values**2)
    
    # Find rank that preserves energy threshold
    rank = np.searchsorted(cumsum_energy, energy_threshold * total_energy) + 1
    
    # Ensure rank is at least 1
    rank = max(1, rank)
    
    # Apply max rank constraint
    if max_rank is not None:
        rank = min(rank, max_rank)
    
    return rank


def decompose_conv2d_weights(weight, bias=None, energy_threshold=0.95, max_rank=None):
    """
    Decompose Conv2d weights using SVD.
    
    Args:
        weight: Conv2d weight tensor [out_channels, in_channels, kh, kw]
        bias: Conv2d bias tensor [out_channels] or None
        energy_threshold: Fraction of energy to preserve
        max_rank: Maximum rank
    
    Returns:
        Tuple of (weight1, weight2, bias2, rank) for SVD decomposition
    """
    out_channels, in_channels, kh, kw = weight.shape
    
    # Reshape to 2D matrix: [out_channels, in_channels*kh*kw]
    weight_2d = weight.reshape(out_channels, -1).cpu().numpy()
    
    # Compute SVD
    U, S, Vt = np.linalg.svd(weight_2d, full_matrices=False)
    
    # Determine rank
    rank = compute_svd_rank(S, energy_threshold, max_rank)
    
    # Truncate to rank
    U_truncated = U[:, :rank]  # [out_channels, rank]
    S_truncated = S[:rank]      # [rank]
    Vt_truncated = Vt[:rank, :] # [rank, in_channels*kh*kw]
    
    # Distribute singular values (split sqrt between both layers for numerical stability)
    S_sqrt = np.sqrt(S_truncated)
    U_weighted = U_truncated * S_sqrt[np.newaxis, :]  # [out_channels, rank]
    V_weighted = (Vt_truncated.T * S_sqrt).T            # [rank, in_channels*kh*kw]
    
    # Reshape back for convolutions
    # Conv1: [rank, in_channels, kh, kw]
    weight1 = torch.from_numpy(V_weighted.reshape(rank, in_channels, kh, kw)).float()
    
    # Conv2: [out_channels, rank, 1, 1]
    weight2 = torch.from_numpy(U_weighted.reshape(out_channels, rank, 1, 1)).float()
    
    # Bias stays with second layer
    bias2 = bias if bias is not None else None
    
    return weight1, weight2, bias2, rank


def decompose_linear_weights(weight, bias=None, energy_threshold=0.95, max_rank=None):
    """
    Decompose Linear weights using SVD.
    
    Args:
        weight: Linear weight tensor [out_features, in_features]
        bias: Linear bias tensor [out_features] or None
        energy_threshold: Fraction of energy to preserve
        max_rank: Maximum rank
    
    Returns:
        Tuple of (weight1, weight2, bias2, rank) for SVD decomposition
    """
    weight_np = weight.cpu().numpy()
    
    # Compute SVD
    U, S, Vt = np.linalg.svd(weight_np, full_matrices=False)
    
    # Determine rank
    rank = compute_svd_rank(S, energy_threshold, max_rank)
    
    # Truncate to rank
    U_truncated = U[:, :rank]  # [out_features, rank]
    S_truncated = S[:rank]      # [rank]
    Vt_truncated = Vt[:rank, :] # [rank, in_features]
    
    # Distribute singular values
    S_sqrt = np.sqrt(S_truncated)
    U_weighted = U_truncated * S_sqrt[np.newaxis, :]
    V_weighted = (Vt_truncated.T * S_sqrt).T
    
    # Create new weights
    weight1 = torch.from_numpy(V_weighted.T).float()  # [rank, in_features]
    weight2 = torch.from_numpy(U_weighted.T).float()  # [out_features, rank]
    bias2 = bias if bias is not None else None
    
    return weight1, weight2, bias2, rank


def compress_layer(module, energy_threshold=0.95, max_rank=None):
    """
    Compress a single Conv2d or Linear layer using SVD.
    
    Args:
        module: nn.Conv2d or nn.Linear module
        energy_threshold: Energy preservation threshold
        max_rank: Maximum rank
    
    Returns:
        Compressed module (SVDConv2d or SVDLinear)
    """
    if isinstance(module, nn.Conv2d):
        weight = module.weight.data
        bias = module.bias.data if module.bias is not None else None
        
        # Decompose weights
        weight1, weight2, bias2, rank = decompose_conv2d_weights(
            weight, bias, energy_threshold, max_rank
        )
        
        # Create SVD layer
        svd_layer = SVDConv2d(
            module.in_channels,
            module.out_channels,
            module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            bias=(bias is not None),
            rank=rank
        )
        
        # Copy weights
        svd_layer.conv1.weight.data = weight1
        svd_layer.conv2.weight.data = weight2
        if bias2 is not None:
            svd_layer.conv2.bias.data = bias2
        
        return svd_layer, rank
    
    elif isinstance(module, nn.Linear):
        weight = module.weight.data
        bias = module.bias.data if module.bias is not None else None
        
        # Decompose weights
        weight1, weight2, bias2, rank = decompose_linear_weights(
            weight, bias, energy_threshold, max_rank
        )
        
        # Create SVD layer
        svd_layer = SVDLinear(
            module.in_features,
            module.out_features,
            bias=(bias is not None),
            rank=rank
        )
        
        # Copy weights
        svd_layer.linear1.weight.data = weight1
        svd_layer.linear2.weight.data = weight2
        if bias2 is not None:
            svd_layer.linear2.bias.data = bias2
        
        return svd_layer, rank
    
    else:
        raise ValueError(f"Unsupported layer type: {type(module)}")


def compress_model(model, energy_threshold=0.95, max_rank=None, 
                   min_channels=16, min_features=32, verbose=True):
    """
    Compress all suitable layers in a model using SVD.
    
    Args:
        model: PyTorch model
        energy_threshold: Energy preservation threshold (0-1)
        max_rank: Maximum rank for any layer
        min_channels: Minimum channels for Conv2d compression
        min_features: Minimum features for Linear compression
        verbose: Print compression details
    
    Returns:
        Compressed model, compression statistics
    """
    compressed_model = copy.deepcopy(model)
    
    stats = {
        'layers_compressed': 0,
        'original_params': 0,
        'compressed_params': 0,
        'compression_details': []
    }
    
    # Count original parameters
    stats['original_params'] = sum(p.numel() for p in model.parameters())
    
    def compress_module(module, name=''):
        """Recursively compress modules."""
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            
            # Check if layer should be compressed
            should_compress = False
            
            if isinstance(child, nn.Conv2d):
                if child.out_channels >= min_channels and child.in_channels >= min_channels:
                    should_compress = True
            
            elif isinstance(child, nn.Linear):
                if child.in_features >= min_features and child.out_features >= min_features:
                    should_compress = True
            
            if should_compress:
                try:
                    # Calculate original parameters
                    orig_params = sum(p.numel() for p in child.parameters())
                    
                    # Compress layer
                    compressed_layer, rank = compress_layer(
                        child, energy_threshold, max_rank
                    )
                    
                    # Calculate compressed parameters
                    comp_params = sum(p.numel() for p in compressed_layer.parameters())
                    
                    # Replace module
                    setattr(module, child_name, compressed_layer)
                    
                    # Update stats
                    stats['layers_compressed'] += 1
                    compression_ratio = 1 - (comp_params / orig_params)
                    
                    detail = {
                        'name': full_name,
                        'type': child.__class__.__name__,
                        'original_params': orig_params,
                        'compressed_params': comp_params,
                        'rank': rank,
                        'compression_ratio': compression_ratio
                    }
                    stats['compression_details'].append(detail)
                    
                    if verbose:
                        print(f"✓ Compressed {full_name}")
                        print(f"  {child.__class__.__name__}: {orig_params:,} → {comp_params:,} params "
                              f"(rank={rank}, compression={compression_ratio*100:.1f}%)")
                
                except Exception as e:
                    if verbose:
                        print(f"✗ Failed to compress {full_name}: {e}")
            
            # Recurse into children
            compress_module(child, full_name)
    
    # Compress all layers
    if verbose:
        print("="*70)
        print("Compressing Model with SVD")
        print("="*70)
        print(f"Energy threshold: {energy_threshold*100:.1f}%")
        if max_rank:
            print(f"Max rank: {max_rank}")
        print()
    
    compress_module(compressed_model)
    
    # Calculate final statistics
    stats['compressed_params'] = sum(p.numel() for p in compressed_model.parameters())
    stats['total_compression_ratio'] = 1 - (stats['compressed_params'] / stats['original_params'])
    
    if verbose:
        print("\n" + "="*70)
        print("Compression Summary")
        print("="*70)
        print(f"Layers compressed: {stats['layers_compressed']}")
        print(f"Original parameters: {stats['original_params']:,}")
        print(f"Compressed parameters: {stats['compressed_params']:,}")
        print(f"Total compression: {stats['total_compression_ratio']*100:.2f}%")
        print(f"Model size reduction: {stats['original_params']*4/(1024**2):.2f} MB → "
              f"{stats['compressed_params']*4/(1024**2):.2f} MB")
    
    return compressed_model, stats


def save_compressed_model(yolo_model, compressed_pytorch_model, output_path, metadata=None):
    """
    Save compressed model in YOLO format.
    
    Args:
        yolo_model: Original YOLO model object
        compressed_pytorch_model: Compressed PyTorch model
        output_path: Path to save compressed model
        metadata: Optional metadata dict
    """
    # Replace model in YOLO object
    yolo_model.model = compressed_pytorch_model
    
    # Save
    torch.save({
        'model': compressed_pytorch_model.state_dict(),
        'metadata': metadata or {},
    }, output_path)
    
    print(f"\n💾 Compressed model saved to: {output_path}")


def main():
    """Main compression workflow."""
    import sys
    
    # Default paths
    model_path = 'runs/detect/chess_piece_detection/weights/best.pt'
    output_path = 'runs/detect/chess_piece_detection/weights/best_compressed.pt'
    
    # Parse arguments
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    
    energy_threshold = 0.95  # Keep 95% of energy
    
    print("="*70)
    print("SVD-based Model Compression")
    print("="*70)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found: {model_path}")
        print("\nUsage:")
        print("  python compress_model_svd.py [model_path] [output_path]")
        return
    
    # Load model
    print(f"\n📂 Loading model: {model_path}")
    yolo_model = YOLO(model_path)
    model = yolo_model.model
    
    # Compress model
    compressed_model, stats = compress_model(
        model, 
        energy_threshold=energy_threshold,
        max_rank=None,
        verbose=True
    )
    
    # Save compressed model
    metadata = {
        'original_model': model_path,
        'energy_threshold': energy_threshold,
        'compression_stats': stats
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_compressed_model(yolo_model, compressed_model, output_path, metadata)
    
    print("\n✅ Compression complete!")
    print(f"\n💡 Next steps:")
    print(f"   1. Fine-tune the compressed model:")
    print(f"      python train_chess_model.py --weights {output_path}")
    print(f"   2. Compare performance:")
    print(f"      python compare_models.py {model_path} {output_path}")


if __name__ == '__main__':
    main()

