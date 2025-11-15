#!/usr/bin/env python3
"""
YOLO Model Architecture Inspector

This script loads a YOLO11 model and prints detailed architecture information,
including layer types, parameters, and shapes.
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
import numpy as np


def count_parameters(model):
    """Count total and trainable parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def get_layer_info(module, name=""):
    """Extract detailed information about a layer."""
    info = {
        'name': name,
        'type': module.__class__.__name__,
        'params': sum(p.numel() for p in module.parameters()),
        'trainable_params': sum(p.numel() for p in module.parameters() if p.requires_grad),
    }
    
    # Add specific layer information
    if isinstance(module, nn.Conv2d):
        info.update({
            'in_channels': module.in_channels,
            'out_channels': module.out_channels,
            'kernel_size': module.kernel_size,
            'stride': module.stride,
            'padding': module.padding,
            'weight_shape': tuple(module.weight.shape) if hasattr(module, 'weight') else None,
        })
    elif isinstance(module, nn.Linear):
        info.update({
            'in_features': module.in_features,
            'out_features': module.out_features,
            'weight_shape': tuple(module.weight.shape) if hasattr(module, 'weight') else None,
        })
    elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
        info.update({
            'num_features': module.num_features,
        })
    
    return info


def print_layer_info(info, indent=0):
    """Pretty print layer information."""
    indent_str = "  " * indent
    print(f"{indent_str}├─ {info['name']} ({info['type']})")
    print(f"{indent_str}│  └─ Parameters: {info['params']:,} ({info['trainable_params']:,} trainable)")
    
    if 'weight_shape' in info and info['weight_shape']:
        print(f"{indent_str}│  └─ Weight shape: {info['weight_shape']}")
    
    if 'in_channels' in info:
        print(f"{indent_str}│  └─ {info['in_channels']} → {info['out_channels']} channels, "
              f"kernel={info['kernel_size']}, stride={info['stride']}")
    
    if 'in_features' in info:
        print(f"{indent_str}│  └─ {info['in_features']} → {info['out_features']} features")


def analyze_model_layers(model, parent_name="", max_depth=None, current_depth=0):
    """Recursively analyze model layers."""
    layers_info = []
    
    for name, module in model.named_children():
        full_name = f"{parent_name}.{name}" if parent_name else name
        info = get_layer_info(module, full_name)
        layers_info.append(info)
        
        # Print current layer
        if max_depth is None or current_depth < max_depth:
            print_layer_info(info, indent=current_depth)
        
        # Recursively process children
        if list(module.children()) and (max_depth is None or current_depth < max_depth - 1):
            child_layers = analyze_model_layers(
                module, 
                full_name, 
                max_depth, 
                current_depth + 1
            )
            layers_info.extend(child_layers)
    
    return layers_info


def find_compressible_layers(model):
    """Find Conv2d and Linear layers suitable for SVD compression."""
    compressible = []
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            params = sum(p.numel() for p in module.parameters())
            
            if isinstance(module, nn.Conv2d):
                # Only compress layers with enough channels
                if module.out_channels >= 16 and module.in_channels >= 16:
                    compressible.append({
                        'name': name,
                        'type': 'Conv2d',
                        'module': module,
                        'params': params,
                        'shape': tuple(module.weight.shape),
                        'in_channels': module.in_channels,
                        'out_channels': module.out_channels,
                        'kernel_size': module.kernel_size,
                    })
            
            elif isinstance(module, nn.Linear):
                # Only compress large linear layers
                if module.in_features >= 32 and module.out_features >= 32:
                    compressible.append({
                        'name': name,
                        'type': 'Linear',
                        'module': module,
                        'params': params,
                        'shape': tuple(module.weight.shape),
                        'in_features': module.in_features,
                        'out_features': module.out_features,
                    })
    
    return compressible


def analyze_weight_distribution(model, layer_name=None):
    """Analyze weight distribution and singular values."""
    print("\n" + "="*70)
    print("Weight Distribution Analysis")
    print("="*70)
    
    for name, module in model.named_modules():
        if layer_name and layer_name not in name:
            continue
        
        if isinstance(module, (nn.Conv2d, nn.Linear)) and hasattr(module, 'weight'):
            weight = module.weight.data.cpu().numpy()
            
            print(f"\n📊 Layer: {name}")
            print(f"   Type: {module.__class__.__name__}")
            print(f"   Shape: {weight.shape}")
            print(f"   Parameters: {weight.size:,}")
            
            # Flatten for Conv2d
            if isinstance(module, nn.Conv2d):
                # Reshape: [out_channels, in_channels, kh, kw] -> [out_channels, in_channels*kh*kw]
                original_shape = weight.shape
                weight_2d = weight.reshape(original_shape[0], -1)
            else:
                weight_2d = weight
            
            # Compute SVD
            try:
                U, S, Vt = np.linalg.svd(weight_2d, full_matrices=False)
                
                print(f"   Singular values: {len(S)}")
                print(f"   Max singular value: {S[0]:.4f}")
                print(f"   Min singular value: {S[-1]:.4f}")
                print(f"   Condition number: {S[0]/S[-1]:.2e}")
                
                # Energy concentration
                total_energy = np.sum(S**2)
                cumsum_energy = np.cumsum(S**2)
                
                for threshold in [0.9, 0.95, 0.99]:
                    rank = np.searchsorted(cumsum_energy, threshold * total_energy) + 1
                    compression = 1 - (rank / len(S))
                    print(f"   Rank for {threshold*100:.0f}% energy: {rank}/{len(S)} "
                          f"(compression: {compression*100:.1f}%)")
                
            except Exception as e:
                print(f"   ⚠️ SVD failed: {e}")


def print_model_summary(model_path):
    """Print comprehensive model summary."""
    print("="*70)
    print("YOLO11 Model Architecture Inspector")
    print("="*70)
    
    # Load model
    print(f"\n📂 Loading model: {model_path}")
    yolo_model = YOLO(model_path)
    model = yolo_model.model
    
    # Basic information
    print(f"\n📊 Model Information:")
    total_params, trainable_params = count_parameters(model)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Model size: {total_params * 4 / (1024**2):.2f} MB (float32)")
    
    # Model structure
    print(f"\n🏗️  Model Structure:")
    print(model)
    
    # Detailed layer analysis
    print(f"\n🔍 Detailed Layer Analysis:")
    print("="*70)
    layers = analyze_model_layers(model, max_depth=3)
    
    # Find compressible layers
    print(f"\n💾 Compressible Layers (suitable for SVD):")
    print("="*70)
    compressible = find_compressible_layers(model)
    
    total_compressible_params = 0
    for i, layer in enumerate(compressible, 1):
        print(f"\n{i}. {layer['name']}")
        print(f"   Type: {layer['type']}")
        print(f"   Shape: {layer['shape']}")
        print(f"   Parameters: {layer['params']:,}")
        total_compressible_params += layer['params']
    
    print(f"\n📈 Compression Potential:")
    print(f"   Compressible layers: {len(compressible)}")
    print(f"   Compressible parameters: {total_compressible_params:,}")
    print(f"   Compression ratio: {total_compressible_params/total_params*100:.1f}% of total")
    
    # Analyze weight distributions for top layers
    print("\n" + "="*70)
    print("Analyzing Top 5 Largest Compressible Layers")
    print("="*70)
    
    # Sort by parameter count
    compressible_sorted = sorted(compressible, key=lambda x: x['params'], reverse=True)[:5]
    for layer in compressible_sorted:
        analyze_weight_distribution(model, layer['name'])
    
    return model, compressible


def save_architecture_to_file(model_path, output_file='model_architecture.txt'):
    """Save architecture analysis to a file."""
    import sys
    from io import StringIO
    
    # Redirect stdout
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    
    try:
        print_model_summary(model_path)
        output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout
    
    # Save to file
    with open(output_file, 'w') as f:
        f.write(output)
    
    print(f"✅ Architecture saved to: {output_file}")
    
    # Also print to console
    print(output)


def main():
    """Main function."""
    import sys
    import os
    
    # Default model path
    default_paths = [
        'runs/detect/chess_piece_detection/weights/best.pt',
        'runs/detect/chess_piece_detection/weights/last.pt',
        'yolo11n.pt',
    ]
    
    model_path = None
    
    # Check command line arguments
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        # Try default paths
        for path in default_paths:
            if os.path.exists(path):
                model_path = path
                break
    
    if model_path is None or not os.path.exists(model_path):
        print("❌ Model not found!")
        print("\nUsage:")
        print("  python inspect_model.py [model_path]")
        print("\nDefault search paths:")
        for path in default_paths:
            print(f"  - {path}")
        return
    
    # Analyze model
    print_model_summary(model_path)
    
    # Offer to save
    print("\n" + "="*70)
    response = input("Save analysis to file? (y/n): ")
    if response.lower() == 'y':
        output_file = input("Output filename [model_architecture.txt]: ").strip()
        if not output_file:
            output_file = 'model_architecture.txt'
        save_architecture_to_file(model_path, output_file)


if __name__ == '__main__':
    main()

