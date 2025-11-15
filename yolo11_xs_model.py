"""
YOLO11-XS: Extra Small YOLO Model

A lightweight, custom YOLO11-inspired architecture for chess piece detection.
This model is designed to be small and efficient while maintaining good accuracy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Basic Building Blocks
# ============================================================

class Conv(nn.Module):
    """Conv → BN → SiLU"""
    def __init__(self, c_in, c_out, k=3, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck with residual"""
    def __init__(self, c, c_hidden):
        super().__init__()
        self.cv1 = Conv(c, c_hidden, k=1, s=1)
        self.cv2 = Conv(c_hidden, c, k=3, s=1)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


# ============================================================
# C3k: multi-branch CSP-like block
# ============================================================
class C3k(nn.Module):
    """Two-branch + 1 bottleneck branch + fusion"""
    def __init__(self, c_in, c_out, c_mid):
        super().__init__()
        self.cv1 = Conv(c_in, c_mid, k=1)
        self.cv2 = Conv(c_in, c_mid, k=1)
        self.cv3 = Conv(c_mid * 2, c_out, k=1)
        self.m = Bottleneck(c_mid, c_mid)   # depth pruned: 1 bottleneck

    def forward(self, x):
        y1 = self.m(self.cv1(x))
        y2 = self.cv2(x)
        return self.cv3(torch.cat([y1, y2], dim=1))


# ============================================================
# C3k2: 1x1 split → inner block → concat → 1x1 fuse
# ============================================================
class C3k2(nn.Module):
    def __init__(self, c_in, c_out, c_mid, use_c3k=False):
        super().__init__()
        self.cv1 = Conv(c_in, c_mid, k=1)
        self.cv2 = Conv(c_mid + c_in, c_out, k=1)
        self.use_c3k = use_c3k

        if use_c3k:
            self.inner = C3k(c_mid, c_mid, c_mid // 2)
        else:
            # simple bottleneck variant
            self.inner = Bottleneck(c_mid, c_mid // 2)

    def forward(self, x):
        y = self.inner(self.cv1(x))
        return self.cv2(torch.cat([y, x], dim=1))


# ============================================================
# SPPF (YOLOv5/8 style)
# ============================================================
class SPPF(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.cv1 = Conv(c_in, c_out // 2, k=1)
        self.cv2 = Conv(c_out * 2, c_out, k=1)
        self.m = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


# ============================================================
# PSA Attention (lightweight)
# ============================================================
class PSA(nn.Module):
    """
    Very simplified YOLO11 PSA block:
    qkv 1x1 conv → attention → proj 1x1 conv
    + local depthwise positional conv
    + FFN
    """
    def __init__(self, c):
        super().__init__()
        self.qkv = Conv(c, c * 2, 1)  # Q+K+V compressed
        self.pe = Conv(c, c, 3, p=1, g=c)  # depthwise positional encoding
        self.proj = Conv(c, c, 1)

        # FFN
        self.ffn = nn.Sequential(
            Conv(c, c * 2, 1),
            Conv(c * 2, c, 1)
        )

    def forward(self, x):
        qkv = self.qkv(x)
        B, C2, H, W = qkv.shape
        Q, K = torch.chunk(qkv, 2, dim=1)

        # flatten spatial
        Qf = Q.flatten(2).transpose(1, 2)  # B x HW x C
        Kf = K.flatten(2)                  # B x C x HW

        att = torch.softmax(Qf @ Kf / (Qf.shape[-1] ** 0.5), dim=-1)  # B x HW x HW
        V = x.flatten(2).transpose(1, 2)                             # B x HW x C

        out = (att @ V).transpose(1, 2).view(B, -1, H, W)
        out = out + self.pe(x)
        out = self.proj(out)
        return out + self.ffn(out)


class C2PSA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1 = Conv(c, c, 1)
        self.attn = PSA(c)
        self.cv2 = Conv(c, c, 1)

    def forward(self, x):
        y = self.attn(self.cv1(x))
        return self.cv2(y)


# ============================================================
# Detect head (simplified, anchor-free + DFL)
# ============================================================
class Detect(nn.Module):
    def __init__(self, channels, num_classes=1, dfl_size=16):
        super().__init__()
        self.num_classes = num_classes
        self.dfl_size = dfl_size
        self.num_outputs = num_classes + 4 * dfl_size

        self.pred_layers = nn.ModuleList()
        for c in channels:
            self.pred_layers.append(
                nn.Conv2d(c, self.num_outputs, kernel_size=1)
            )

    def forward(self, feats):
        outputs = []
        for f, layer in zip(feats, self.pred_layers):
            outputs.append(layer(f))
        return outputs  # raw predictions per scale


# ============================================================
# Full Model
# ============================================================
class YOLO11_XS(nn.Module):
    def __init__(self, num_classes=1, alpha=0.5, img_size=512):
        super().__init__()
        
        self.num_classes = num_classes
        self.img_size = img_size

        # Base channels
        base = [16, 32, 64, 128, 256]
        C = [max(8, int(x * alpha)) for x in base]
        self.channels = C

        # Backbone -------------------------------------------------------------
        self.stem1 = Conv(3, C[0], 3, 2)
        self.stem2 = Conv(C[0], C[1], 3, 2)

        self.stage1 = C3k2(C[1], C[1], C[1]//2)
        self.down2  = Conv(C[1], C[2], 3, 2)

        self.stage2 = C3k2(C[2], C[2], C[2]//2)
        self.down3  = Conv(C[2], C[3], 3, 2)

        self.stage3 = C3k2(C[3], C[3], C[3]//2, use_c3k=True)
        self.down4  = Conv(C[3], C[4], 3, 2)

        self.stage4 = C3k2(C[4], C[4], C[4]//2, use_c3k=True)

        self.sppf = SPPF(C[4], C[4])
        self.c2psa = C2PSA(C[4])

        # Neck ---------------------------------------------------------------
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c3n1 = C3k2(C[3] + C[4], C[3], C[3]//2)

        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c3n2 = C3k2(C[2] + C[3], C[2], C[2]//2)

        self.downn1 = Conv(C[2], C[2], 3, 2)
        self.c3n3 = C3k2(C[2] + C[3], C[3], C[3]//2)

        self.downn2 = Conv(C[3], C[3], 3, 2)
        self.c3n4 = C3k2(C[3] + C[4], C[4], C[4]//2, use_c3k=True)

        # Head ---------------------------------------------------------------
        self.detect = Detect(
            channels=[C[2], C[3], C[4]],
            num_classes=num_classes,
            dfl_size=16
        )
        
        # Store stride information for each detection scale
        self.strides = [8, 16, 32]  # Corresponding to scales at 1/8, 1/16, 1/32

    def forward(self, x):
        # Backbone -------------------------
        x1 = self.stem1(x)      # 1/2
        x2 = self.stem2(x1)     # 1/4
        s1 = self.stage1(x2)    # 1/4

        x3 = self.down2(s1)     # 1/8
        s2 = self.stage2(x3)    # 1/8

        x4 = self.down3(s2)     # 1/16
        s3 = self.stage3(x4)    # 1/16

        x5 = self.down4(s3)     # 1/32
        s4 = self.stage4(x5)    # 1/32

        top = self.c2psa(self.sppf(s4))

        # Neck -----------------------------
        n1 = self.up1(top)
        n1 = self.c3n1(torch.cat([n1, s3], 1))  # 1/16

        n2 = self.up2(n1)
        n2 = self.c3n2(torch.cat([n2, s2], 1))  # 1/8

        d1 = self.downn1(n2)
        n3 = self.c3n3(torch.cat([d1, n1], 1))  # 1/16

        d2 = self.downn2(n3)
        n4 = self.c3n4(torch.cat([d2, top], 1)) # 1/32

        # Head: outputs for 3 scales
        return self.detect([n2, n3, n4])
    
    def get_model_info(self):
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),
            'num_classes': self.num_classes,
            'img_size': self.img_size,
            'channels': self.channels
        }


# ============================================================
# Model Factory
# ============================================================
def create_yolo11_xs(num_classes=12, alpha=0.5, img_size=512):
    """
    Create YOLO11-XS model for chess piece detection.
    
    Args:
        num_classes: Number of object classes (12 for chess pieces)
        alpha: Width multiplier for channels
        img_size: Input image size
    
    Returns:
        YOLO11_XS model
    """
    model = YOLO11_XS(num_classes=num_classes, alpha=alpha, img_size=img_size)
    return model


# ============================================================
# Sanity Check
# ============================================================
if __name__ == "__main__":
    print("="*70)
    print("YOLO11-XS Model Test")
    print("="*70)
    
    # Test different configurations
    for num_classes, alpha in [(12, 0.5), (12, 0.75), (12, 1.0)]:
        print(f"\nTesting: num_classes={num_classes}, alpha={alpha}")
        model = create_yolo11_xs(num_classes=num_classes, alpha=alpha, img_size=512)
        
        # Get model info
        info = model.get_model_info()
        print(f"  Parameters: {info['total_params']:,}")
        print(f"  Model size: {info['model_size_mb']:.2f} MB")
        
        # Test forward pass
        x = torch.randn(2, 3, 512, 512)
        outputs = model(x)
        print(f"  Output shapes:")
        for i, o in enumerate(outputs):
            print(f"    Scale {i+1} (stride {model.strides[i]}): {o.shape}")
    
    print("\n" + "="*70)
    print("✅ Model test complete!")

