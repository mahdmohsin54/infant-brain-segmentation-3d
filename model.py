"""
3D Attention U-Net for infant brain segmentation.

Key design choices:
- InstanceNorm3d: scanner/site-invariant normalization
- Attention gates: focus on ambiguous tissue boundaries
- Deep supervision: auxiliary losses at multiple decoder levels
- Residual connections within conv blocks for better gradient flow
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ConvBlock(nn.Module):
    """Two 3x3x3 convolutions with InstanceNorm + LeakyReLU + residual."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

        # Residual projection if channel mismatch
        self.residual = (
            nn.Conv3d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.residual(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.dropout(x)
        x = self.act(self.norm2(self.conv2(x)))
        return x + residual


class AttentionGate(nn.Module):
    """
    Additive attention gate (Schlemper et al., 2019).
    Learns to gate skip connections so the decoder focuses on relevant regions.
    """

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.W_gate = nn.Sequential(
            nn.Conv3d(gate_ch, inter_ch, 1, bias=False),
            nn.InstanceNorm3d(inter_ch, affine=True),
        )
        self.W_skip = nn.Sequential(
            nn.Conv3d(skip_ch, inter_ch, 1, bias=False),
            nn.InstanceNorm3d(inter_ch, affine=True),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(inter_ch, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g = self.W_gate(gate)
        s = self.W_skip(skip)

        # Upsample gate signal to match skip resolution if needed
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode="trilinear", align_corners=False)

        alpha = self.psi(self.relu(g + s))
        return skip * alpha


class EncoderBlock(nn.Module):
    """Encoder: ConvBlock → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch, dropout)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        features = self.conv(x)
        pooled = self.pool(features)
        return features, pooled


class DecoderBlock(nn.Module):
    """Decoder: Upsample → AttentionGate → Concat → ConvBlock."""

    def __init__(
        self, in_ch: int, skip_ch: int, out_ch: int,
        use_attention: bool = True, dropout: float = 0.0
    ):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(in_ch, in_ch, 2, stride=2, bias=False)
        self.use_attention = use_attention
        if use_attention:
            self.attention = AttentionGate(
                gate_ch=in_ch, skip_ch=skip_ch, inter_ch=skip_ch // 2
            )
        self.conv = ConvBlock(in_ch + skip_ch, out_ch, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)

        # Handle size mismatches from odd input dimensions
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)

        if self.use_attention:
            skip = self.attention(gate=x, skip=skip)

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionUNet3D(nn.Module):
    """
    3D Attention U-Net with deep supervision.

    Architecture:
        Encoder: in → 32 → 64 → 128 → 256
        Bottleneck: 256 → 512
        Decoder: 512 → 256 → 128 → 64 → 32
        Output: 32 → num_classes

    Deep supervision outputs at decoder levels 1-3 (upsampled to full res).
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 4,
        base_filters: int = 32,
        use_attention: bool = True,
        use_deep_supervision: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.use_deep_supervision = use_deep_supervision
        f = base_filters  # 32

        # ── Encoder ─────────────────────────────────────────────────
        self.enc1 = EncoderBlock(in_channels, f, dropout=0)         # → f
        self.enc2 = EncoderBlock(f, f * 2, dropout=0)               # → 2f
        self.enc3 = EncoderBlock(f * 2, f * 4, dropout=dropout)     # → 4f
        self.enc4 = EncoderBlock(f * 4, f * 8, dropout=dropout)     # → 8f

        # ── Bottleneck ──────────────────────────────────────────────
        self.bottleneck = ConvBlock(f * 8, f * 16, dropout=dropout)  # → 16f

        # ── Decoder ─────────────────────────────────────────────────
        self.dec4 = DecoderBlock(f * 16, f * 8, f * 8, use_attention, dropout)
        self.dec3 = DecoderBlock(f * 8, f * 4, f * 4, use_attention, dropout)
        self.dec2 = DecoderBlock(f * 4, f * 2, f * 2, use_attention, 0)
        self.dec1 = DecoderBlock(f * 2, f, f, use_attention, 0)

        # ── Output heads ────────────────────────────────────────────
        self.final_conv = nn.Conv3d(f, num_classes, 1)

        # Deep supervision heads
        if use_deep_supervision:
            self.ds3 = nn.Conv3d(f * 4, num_classes, 1)
            self.ds2 = nn.Conv3d(f * 2, num_classes, 1)
            self.ds1 = nn.Conv3d(f, num_classes, 1)  # same as final

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        # Encoder
        skip1, x = self.enc1(x)   # skip: (B, f, D, H, W)
        skip2, x = self.enc2(x)   # skip: (B, 2f, D/2, H/2, W/2)
        skip3, x = self.enc3(x)   # skip: (B, 4f, D/4, H/4, W/4)
        skip4, x = self.enc4(x)   # skip: (B, 8f, D/8, H/8, W/8)

        # Bottleneck
        x = self.bottleneck(x)     # (B, 16f, D/16, H/16, W/16)

        # Decoder
        d4 = self.dec4(x, skip4)    # (B, 8f, D/8, ...)
        d3 = self.dec3(d4, skip3)   # (B, 4f, D/4, ...)
        d2 = self.dec2(d3, skip2)   # (B, 2f, D/2, ...)
        d1 = self.dec1(d2, skip1)   # (B, f, D, ...)

        out = self.final_conv(d1)

        if self.training and self.use_deep_supervision:
            target_size = out.shape[2:]
            ds_out3 = F.interpolate(
                self.ds3(d3), size=target_size, mode="trilinear", align_corners=False
            )
            ds_out2 = F.interpolate(
                self.ds2(d2), size=target_size, mode="trilinear", align_corners=False
            )
            # Return list: [coarsest_aux, ..., finest_aux, main_output]
            return [ds_out3, ds_out2, out]
        else:
            return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check
    model = AttentionUNet3D(in_channels=2, num_classes=4)
    print(f"Parameters: {count_parameters(model):,}")

    x = torch.randn(1, 2, 64, 64, 64)
    model.train()
    outputs = model(x)
    if isinstance(outputs, list):
        print(f"Deep supervision outputs: {[o.shape for o in outputs]}")
    else:
        print(f"Output shape: {outputs.shape}")

    model.eval()
    with torch.no_grad():
        out = model(x)
        print(f"Inference output: {out.shape}")
