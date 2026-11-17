"""Custom CNN Model Architectures for LUMI Single-Frame Static Pattern Detection (`dl_models.py`).

Implements a 5-stage hierarchical Convolutional Neural Network (`StaticPatternCNN`) designed from
first principles for `640x360` PSE static spatial pattern recognition (`1.0 ~ 10.0 cpd`, `> 40%` area):

  - Stage 1 preserves full `640x360` resolution in its first `3x3` convolution so high spatial
    frequencies (`6 ~ 10 cpd`, ~2-3 px wavelength) are extracted prior to downsampling.
  - Stages 2-5 progressively expand the spatial receptive field (`180x320 -> 90x160 -> 45x80 ->
    23x40 -> 12x20`) to capture medium/coarse periods (`1 ~ 5 cpd`), radial/concentric curvature,
    and multi-cycle repetition (`>= 6` light-dark pairs).
  - Dual Global Pooling (`AdaptiveAvgPool2d(1)` + `AdaptiveMaxPool2d(1)`) summarizes both
    screen-wide pattern area coverage (`AvgPool`) and peak local periodicity response (`MaxPool`).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    """Standard `Conv2d -> BatchNorm2d -> ReLU` building block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StaticPatternCNN(nn.Module):
    """5-Stage Hierarchical Custom CNN for single-frame PSE static spatial pattern classification.

    Spatial tensor progression for `(B, C_in, 360, 640)` input:
      - Stage 1: `(B, C_in, 360, 640)` -> `(B,  32, 360, 640)` -> `(B,  32, 180, 320)`
      - Stage 2: `(B,  32, 180, 320)` -> `(B,  64, 180, 320)` -> `(B,  64,  90, 160)`
      - Stage 3: `(B,  64,  90, 160)` -> `(B, 128,  90, 160)` -> `(B, 128,  45,  80)`
      - Stage 4: `(B, 128,  45,  80)` -> `(B, 192,  45,  80)` -> `(B, 192,  23,  40)`
      - Stage 5: `(B, 192,  23,  40)` -> `(B, 256,  23,  40)` -> `(B, 256,  12,  20)`
      - Global Dual Pool (`Avg + Max`): `(B, 512)`
      - Classifier Head: `512 -> 128 -> 1` (raw logit)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        c1 = base_channels          # 32
        c2 = base_channels * 2      # 64
        c3 = base_channels * 4      # 128
        c4 = base_channels * 6      # 192
        c5 = base_channels * 8      # 256

        # Stage 1: Full-resolution fine grating stem + 2x downsample
        self.stage1 = nn.Sequential(
            ConvBNReLU(in_channels, c1, kernel_size=3, stride=1),
            ConvBNReLU(c1, c1, kernel_size=3, stride=2),
        )
        # Stage 2: Mid-high spatial frequency block
        self.stage2 = nn.Sequential(
            ConvBNReLU(c1, c2, kernel_size=3, stride=1),
            ConvBNReLU(c2, c2, kernel_size=3, stride=2),
        )
        # Stage 3: Medium spatial frequency & local orientation block
        self.stage3 = nn.Sequential(
            ConvBNReLU(c2, c3, kernel_size=3, stride=1),
            ConvBNReLU(c3, c3, kernel_size=3, stride=2),
        )
        # Stage 4: Multi-period envelope & curvature integration block
        self.stage4 = nn.Sequential(
            ConvBNReLU(c3, c4, kernel_size=3, stride=1),
            ConvBNReLU(c4, c4, kernel_size=3, stride=2),
        )
        # Stage 5: Global pattern coverage context block
        self.stage5 = nn.Sequential(
            ConvBNReLU(c4, c5, kernel_size=3, stride=1),
            ConvBNReLU(c5, c5, kernel_size=3, stride=2),
        )

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_max_pool = nn.AdaptiveMaxPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c5 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=max(0.0, dropout * 0.65)),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(B, 2*c5)` pooled global representation."""
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        feat_map = self.stage5(x)
        avg_f = self.global_avg_pool(feat_map).flatten(1)
        max_f = self.global_max_pool(feat_map).flatten(1)
        return torch.cat([avg_f, max_f], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(B,)` raw binary logits (`P(danger) = sigmoid(logit)`)."""
        feats = self.extract_features(x)
        return self.classifier(feats).squeeze(-1)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in `model`."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
