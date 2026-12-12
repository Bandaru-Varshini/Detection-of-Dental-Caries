# model.py — MobileNetV2 from scratch (no pretrained weights)
#
# Reference: Sandler et al., "MobileNetV2: Inverted Residuals and
#            Linear Bottlenecks", CVPR 2018.

import math
import torch
import torch.nn as nn


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _make_divisible(v: float, divisor: int = 8, min_value: int = None) -> int:
    """Round `v` up to the nearest multiple of `divisor`."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def conv_bn_relu6(
    in_c: int, out_c: int, kernel: int = 3,
    stride: int = 1, padding: int = 1, groups: int = 1
) -> nn.Sequential:
    """Conv → BN → ReLU6 block."""
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel, stride=stride,
                  padding=padding, groups=groups, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU6(inplace=True),
    )


# ─── Inverted Residual (Bottleneck) Block ─────────────────────────────────────

class InvertedResidual(nn.Module):
    """
    Expand → Depthwise → Project  (with optional residual skip).

    Args:
        in_c    : input channels
        out_c   : output channels
        stride  : 1 or 2
        expand  : expansion factor t
    """

    def __init__(self, in_c: int, out_c: int, stride: int, expand: int):
        super().__init__()
        assert stride in (1, 2)
        self.use_skip = (stride == 1 and in_c == out_c)

        hidden = int(round(in_c * expand))
        layers = []

        # ── Expand phase (omitted when t == 1) ──
        if expand != 1:
            layers.append(conv_bn_relu6(in_c, hidden, kernel=1, padding=0))

        # ── Depthwise conv ──
        layers.append(
            conv_bn_relu6(hidden, hidden, stride=stride,
                          padding=1, groups=hidden)
        )

        # ── Project (linear bottleneck — NO activation) ──
        layers += [
            nn.Conv2d(hidden, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        ]

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_skip:
            return x + self.conv(x)
        return self.conv(x)


# ─── MobileNetV2 ──────────────────────────────────────────────────────────────

class MobileNetV2(nn.Module):
    """
    MobileNetV2 built entirely from scratch.

    Args:
        num_classes : output classes
        width_mult  : width multiplier α ∈ {0.35, 0.5, 0.75, 1.0, 1.3, 1.4}
        dropout     : dropout probability before the classifier head
    """

    # Table 2 from the paper:  t=expand, c=out_channels, n=repeats, s=stride
    _INVERTED_RESIDUAL_SETTING = [
        # t,  c,   n,  s
        [1,   16,  1,  1],
        [6,   24,  2,  2],
        [6,   32,  3,  2],
        [6,   64,  4,  2],
        [6,   96,  3,  1],
        [6,  160,  3,  2],
        [6,  320,  1,  1],
    ]

    def __init__(
        self,
        num_classes: int = 2,
        width_mult: float = 1.0,
        dropout: float = 0.2,
    ):
        super().__init__()

        input_c  = _make_divisible(32 * width_mult, 8)
        last_c   = _make_divisible(1280 * max(1.0, width_mult), 8)

        # ── Stem ──
        features: list[nn.Module] = [
            conv_bn_relu6(3, input_c, stride=2)
        ]

        # ── Inverted residual stack ──
        in_c = input_c
        for t, c, n, s in self._INVERTED_RESIDUAL_SETTING:
            out_c = _make_divisible(c * width_mult, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(in_c, out_c, stride, t))
                in_c = out_c

        # ── Head conv ──
        features.append(conv_bn_relu6(in_c, last_c, kernel=1, padding=0))
        self.features = nn.Sequential(*features)

        # ── Classifier ──
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(last_c, num_classes),
        )

        # ── Weight initialisation ──
        self._init_weights()

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x

    # ── Weight init ───────────────────────────────────────────────────────────

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    # ── Convenience ───────────────────────────────────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def feature_extractor(self) -> nn.Sequential:
        """Return only the convolutional backbone (useful for Grad-CAM)."""
        return self.features


# ─── Quick sanity check ───────────────────────────────────────────────────────

if __name__ == "__main__":
    model = MobileNetV2(num_classes=2, width_mult=1.0, dropout=0.2)
    dummy = torch.randn(4, 3, 224, 224)
    out   = model(dummy)
    print(f"Output shape : {out.shape}")          # → (4, 2)
    print(f"Parameters   : {model.count_parameters():,}")  # ≈ 3.4 M