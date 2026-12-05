"""Fig. 3 / Tables I-II; matched-depth plain and residual ablations (VI-F)."""

import torch.nn.functional as F
from torch import cat, nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dim, residual=False):
        super().__init__()
        conv, bn = (
            (nn.Conv2d, nn.BatchNorm2d) if dim == 2 else (nn.Conv1d, nn.BatchNorm1d)
        )
        self.first = nn.Sequential(
            conv(in_ch, out_ch, 3, padding=1), bn(out_ch), nn.ReLU()
        )
        self.second = nn.Sequential(conv(out_ch, out_ch, 3, padding=1), bn(out_ch))
        self.residual = residual
        self.project = (
            conv(in_ch, out_ch, 1) if residual and in_ch != out_ch else nn.Identity()
        )

    def forward(self, x):
        y = self.second(self.first(x))
        return F.relu(y + self.project(x) if self.residual else y)


class AuthNet(nn.Module):
    """Linear 1x1 six-axis head: GASF can be negative even in the unit range.

    UNet alone concatenates encoder features. In ResNet-AE the additions
    are local to each block, never encoder-to-decoder shortcuts (R2.2).
    The raw-data control is the analogous 1-D implementation, an explicit
    reproduction choice since the paper does not give its layer table.
    """

    def __init__(self, architecture="unet", kind="gasf", width=32):
        super().__init__()
        if (
            architecture not in {"unet", "ae", "resnet-ae"}
            or kind not in {"raw", "gasf", "gadf"}
            or width < 1
        ):
            raise ValueError("unknown model/encoding or invalid base width")
        self.skips = architecture == "unet"
        self.dim = 1 if kind == "raw" else 2
        residual = architecture == "resnet-ae"
        conv, transpose, pool = (
            (nn.Conv2d, nn.ConvTranspose2d, nn.MaxPool2d)
            if self.dim == 2
            else (nn.Conv1d, nn.ConvTranspose1d, nn.MaxPool1d)
        )
        widths = [width * 2**i for i in range(5)]
        self.enc = nn.ModuleList(
            ConvBlock(a, b, self.dim, residual)
            for a, b in zip([6] + widths[:-1], widths)
        )
        self.pool = pool(2, 2)
        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        for a, b in zip(widths[:0:-1], widths[-2::-1]):
            self.ups.append(transpose(a, b, 2, stride=2))
            self.dec.append(
                ConvBlock(2 * b if self.skips else b, b, self.dim, residual)
            )
        self.head = conv(width, 6, 1)

    def forward(self, x):
        levels = []
        for i, block in enumerate(self.enc):
            x = block(self.pool(x) if i else x)
            levels.append(x)
        for up, block, lateral in zip(self.ups, self.dec, reversed(levels[:-1])):
            x = up(x)
            # Floor pooling can lose one cell (e.g. 25->12->24). Pad
            # right/bottom, never resize the reference or discard a time index.
            dw = lateral.shape[-1] - x.shape[-1]
            pad = (
                (0, dw)
                if self.dim == 1
                else (0, dw, 0, lateral.shape[-2] - x.shape[-2])
            )
            x = F.pad(x, pad)
            x = block(cat([lateral, x], 1) if self.skips else x)
        return self.head(x)
