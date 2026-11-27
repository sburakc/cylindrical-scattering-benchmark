"""Fourier neural operator (FNO) of the earlier test G1b and its loss, used by train_fno_ygeo.py and cpu_timing.py.

FNO: 1x1 lifting convolution, `layers` spectral layers (`mode` x `mode` Fourier modes in each of the two retained corners of the
rfft2 spectrum) each added to a 1x1 convolution, GELU between layers, zero padding `padding` on the high-index side, projection
1x1 (width -> 128) + GELU + 1x1 (128 -> cout). Weights in complex64 (torch.cfloat), scale 1/c^2.
Loss: masked relative L2 error, one value per sample.
"""
import torch, torch.nn as nn, torch.nn.functional as F


class Spectral(nn.Module):
    def __init__(self, c, m):
        super().__init__()
        self.m = m
        scale = 1.0 / (c * c)
        self.w1 = nn.Parameter(scale * torch.randn(c, c, m, m, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(c, c, m, m, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        m = self.m
        xf = torch.fft.rfft2(x)
        upper = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m, :m], self.w1)
        lower = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m:, :m], self.w2)
        medium = torch.zeros(B, C, H - 2 * m, m, dtype=torch.cfloat, device=x.device)
        left = torch.cat([upper, medium, lower], dim=2)
        right = torch.zeros(B, C, H, W // 2 + 1 - m, dtype=torch.cfloat, device=x.device)
        return torch.fft.irfft2(torch.cat([left, right], dim=3), s=(H, W))


class FNO(nn.Module):
    def __init__(self, cin=5, cout=2, width=32, mode=32, layers=4, padding=16):
        super().__init__()
        self.padding = padding
        self.lift = nn.Conv2d(cin, width, 1)
        self.spectral = nn.ModuleList([Spectral(width, mode) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.c1 = nn.Conv2d(width, 128, 1); self.c2 = nn.Conv2d(128, cout, 1)

    def forward(self, x):
        x = self.lift(x)
        x = F.pad(x, (0, self.padding, 0, self.padding))
        for i, (sp, loc) in enumerate(zip(self.spectral, self.local)):
            x = sp(x) + loc(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)
        x = x[..., :-self.padding, :-self.padding]
        return self.c2(F.gelu(self.c1(x)))


def relative_l2(yh, y, m):
    """Masked relative L2 error (one value per sample)."""
    num = (((yh - y) ** 2) * m).sum(dim=(1, 2, 3)).sqrt()
    den = ((y ** 2) * m).sum(dim=(1, 2, 3)).sqrt()
    return num / den
