"""Operator-predicting network in three dimensions: a convolutional network reads the fine-scale log-stiffness map
of a periodic cube and returns a symmetric positive definite 6x6 stiffness per node of the coefficient grid (twice
as fine as the solution grid for quad = 2; the solution grid itself for quad = 1).  Same design as op/model.py:
C = L exp(A) L^T around the point-sampled isotropic stiffness, zero-initialised head, unit density.
"""
import math
import torch
from torch import nn
from . import spectral as S

IDX = [(i, j) for i in range(6) for j in range(i, 6)]          # 21 independent entries of a symmetric 6x6 matrix


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv3d(c, c, 3, padding=1, padding_mode="circular"); self.b = nn.Conv3d(c, c, 3, padding=1, padding_mode="circular")
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(torch.nn.functional.gelu(self.n2(self.a(torch.nn.functional.gelu(self.n1(x))))))


class CoeffNet3(nn.Module):
    def __init__(self, factor=4, quad=2, stem=16, width=48, depth=4, limit=2.0, anisotropic=True, cgrid=0):
        super().__init__()
        self.quad = quad; self.cgrid = cgrid; self.factor = factor // quad           # ratio of the fine map to the coefficient grid
        n_down = int(round(math.log2(self.factor)))
        assert 2 ** n_down == self.factor
        w = [stem] + [min(width, stem * 2 ** (i + 1)) for i in range(n_down)]; w[-1] = width
        layers = [nn.Conv3d(2, w[0], 3, padding=1, padding_mode="circular")]
        for i in range(n_down):                                  # output node j sits on input node 2j
            layers += [nn.GELU(), nn.Conv3d(w[i], w[i + 1], 3, stride=2, padding=1, padding_mode="circular")]
        layers += [Block(width) for _ in range(depth)]
        self.net = nn.Sequential(*layers)
        self.head = nn.Conv3d(width, 21, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.limit, self.anisotropic = limit, anisotropic

    def baseline(self, s):
        if self.cgrid:                                           # coefficient grid of any size: low-passed log stiffness
            return S.iso(*S.lame(torch.exp(S.lowpass(s, self.cgrid))))
        f = self.factor
        return S.iso(*S.lame(torch.exp(s[..., ::f, ::f, ::f])))

    def forward(self, s):
        """s [B,1,nf,nf,nf] log Young modulus -> stiffness [B,6,6,m,m,m] on the coefficient grid (wrapped in S.Quad if quad > 1)"""
        scale = s.flatten(1).abs().amax(dim=1).clamp_min(1e-6).view(-1, 1, 1, 1, 1)
        h = self.head(self.net(torch.cat([s / scale, scale.expand_as(s)], 1)))
        if self.cgrid:                                           # raw output resampled to the coefficient grid
            h = S.lowpass(h, self.cgrid) if self.cgrid < h.shape[-1] else S.upsample(h, self.cgrid)
        h = self.limit * torch.tanh(h / self.limit)
        if not self.anisotropic:                                 # ablation: two scalars rescale the isotropic stiffness
            f = self.factor; lam, mu = S.lame(torch.exp(s[..., ::f, ::f, ::f]))
            C = S.iso(lam * torch.exp(h[:, 0:1]), mu * torch.exp(h[:, 1:2]))
        else:
            A = torch.zeros(h.shape[0], *h.shape[2:], 6, 6, device=h.device, dtype=h.dtype)
            for c, (i, j) in enumerate(IDX):
                A[..., i, j] = h[:, c]; A[..., j, i] = h[:, c]
            L = torch.linalg.cholesky(self.baseline(s).permute(0, 3, 4, 5, 1, 2))
            C = (L @ torch.linalg.matrix_exp(A) @ L.transpose(-1, -2)).permute(0, 4, 5, 1, 2, 3)
        return S.Quad(C) if self.quad > 1 else C
