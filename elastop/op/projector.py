"""Periodic small-strain micromechanics in two dimensions for the cell problems of the classical rules: orthogonal
projectors onto compatible and self-equilibrated tensor fields (Fourier-Galerkin form of the scheme of Moulinec and
Suquet, with the rotated finite-difference stencil of Willot) and the isotropic plane-strain stress.

Symmetric tensors are stored in Mandel notation, t = (t_xx, t_yy, sqrt(2) t_xy), as [B, 3, N, N]; axis -2 is x.
For every non-zero frequency the symmetric tensors split orthogonally into compatible fields (dimension 2) and the
equilibrated direction n = eta (x) eta with eta normal to the modified wave vector, so P_eq = n n^T, P_c = I - n n^T.
"""
import math
import torch

SQ2 = math.sqrt(2.0)


def airy_direction(n_pix, device, dtype=torch.float64):
    """Return n(k) [3, N, N] (unit Mandel vector, equilibrated direction) and mask [N, N]."""
    a = 2.0 * math.pi * torch.fft.fftfreq(n_pix, d=1.0, device=device, dtype=dtype)
    ax, by = a.view(-1, 1), a.view(1, -1)
    qx = torch.sin(ax / 2) * torch.cos(by / 2)
    qy = torch.cos(ax / 2) * torch.sin(by / 2)
    q2 = qx * qx + qy * qy
    mask = q2 > 1e-14
    q2s = torch.where(mask, q2, torch.ones_like(q2))
    xx, yy, xy = qx * qx / q2s, qy * qy / q2s, qx * qy / q2s
    n = torch.stack([yy, xx, -SQ2 * xy], dim=0)  # eta (x) eta with eta = (-xi_y, xi_x)
    n = n * mask
    return n, mask


class Projector:
    """Orthogonal projectors onto compatible / self-equilibrated periodic tensor fields."""

    def __init__(self, n_pix, device, dtype=torch.float64):
        self.n, self.mask = airy_direction(n_pix, device, dtype)
        self.dtype = dtype

    def _split(self, t):
        th = torch.fft.fft2(t.to(self.dtype))
        return th, self.n * (self.n * th).sum(dim=1, keepdim=True)  # P_eq part on masked modes

    def compatible(self, t):
        """P_c t: zero-mean compatible fluctuation (range of the discrete sym-grad)."""
        th, eq = self._split(t)
        out = (th - eq) * self.mask
        return torch.fft.ifft2(out).real.to(t.dtype)

    def equilibrated(self, t):
        """P_eq t = t - P_c t: discretely divergence-free field (mean retained)."""
        th, eq = self._split(t)
        out = torch.where(self.mask, eq, th)
        return torch.fft.ifft2(out).real.to(t.dtype)


def stress(eps, lam, mu):
    tr = eps[:, 0:1] + eps[:, 1:2]
    out = 2 * mu * eps
    out = out + torch.cat([lam * tr, lam * tr, torch.zeros_like(tr)], dim=1)
    return out
