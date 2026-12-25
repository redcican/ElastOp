"""Spectral kinematics on the stored 128 x 128 grid: compatible-strain projector and derived fields.

Stored state channels: (v_x, v_y, e_xx, e_yy, sqrt2 e_xy).  The strain of a periodic displacement field is a
symmetric gradient; `Compat` projects any three-channel field onto such fields (the counterpart of the Helmholtz
projection in PHASE: the constraint is preserved exactly by the governing equations and enforced by construction).
"""
import math
import torch

SQ2 = math.sqrt(2.0)


def wavenumbers(n, device, dtype=torch.float32):
    k = 2 * math.pi * torch.fft.fftfreq(n, d=1.0 / n, device=device).to(dtype)
    k[n // 2] = 0.0                                             # the unpaired Nyquist mode carries no derivative
    return k.view(-1, 1).expand(n, n), k.view(1, -1).expand(n, n)


def sym_grad(u):
    """displacement [B,2,N,N] -> strain [B,3,N,N] by spectral differentiation"""
    kx, ky = wavenumbers(u.shape[-1], u.device, u.dtype)
    U = torch.fft.fft2(u)
    dx, dy = torch.fft.ifft2(1j * kx * U).real, torch.fft.ifft2(1j * ky * U).real
    return torch.stack([dx[:, 0], dy[:, 1], (dx[:, 1] + dy[:, 0]) / SQ2], dim=1)


def curl(v):
    kx, ky = wavenumbers(v.shape[-1], v.device, v.dtype)
    V = torch.fft.fft2(v)
    return torch.fft.ifft2(1j * kx * V[:, 1] - 1j * ky * V[:, 0]).real.unsqueeze(1)


def divergence(v):
    kx, ky = wavenumbers(v.shape[-1], v.device, v.dtype)
    V = torch.fft.fft2(v)
    return torch.fft.ifft2(1j * kx * V[:, 0] + 1j * ky * V[:, 1]).real.unsqueeze(1)


class Compat(torch.nn.Module):
    """Orthogonal projector onto zero-mean compatible strain fields, one 3 x 3 matrix per wavenumber."""

    def __init__(self, n):
        super().__init__()
        kx, ky = wavenumbers(n, "cpu", torch.float64)
        G = torch.zeros(n, n, 3, 2, dtype=torch.float64)       # strain = i G u
        G[..., 0, 0], G[..., 1, 1], G[..., 2, 0], G[..., 2, 1] = kx, ky, ky / SQ2, kx / SQ2
        A = G.transpose(-1, -2) @ G
        ok = (kx ** 2 + ky ** 2) > 0
        A[~ok] = torch.eye(2, dtype=torch.float64)
        P = G @ torch.linalg.inv(A) @ G.transpose(-1, -2)
        P[~ok] = 0.0
        self.register_buffer("P", P.float(), persistent=False)

    def forward(self, e):
        E = torch.fft.fft2(e.float())
        return torch.fft.ifft2(torch.einsum("xyij,bjxy->bixy", self.P.to(E.dtype), E)).real.to(e.dtype)


def moduli(medium, kappa, nu=0.3):
    """medium [B,1,N,N] in [-1, 1] (log stiffness over half the log contrast), kappa [B] -> lam, mu"""
    E = torch.exp(0.5 * torch.log(kappa.view(-1, 1, 1, 1)) * medium)
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def stress(e, lam, mu):
    tr = e[:, 0:1] + e[:, 1:2]
    return torch.cat([lam * tr + 2 * mu * e[:, 0:1], lam * tr + 2 * mu * e[:, 1:2], 2 * mu * e[:, 2:3]], dim=1)


class Displacement(torch.nn.Module):
    """Zero-mean periodic displacement of a compatible strain field (least-squares inverse of the symmetric gradient)."""

    def __init__(self, n):
        super().__init__()
        kx, ky = wavenumbers(n, "cpu", torch.float64)
        G = torch.zeros(n, n, 3, 2, dtype=torch.float64)
        G[..., 0, 0], G[..., 1, 1], G[..., 2, 0], G[..., 2, 1] = kx, ky, ky / SQ2, kx / SQ2
        A = G.transpose(-1, -2) @ G
        ok = (kx ** 2 + ky ** 2) > 0
        A[~ok] = torch.eye(2, dtype=torch.float64)
        Q = torch.linalg.inv(A) @ G.transpose(-1, -2)
        Q[~ok] = 0.0
        self.register_buffer("Q", Q, persistent=False)

    def forward(self, e):
        E = torch.fft.fft2(e.double())
        return torch.fft.ifft2(-1j * torch.einsum("xyij,bjxy->bixy", self.Q.to(E.dtype), E)).real.to(e.dtype)
