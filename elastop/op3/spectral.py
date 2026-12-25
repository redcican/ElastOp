"""Pseudo-spectral elastodynamics on a periodic cube (collocated grid, leapfrog in time), differentiable: the
three-dimensional counterpart of op/spectral.py, with the state kept in Fourier space (real transforms).

State: displacement u and velocity v, [B,3,n,n,n]; strain in Mandel form (e_xx, e_yy, e_zz, sqrt2 e_yz, sqrt2 e_xz,
sqrt2 e_xy).  Unit density.  The stiffness is either the two Lame fields (fine reference), a 6x6 matrix per node
(classical coarse rules), or `Quad(C)`: a 6x6 matrix per node of a grid p times finer than the solution grid, with
the strain interpolated to that grid and the product low-passed (unknowns and time step stay on the coarse grid).
"""
import math
import torch

SQ2 = math.sqrt(2.0)
D3 = (-3, -2, -1)
_k = {}


def waves(n, dtype, device):
    """i k per axis for real transforms of an n^3 field (Nyquist wavenumber set to zero)"""
    key = (n, dtype, str(device))
    if key not in _k:
        k = 2 * math.pi * torch.fft.fftfreq(n, d=1.0 / n, device=device).to(dtype); k[n // 2] = 0.0
        _k[key] = (1j * k.view(-1, 1, 1), 1j * k.view(1, -1, 1), 1j * k[:n // 2 + 1].view(1, 1, -1))
    return _k[key]


R = lambda q: torch.fft.rfftn(q, dim=D3)
iR = lambda Q, n: torch.fft.irfftn(Q, s=(n, n, n), dim=D3)


def strain_hat(U, n):
    x, y, z = waves(n, U.real.dtype, U.device)
    return torch.stack([x * U[:, 0], y * U[:, 1], z * U[:, 2], (y * U[:, 2] + z * U[:, 1]) / SQ2, (x * U[:, 2] + z * U[:, 0]) / SQ2, (x * U[:, 1] + y * U[:, 0]) / SQ2], 1)


def div_hat(S, n):
    x, y, z = waves(n, S.real.dtype, S.device)
    return torch.stack([x * S[:, 0] + (y * S[:, 5] + z * S[:, 4]) / SQ2, y * S[:, 1] + (x * S[:, 5] + z * S[:, 3]) / SQ2, z * S[:, 2] + (x * S[:, 4] + y * S[:, 3]) / SQ2], 1)


def grad(u):
    return iR(strain_hat(R(u), u.shape[-1]), u.shape[-1])


def div(s):
    return iR(div_hat(R(s), s.shape[-1]), s.shape[-1])


def lame(E, nu=0.3):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def iso(lam, mu):
    """Lame fields [B,1,n,n,n] -> stiffness matrices [B,6,6,n,n,n]"""
    C = torch.zeros(lam.shape[0], 6, 6, *lam.shape[2:], device=lam.device, dtype=lam.dtype)
    for i in range(3):
        for j in range(3):
            C[:, i, j] = lam[:, 0]
        C[:, i, i] = lam[:, 0] + 2 * mu[:, 0]; C[:, i + 3, i + 3] = 2 * mu[:, 0]
    return C


class Quad:
    """stiffness [B,6,6,pn,pn,pn] on a grid finer than the solution grid"""

    def __init__(self, C):
        self.C = C; self.pn = C.shape[-1]


def _nyq(n, device, dtype):
    h = n // 2; m = torch.ones(n, n, h + 1, device=device, dtype=dtype); m[h] = 0; m[:, h] = 0; m[:, :, h] = 0
    return m


def pad_hat(Q, n, pn):
    """spectrum on the n grid -> spectrum on the pn grid (zero padding, Nyquist planes dropped), same field values"""
    h = n // 2; Q = Q * _nyq(n, Q.device, Q.real.dtype)
    Z = torch.zeros(*Q.shape[:-3], pn, pn, pn // 2 + 1, dtype=Q.dtype, device=Q.device)
    Z[..., :h, :h, :h + 1] = Q[..., :h, :h, :]; Z[..., pn - h:, :h, :h + 1] = Q[..., h:, :h, :]
    Z[..., :h, pn - h:, :h + 1] = Q[..., :h, h:, :]; Z[..., pn - h:, pn - h:, :h + 1] = Q[..., h:, h:, :]
    return Z * (pn / n) ** 3


def cut_hat(Q, pn, n):
    """spectrum on the pn grid -> spectrum on the n grid (ideal low-pass)"""
    h = n // 2
    a = torch.cat([Q[..., :h, :, :h + 1], Q[..., pn - h:, :, :h + 1]], -3)
    return torch.cat([a[..., :, :h, :], a[..., :, pn - h:, :]], -2) * _nyq(n, Q.device, Q.real.dtype) * (n / pn) ** 3


def lowpass(f, n_out):
    n = f.shape[-1]
    return f if n == n_out else iR(cut_hat(R(f), n, n_out), n_out)


def upsample(f, n):
    m = f.shape[-1]
    return f if n == m else iR(pad_hat(R(f), m, n), n)


def stress(e, C):
    if torch.is_tensor(C):
        return torch.einsum("bijxyz,bjxyz->bixyz", C, e)
    lam, mu = C
    tr = e[:, 0:1] + e[:, 1:2] + e[:, 2:3]
    return torch.cat([lam * tr + 2 * mu * e[:, :3], 2 * mu * e[:, 3:]], 1)


def force_hat(U, C, n):
    """Fourier coefficients of div(stress(grad u)) for displacement coefficients U on the n grid"""
    E = strain_hat(U, n)
    if isinstance(C, Quad):
        S = cut_hat(R(stress(iR(pad_hat(E, n, C.pn), C.pn), C.C)), C.pn, n)
    else:
        S = R(stress(iR(E, n), C))
    return div_hat(S, n)


def apply_K(u, C):
    """K u = -div(stress(grad u)) in real space"""
    n = u.shape[-1]
    return -iR(force_hat(R(u), C, n), n)


@torch.no_grad()
def tight_speed(C, n, B, device, dtype=torch.float32, iters=20, safety=0.6, margin=1.1):
    """Speed c such that the time step cfl / (n c) with cfl = 0.3 equals `safety` times the leapfrog stability limit
    2 / sqrt(lambda_max(K)) of this operator (power iteration): one rule for the reference, the classical rules and
    the learned operators."""
    x = torch.randn(B, 3, n, n, n, device=device, dtype=dtype)
    for _ in range(iters):
        x = x / x.flatten(1).norm(dim=1).view(-1, 1, 1, 1, 1)
        x = apply_K(x, C)
    lam = margin * x.flatten(1).norm(dim=1).amax().item()
    return 0.3 * math.sqrt(lam) / (2.0 * safety * n)


def ricker(t, f0):
    a = (math.pi * f0 * (t - 1.2 / f0)) ** 2
    return ((1 - 2 * a) * torch.exp(-a)).view(-1, 1, 1, 1, 1)


def steps_per_frame(n, cmax, dt_frame, cfl=0.3):
    return math.ceil(dt_frame / (cfl / (n * cmax)))


def rollout(u, v, C, frames, dt_frame, cmax, force=None, f0=None, t0=0.0, keep=None):
    """Leapfrog over `frames` stored intervals; returns [B, frames, 6, n, n, n] of (v, u) (or the stacked results of
    `keep`).  force [B,3,n,n,n] times ricker(t, f0) is a body force."""
    n = u.shape[-1]; sub = steps_per_frame(n, cmax, dt_frame); dt = dt_frame / sub
    keep = keep or (lambda q: q)
    Fh = None if force is None else R(force)
    acc = (lambda U, t: force_hat(U, C, n)) if Fh is None else (lambda U, t: force_hat(U, C, n) + Fh * ricker(t, f0))
    U, V = R(u), R(v)
    out, t, Vh = [], t0, V + 0.5 * dt * acc(U, t0)
    for k in range(frames):
        for s in range(sub):
            U = U + dt * Vh; t = t + dt; G = acc(U, t)
            if s == sub - 1:
                out.append(keep(torch.cat([iR(Vh + 0.5 * dt * G, n), iR(U, n)], 1)))
            Vh = Vh + dt * G
    return torch.stack(out, 1)
