"""Pseudo-spectral elastodynamics on a periodic cell (collocated grid, leapfrog in time), differentiable.

State: displacement u and velocity v, [B,2,n,n]; strain in Mandel form (e_xx, e_yy, sqrt2 e_xy).  The material enters
through a stiffness (either the two Lame fields or a full 3x3 matrix per node) and an inverse density per node, so
the same routine is the reference solver (fine grid, true medium) and the coarse model (coarse grid, predicted
coefficients).  No spatial dispersion; the time step is bounded by the largest wave speed.
"""
import math
import torch

SQ2 = math.sqrt(2.0)
_k = {}


def waves(n, dtype, device):
    key = (n, dtype, str(device))
    if key not in _k:
        k = 2 * math.pi * torch.fft.fftfreq(n, d=1.0 / n, device=device).to(dtype); k[n // 2] = 0.0
        _k[key] = (k.view(-1, 1), k.view(1, -1))
    return _k[key]


def grad(u):
    kx, ky = waves(u.shape[-1], u.dtype, u.device); U = torch.fft.fft2(u)
    dx, dy = torch.fft.ifft2(1j * kx * U).real, torch.fft.ifft2(1j * ky * U).real
    return torch.stack([dx[:, 0], dy[:, 1], (dx[:, 1] + dy[:, 0]) / SQ2], 1)


def div(s):
    kx, ky = waves(s.shape[-1], s.dtype, s.device); S = torch.fft.fft2(s)
    return torch.stack([torch.fft.ifft2(1j * kx * S[:, 0] + 1j * ky * S[:, 2] / SQ2).real, torch.fft.ifft2(1j * kx * S[:, 2] / SQ2 + 1j * ky * S[:, 1]).real], 1)


def lame(E, nu=0.3):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def iso(lam, mu):
    """Lame fields [B,1,n,n] -> stiffness matrices [B,3,3,n,n]"""
    z = torch.zeros_like(lam)
    return torch.stack([torch.cat([lam + 2 * mu, lam, z], 1), torch.cat([lam, lam + 2 * mu, z], 1), torch.cat([z, z, 2 * mu], 1)], 1)


class StencilOp:
    """Symmetric positive semi-definite stiffness operator on the coarse strain field, sigma = A^T A eps, with
    (A eps)(x) = sum_d A_d(x) eps(x + d) over a k x k stencil of nodes.  A [B, m, 3, k*k, n, n].  A per-node stiffness
    matrix is the case k = 1; larger stencils couple neighbouring nodes (strain-gradient and non-local elasticity
    are special cases) while the elastic energy |A eps|^2 / 2 stays non-negative by construction."""

    def __init__(self, A, k):
        self.A, r = A, k // 2
        self.off = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1)]

    def apply(self, e):
        E = torch.stack([torch.roll(e, (-i, -j), (-2, -1)) for i, j in self.off], 2)               # eps(x + d), [B,3,K,n,n]
        Z = torch.einsum("bmckxy,bmxy->bckxy", self.A, torch.einsum("bmckxy,bckxy->bmxy", self.A, E))
        return sum(torch.roll(Z[:, :, q], (i, j), (-2, -1)) for q, (i, j) in enumerate(self.off))


class GradOp:
    """Strain-gradient form of the same idea: sigma = A^T A eps with A eps = A0 eps + A1 d_x eps + A2 d_y eps
    (spectral derivatives), A [B, m, 3, 3, n, n] with the last-but-two index over (identity, d_x, d_y)."""

    def __init__(self, A):
        self.A = A

    def apply(self, e):
        kx, ky = waves(e.shape[-1], e.dtype, e.device)
        dx = lambda q: torch.fft.ifft2(1j * kx * torch.fft.fft2(q)).real
        dy = lambda q: torch.fft.ifft2(1j * ky * torch.fft.fft2(q)).real
        E = torch.stack([e, dx(e), dy(e)], 2)                                                       # [B,3,3,n,n]
        Z = torch.einsum("bmckxy,bmxy->bckxy", self.A, torch.einsum("bmckxy,bckxy->bmxy", self.A, E))
        return Z[:, :, 0] - dx(Z[:, :, 1]) - dy(Z[:, :, 2])


class GreenOp:
    """Per-node stiffness plus a resolved-scattering term:  sigma = A eps + B^T Gamma0 (B eps).

    Gamma0 = grad K0^-1 grad^T is the Green operator of a homogeneous reference medium on the coarse grid (a fixed
    Fourier multiplier, positive semi-definite), A [B,3,3,n,n] symmetric positive definite, B [B,3,3,n,n] free.
    Motivation: to second order in the contrast, the static-condensation operator is the fully relaxed medium
    (local) plus the part of the relaxation that the coarse grid carries itself, delta C Gamma0(in band) delta C;
    that second part is what makes the ideal operator depend on the wavenumber, and it costs one more transform
    pair on the coarse grid.  B = 0 is the per-node model."""

    def __init__(self, A, Bm, lam0=None, mu0=None):
        self.A, self.B = A, Bm
        if lam0 is None:
            lam0, mu0 = lame(torch.ones((), device=A.device, dtype=A.dtype))
        self.mu0, self.c = mu0, (lam0 + mu0) / (lam0 + 2 * mu0)

    def gamma(self, tau):
        n = tau.shape[-1]; kx, ky = waves(n, tau.dtype, tau.device); k2 = kx ** 2 + ky ** 2
        ok = k2 > 0; k2s = torch.where(ok, k2, torch.ones_like(k2))
        T = torch.fft.fft2(tau)
        F0, F1 = -(1j * kx * T[:, 0] + 1j * ky * T[:, 2] / SQ2), -(1j * kx * T[:, 2] / SQ2 + 1j * ky * T[:, 1])      # -div tau
        kr = (kx * F0 + ky * F1) / k2s
        U0, U1 = (F0 - self.c * kx * kr) / (self.mu0 * k2s) * ok, (F1 - self.c * ky * kr) / (self.mu0 * k2s) * ok   # K0^-1
        return torch.fft.ifft2(torch.stack([1j * kx * U0, 1j * ky * U1, (1j * kx * U1 + 1j * ky * U0) / SQ2], 1)).real

    def apply(self, e):
        t = torch.einsum("bijxy,bjxy->bixy", self.B, e)
        return torch.einsum("bijxy,bjxy->bixy", self.A, e) + torch.einsum("bjixy,bjxy->bixy", self.B, self.gamma(t))


class QuadOp:
    """Stiffness given on a grid p times finer than the solution grid: sigma = P[C (I eps)] (interpolate the strain,
    multiply, low-pass).  The product is free of aliasing for p >= 2, the unknowns and the time step stay those of
    the coarse grid.  C [B,3,3,pn,pn] symmetric positive definite per node, so the operator is too."""

    def __init__(self, C):
        self.C = C

    def __getattr__(self, name):                                  # size of the finer grid, also when C is itself an operator (stencil on the finer grid)
        if name == "pn":
            return (self.C if torch.is_tensor(self.C) else self.C.A).shape[-1]
        raise AttributeError(name)

    def apply(self, e):
        n = e.shape[-1]
        return lowpass(stress(upsample(no_nyquist(e), self.pn), self.C), n)   # interpolation and filter exclude the Nyquist modes, as in rollout_fast: transposes of each other


class RelaxOp(QuadOp):
    """QuadOp plus an explicit relaxation of the stress that leaves the coarse band on the finer grid:
        sigma = P[C (I eps + eps(w))],   w = `iters` Richardson steps for  Q div(C (I eps + eps(w))) = 0
    with the constant medium C0 = c0 I as preconditioner, c0 >= the largest eigenvalue of C.  The Richardson iterates
    approach the inverse of the sub-band operator from below, so the result lies between the exact static
    condensation of the sub-band (symmetric positive) and QuadOp: symmetric positive by construction."""

    def __init__(self, C, iters=1, margin=1.05):
        super().__init__(C); self.iters = iters
        self.c0 = (margin * torch.linalg.eigvalsh(C.detach().permute(0, 3, 4, 1, 2))[..., -1].flatten(1).amax(1)).view(-1, 1, 1, 1)

    def apply(self, e):
        n, pn = e.shape[-1], self.pn
        kx, ky = waves(pn, e.dtype, e.device); k2 = kx ** 2 + ky ** 2; k2s = torch.where(k2 > 0, k2, torch.ones_like(k2))
        E = upsample(e, pn); w_hat, ew = 0.0, 0.0
        for _ in range(self.iters):
            tau = stress(E + ew, self.C); tau = tau - upsample(lowpass(tau, n), pn)              # the part outside the coarse band
            Th = torch.fft.fft2(tau)
            fx, fy = 1j * (kx * Th[:, 0] + ky * Th[:, 2] / SQ2), 1j * (kx * Th[:, 2] / SQ2 + ky * Th[:, 1])     # div tau
            kf = (kx * fx + ky * fy) / (2.0 * k2s)                                                # K0^-1 = (2 / (c0 k^2)) (I - k k^T / (2 k^2))
            w_hat = w_hat + torch.stack([fx - kx * kf, fy - ky * kf], 1) * (2.0 / (self.c0 * k2s)) * (k2 > 0)
            dx, dy = torch.fft.ifft2(1j * kx * w_hat).real, torch.fft.ifft2(1j * ky * w_hat).real
            ew = torch.stack([dx[:, 0], dy[:, 1], (dx[:, 1] + dy[:, 0]) / SQ2], 1)
        return lowpass(stress(E + ew, self.C), n)


def stress(e, C):
    if hasattr(C, "apply"):
        return C.apply(e)
    if torch.is_tensor(C):
        return torch.einsum("bijxy,bjxy->bixy", C, e)
    lam, mu = C
    tr = e[:, 0:1] + e[:, 1:2]
    return torch.cat([lam * tr + 2 * mu * e[:, 0:1], lam * tr + 2 * mu * e[:, 1:2], 2 * mu * e[:, 2:3]], 1)


def ricker(t, f0):
    """band-limited source time function, f0 [B] peak frequency, delayed so that it starts from (almost) zero"""
    a = (math.pi * f0 * (t - 1.2 / f0)) ** 2
    return ((1 - 2 * a) * torch.exp(-a)).view(-1, 1, 1, 1)


def steps_per_frame(n, cmax, dt_frame, cfl=0.3):
    return math.ceil(dt_frame / (cfl / (n * cmax)))


def rollout(u, v, C, rinv, frames, dt_frame, cmax, force=None, f0=None, t0=0.0, keep=None):
    """Advances (u, v) over `frames` stored intervals of length dt_frame; returns [B, frames, 4, n, n] of (v, u)
    (or the stacked results of `keep`).  force [B,2,n,n] times ricker(t, f0) is a body force; t0 is the start time."""
    sub = steps_per_frame(u.shape[-1], cmax, dt_frame); dt = dt_frame / sub
    keep = keep or (lambda q: q)
    if force is None:
        acc = lambda q, t: rinv * div(stress(grad(q), C))
    else:
        acc = lambda q, t: rinv * (div(stress(grad(q), C)) + force * ricker(t, f0))
    out, t, vh = [], t0, v + 0.5 * dt * acc(u, t0)
    for k in range(frames):
        for s in range(sub):
            u = u + dt * vh; t = t + dt; g = acc(u, t)
            if s == sub - 1:
                out.append(keep(torch.cat([vh + 0.5 * dt * g, u], 1)))
            vh = vh + dt * g
    return torch.stack(out, 1)


def rollout_fast(u, v, C, rinv, frames, dt_frame, cmax, force=None, f0=None, t0=0.0, keep=None):
    """Same scheme and result as `rollout`, with the state kept in Fourier space (real transforms): two transforms
    per step for unit density (rinv None or a number), four with an inverse density field, instead of six."""
    n = u.shape[-1]; sub = steps_per_frame(n, cmax, dt_frame); dt = dt_frame / sub
    keep = keep or (lambda q: q)
    kx, ky = waves(n, u.dtype, u.device); ky = ky[:, :n // 2 + 1]
    ikx, iky = 1j * kx, 1j * ky
    R, iR = torch.fft.rfft2, lambda q: torch.fft.irfft2(q, s=(n, n))
    field = torch.is_tensor(rinv)
    Fh = None if force is None else R(force)

    quad = isinstance(C, QuadOp)
    if quad:                                                 # strain spectrum zero-padded to the finer grid, product there, stress spectrum truncated
        pn = C.pn; h = n // 2; p2 = (pn / n) ** 2
        nyq = torch.ones(n, h + 1, device=u.device, dtype=u.dtype); nyq[h, :] = 0; nyq[:, h] = 0

        def up(Eh):
            Z = torch.zeros(*Eh.shape[:-2], pn, pn // 2 + 1, dtype=Eh.dtype, device=Eh.device); Eh = Eh * nyq
            Z[..., :h, :h + 1] = Eh[..., :h, :]; Z[..., pn - h:, :h + 1] = Eh[..., h:, :]
            return torch.fft.irfft2(Z, s=(pn, pn)) * p2

        def down(s_):
            Sh = torch.fft.rfft2(s_)
            return torch.cat([Sh[..., :h, :h + 1], Sh[..., pn - h:, :h + 1]], -2) * nyq / p2

    def acc(U, t):
        Eh = torch.stack([ikx * U[:, 0], iky * U[:, 1], (ikx * U[:, 1] + iky * U[:, 0]) / SQ2], 1)
        Sh = down(stress(up(Eh), C.C)) if quad else R(stress(iR(Eh), C))
        A = torch.stack([ikx * Sh[:, 0] + iky * Sh[:, 2] / SQ2, ikx * Sh[:, 2] / SQ2 + iky * Sh[:, 1]], 1)
        if Fh is not None:
            A = A + Fh * ricker(t, f0)
        return R(rinv * iR(A)) if field else (A if rinv is None else rinv * A)
    U, V = R(u), R(v)
    out, t, Vh = [], t0, V + 0.5 * dt * acc(U, t0)
    for k in range(frames):
        for s in range(sub):
            U = U + dt * Vh; t = t + dt; G = acc(U, t)
            if s == sub - 1:
                out.append(keep(torch.cat([iR(Vh + 0.5 * dt * G), iR(U)], 1)))
            Vh = Vh + dt * G
    return torch.stack(out, 1)


def no_nyquist(f):
    """removes the Nyquist modes of a periodic field [..., n, n] (n even), which the interpolation of the paper excludes"""
    F = torch.fft.fft2(f); h = f.shape[-1] // 2
    F[..., h, :] = 0; F[..., :, h] = 0
    return torch.fft.ifft2(F).real


def lowpass(f, n_out):
    """Ideal low-pass filter and subsampling of a periodic field [..., N, N] to [..., n_out, n_out]."""
    n = f.shape[-1]
    if n == n_out:
        return f
    F = torch.fft.fft2(f)
    h = n_out // 2
    idx = torch.cat([torch.arange(0, h, device=f.device), torch.arange(n - h, n, device=f.device)])
    Fc = F.index_select(-2, idx).index_select(-1, idx)
    Fc[..., h, :] = 0; Fc[..., :, h] = 0
    return torch.fft.ifft2(Fc).real * (n_out / n) ** 2


def upsample(f, n):
    """Fourier interpolation of a periodic field [..., m, m] to [..., n, n]"""
    m = f.shape[-1]
    if n == m:
        return f
    F = torch.fft.fftshift(torch.fft.fft2(f), dim=(-2, -1))
    pad = (n - m) // 2
    F = torch.nn.functional.pad(F, (pad, pad, pad, pad))
    return torch.fft.ifft2(torch.fft.ifftshift(F, dim=(-2, -1))).real * (n / m) ** 2
