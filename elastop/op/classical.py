"""Classical rules that turn a fine stiffness map into coefficients of a coarse grid (no training): point sampling,
Voigt, Reuss and geometric box averages, an ideal low-pass filter of the log stiffness, and local numerical
homogenisation (a periodic cell problem on a window around every coarse node; window = coarse cell, or larger =
oversampling).  The cell problems reuse the Fourier-Galerkin projector of op/projector.py (Willot stencil, CG).

All rules take s [B,1,nf,nf] (log Young modulus, Poisson ratio 0.3, unit density) and return C [B,3,3,nc,nc].
Coarse node j sits on fine node j * r, r = nf / nc; windows are centred on the node.
"""
import math, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S
from op.projector import Projector, stress as iso_stress


def _box(q, r, w=None):
    """mean over a w x w window centred on every r-th node (periodic); q [B,c,nf,nf]"""
    w = w or r
    q = torch.roll(q, (w // 2, w // 2), (-2, -1))
    q = torch.nn.functional.pad(q, (0, w - r, 0, w - r), mode="circular") if w > r else q
    return torch.nn.functional.avg_pool2d(q, w, stride=r)


def _inv(C):
    return torch.linalg.inv(C.permute(0, 3, 4, 1, 2)).permute(0, 3, 4, 1, 2)


def fine(s):
    return S.iso(*S.lame(torch.exp(s)))


def point(s, r):
    return fine(s[..., ::r, ::r])


def voigt(s, r, w=None):
    return _box(fine(s).flatten(1, 2), r, w).unflatten(1, (3, 3))


def reuss(s, r, w=None):
    return _inv(_box(_inv(fine(s)).flatten(1, 2), r, w).unflatten(1, (3, 3)))


def geometric(s, r, w=None):
    return fine(_box(s, r, w))


def lowpass_log(s, r):
    return fine(S.lowpass(s, s.shape[-1] // r))


@torch.no_grad()
def homogenised(s, r, w=None, tol=1e-4, max_iter=400, chunk=16384, dtype=torch.float32):
    """Effective stiffness of the w x w window around every coarse node under periodic boundary conditions."""
    w = w or r
    B, nf = s.shape[0], s.shape[-1]; nc = nf // r
    q = torch.roll(s, (w // 2, w // 2), (-2, -1))
    q = torch.nn.functional.pad(q, (0, w - r, 0, w - r), mode="circular") if w > r else q
    patches = torch.nn.functional.unfold(q, w, stride=r).transpose(1, 2).reshape(-1, 1, w, w)          # [B nc^2, 1, w, w]
    proj = Projector(w, s.device, dtype)
    out = []
    for i in range(0, patches.shape[0], chunk):
        lam, mu = S.lame(torch.exp(patches[i:i + chunk].to(dtype)))
        lam, mu = lam.repeat_interleave(3, 0), mu.repeat_interleave(3, 0)                                # three unit strains per patch
        E = torch.eye(3, device=s.device, dtype=dtype).repeat(lam.shape[0] // 3, 1).view(-1, 3, 1, 1).expand(-1, -1, w, w)
        op = lambda e: proj.compatible(iso_stress(e, lam, mu))
        b = -op(E); x = torch.zeros_like(b); res = b.clone(); p = res.clone()
        rs = (res * res).sum(dim=(1, 2, 3)); b2 = (b * b).sum(dim=(1, 2, 3)).clamp_min(1e-30)
        for _ in range(max_iter):
            active = rs / b2 >= tol * tol
            if not active.any():
                break
            Ap = op(p)
            al = torch.where(active, rs / (p * Ap).sum(dim=(1, 2, 3)).clamp_min(1e-30), torch.zeros_like(rs)).view(-1, 1, 1, 1)
            x = x + al * p; res = res - al * Ap
            rn = (res * res).sum(dim=(1, 2, 3))
            p = res + torch.where(active, rn / rs.clamp_min(1e-30), torch.zeros_like(rs)).view(-1, 1, 1, 1) * p
            rs = rn
        sig = iso_stress(E + x, lam, mu).mean(dim=(-2, -1))                                              # [3 P, 3]: column j of C per load case j
        out.append(sig.view(-1, 3, 3).transpose(1, 2))
    C = torch.cat(out).view(B, nc, nc, 3, 3)
    C = 0.5 * (C + C.transpose(-1, -2))
    return C.permute(0, 3, 4, 1, 2).to(s.dtype)


@torch.no_grad()
def nonperiodic(s, r, sigma=0.0, tol=1e-5, max_iter=2000, dtype=torch.float64):
    """Non-periodic homogenisation in the sense of Capdeville, Guillot & Marigo (2010), order 0: three elastostatic
    problems on the whole cell (unit mean strains), then C*(x) = F(sigma)(x) F(eps)(x)^-1 with a low-pass filter F
    (ideal filter to the coarse grid; sigma > 0: Gaussian with that standard deviation in coarse cells instead)."""
    B, nf = s.shape[0], s.shape[-1]; nc = nf // r
    proj = Projector(nf, s.device, dtype)
    lam, mu = S.lame(torch.exp(s.to(dtype)))
    lam, mu = lam.repeat_interleave(3, 0), mu.repeat_interleave(3, 0)
    E = torch.eye(3, device=s.device, dtype=dtype).repeat(B, 1).view(-1, 3, 1, 1).expand(-1, -1, nf, nf)
    op = lambda e: proj.compatible(iso_stress(e, lam, mu))
    b = -op(E); x = torch.zeros_like(b); res = b.clone(); p = res.clone()
    rs = (res * res).sum(dim=(1, 2, 3)); b2 = (b * b).sum(dim=(1, 2, 3)).clamp_min(1e-300)
    for _ in range(max_iter):
        if (rs / b2).amax() < tol * tol:
            break
        live = (rs / b2 >= tol * tol).to(dtype)                                 # load cases that have converged are frozen (a batch mixes contrasts)
        Ap = op(p); al = (live * rs / (p * Ap).sum(dim=(1, 2, 3)).clamp_min(1e-300)).view(-1, 1, 1, 1)
        x = x + al * p; res = res - al * Ap; rn = (res * res).sum(dim=(1, 2, 3))
        p = res + (live * rn / rs.clamp_min(1e-300)).view(-1, 1, 1, 1) * p; rs = torch.where(live > 0, rn, rs)
    eps = E + x; sig = iso_stress(eps, lam, mu)
    if sigma > 0:
        k = 2.0 * math.pi * torch.fft.fftfreq(nf, d=1.0, device=s.device, dtype=dtype)
        g = torch.exp(-0.5 * (sigma * r) ** 2 * (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2))
        F = lambda q: torch.fft.ifft2(torch.fft.fft2(q) * g).real[..., ::r, ::r]
    else:
        F = lambda q: S.lowpass(q, nc)
    Fe = F(eps).view(B, 3, 3, nc, nc).permute(0, 3, 4, 2, 1); Fs = F(sig).view(B, 3, 3, nc, nc).permute(0, 3, 4, 2, 1)   # [..., component, load case]
    C = Fs @ torch.linalg.inv(Fe)
    C = 0.5 * (C + C.transpose(-1, -2))
    bad = ~torch.isfinite(C).flatten(-2).all(-1)                               # F(eps) singular at a node: fall back to the point-sampled stiffness there
    nonperiodic.replaced = bad.float().mean().item()
    if bad.any():
        lp, mp = S.lame(torch.exp(s.to(dtype)[..., ::r, ::r]))
        C = torch.where(bad[..., None, None], S.iso(lp, mp).permute(0, 3, 4, 1, 2), C)
    w, V = torch.linalg.eigh(C)                                               # the quotient is not positive definite where F(eps) is close to singular:
    lam1, mu1 = S.lame(torch.exp(s.to(dtype)))                                # keep the eigenvalues within the range of the phases (2 mu and 2 (lam + mu))
    lo, hi = (2 * mu1).flatten(1).amin(1).view(-1, 1, 1, 1), (2 * (lam1 + mu1)).flatten(1).amax(1).view(-1, 1, 1, 1)
    nonperiodic.clipped = ((w < lo) | (w > hi)).any(-1).float().mean().item()
    C = (V * w.clamp(lo, hi).unsqueeze(-2)) @ V.transpose(-1, -2)
    return C.permute(0, 3, 4, 1, 2).to(s.dtype)


def lowpass_stiffness(s, r):
    return S.lowpass(fine(s).flatten(1, 2), s.shape[-1] // r).unflatten(1, (3, 3))


def lowpass_compliance(s, r):
    return _inv(S.lowpass(_inv(fine(s)).flatten(1, 2), s.shape[-1] // r).unflatten(1, (3, 3)))


def gauss_log(s, r, sigma):
    """Gaussian filter of the log stiffness (standard deviation sigma coarse cells), sampled at the coarse nodes"""
    k = 2.0 * math.pi * torch.fft.fftfreq(s.shape[-1], d=1.0, device=s.device)
    g = torch.exp(-0.5 * (sigma * r) ** 2 * (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2))
    return fine(torch.fft.ifft2(torch.fft.fft2(s) * g).real[..., ::r, ::r])


RULES = {"non-periodic homogenisation": nonperiodic, "non-periodic homogenisation, Gauss 0.5": lambda s, r: nonperiodic(s, r, 0.5),
         "non-periodic homogenisation, Gauss 1": lambda s, r: nonperiodic(s, r, 1.0),
         "non-periodic homogenisation, Gauss 0.35": lambda s, r: nonperiodic(s, r, 0.35),
         "low-pass stiffness": lowpass_stiffness, "low-pass compliance": lowpass_compliance,
         "Gauss log 0.25": lambda s, r: gauss_log(s, r, 0.25), "Gauss log 0.35": lambda s, r: gauss_log(s, r, 0.35), "Gauss log 0.5": lambda s, r: gauss_log(s, r, 0.5),
         "point-sampled": point, "Voigt": voigt, "Reuss": reuss, "geometric": geometric, "low-pass log": lowpass_log,
         "homogenised": homogenised, "homogenised 2x": lambda s, r: homogenised(s, r, 2 * r), "homogenised 4x": lambda s, r: homogenised(s, r, 4 * r),
         "geometric 2x": lambda s, r: geometric(s, r, 2 * r)}
