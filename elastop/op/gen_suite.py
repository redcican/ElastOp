"""Test suites for the operator-predicting model: problems it was not trained on, in the file layout of gen_src.py
(fields.npy, medium.npy, force.npy, meta.npz), so the same reader and evaluation apply.

    --media   grf (two phases, training family of the first corpus) | levels (3-6 stiffness levels cut from one random
              field) | smooth (continuous variation) | disks | laminate | three (three phases) | voronoi (grains, many levels)
    --load    source (band-limited body force, Ricker in time; training loading) | impact (localised force patch,
              Ricker in time) | mixed (source or impact, drawn per batch) | velocity (initial-value problem:
              band-limited initial velocity, no force)
    --width_range  interface width in fine pixels drawn per batch (log-uniform) instead of the fixed --width
    --domain  L: cell of L x L unit cells at the same resolution per unit length (nf, stored grid and the largest
              force wavenumber scale with L).  Solved on the unit cell with the stiffness divided by L^2, which is the
              same problem in scaled coordinates; the stored medium is the physical one.
    --kappa, --t_total, --frames as in gen_src.py (longer horizons, higher contrast)
"""
import argparse, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=64); p.add_argument("--per", type=int, default=2); p.add_argument("--batch", type=int, default=16)
p.add_argument("--media", default="grf"); p.add_argument("--load", default="source"); p.add_argument("--domain", type=int, default=1)
p.add_argument("--frames", type=int, default=25); p.add_argument("--t_total", type=float, default=3.2)
p.add_argument("--kappa", type=float, nargs=2, default=[1.5, 20.0]); p.add_argument("--ell", type=float, nargs=2, default=[6.0, 16.0])
p.add_argument("--f0", type=float, nargs=2, default=[1.0, 2.0]); p.add_argument("--kmax", type=int, default=4); p.add_argument("--width", type=float, default=4.0); p.add_argument("--width_range", type=float, nargs=2, default=None)
p.add_argument("--seed", type=int, default=1000); p.add_argument("--device", default="cuda:0"); p.add_argument("--out", required=True)
a = p.parse_args()
dev, L = a.device, a.domain
nf, NS = 512 * L, 128 * L
os.makedirs(a.out, exist_ok=True)
om = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(a.out, name), mode="w+", dtype=dt, shape=shape)
F = om("fields.npy", (a.n, a.frames + 1, NS, NS, 4), np.float32); M = om("medium.npy", (a.n // a.per, nf, nf), np.float16); Q = om("force.npy", (a.n, NS, NS, 2), np.float32)
U = lambda b, lo, hi, gen, log=False: (torch.exp(math.log(lo) + torch.rand(b, device=dev, generator=gen) * (math.log(hi) - math.log(lo))) if log else lo + torch.rand(b, device=dev, generator=gen) * (hi - lo))
ar = torch.arange(nf, device=dev, dtype=torch.float32)
X, Y = torch.meshgrid(ar, ar, indexing="ij")
pd = lambda d: torch.minimum(d.abs(), nf - d.abs())                                      # periodic distance in pixels


def grf(m, gen, ell):
    k = 2.0 * math.pi * torch.fft.fftfreq(nf, d=1.0, device=dev)
    k2 = (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2).unsqueeze(0)
    g = torch.fft.ifft2(torch.fft.fft2(torch.randn(m, nf, nf, device=dev, generator=gen)) * torch.exp(-0.25 * k2 * ell.view(-1, 1, 1) ** 2)).real
    return g / g.flatten(1).std(dim=1).view(-1, 1, 1)


def blur(q, sigma):
    k = 2.0 * math.pi * torch.fft.fftfreq(nf, d=1.0, device=dev)
    return torch.fft.ifft2(torch.fft.fft2(q) * torch.exp(-0.5 * sigma ** 2 * (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2))).real


def media(m, gen, ell, frac):
    """[m, nf, nf] in (-1, 1): +1 inclusion phase, -1 matrix (before the random sign); interface about a.width pixels wide"""
    if a.media in ("grf", "three", "levels", "smooth"):
        g = grf(m, gen, ell); sl = (ell / a.width).view(-1, 1, 1)
        q = lambda f: torch.stack([torch.quantile(g[i].flatten()[::5], 1.0 - f[i]) for i in range(m)]).view(-1, 1, 1)
        if a.media == "grf":
            return torch.tanh((g - q(frac)) * sl)
        if a.media == "smooth":                                                   # continuous, saturating more or less
            return torch.tanh(g * U(m, 0.5, 2.0, gen, True).view(-1, 1, 1))
        if a.media == "levels":                                                   # 3-6 levels spanning the full contrast, random thresholds
            out = []
            for i in range(m):
                nl = int(torch.randint(3, 7, (1,), device=dev, generator=gen))
                th = torch.quantile(g[i].flatten()[::5], torch.sort(0.05 + 0.9 * torch.rand(nl - 1, device=dev, generator=gen)).values)
                lev = torch.rand(nl, device=dev, generator=gen); lev = 2 * (lev - lev.min()) / (lev.max() - lev.min()) - 1
                out.append(lev[0] + sum((lev[j + 1] - lev[j]) * 0.5 * (1 + torch.tanh((g[i] - th[j]) * sl[i])) for j in range(nl - 1)))
            return torch.stack(out)
        return 0.5 * (torch.tanh((g - q(frac)) * sl) + torch.tanh((g - q(0.5 * frac)) * sl))                       # levels -1, 0, +1
    out = []
    for i in range(m):
        l = ell[i].item()
        if a.media == "disks":
            nd = max(1, int(frac[i].item() * nf * nf / (math.pi * l * l)))
            c = torch.rand(nd, 2, device=dev, generator=gen) * nf; R = l * U(nd, 0.75, 1.25, gen)
            sd = torch.full((nf, nf), 1e9, device=dev)
            for j in range(0, nd, 64):
                d = (pd(X.unsqueeze(-1) - c[j:j + 64, 0]) ** 2 + pd(Y.unsqueeze(-1) - c[j:j + 64, 1]) ** 2).sqrt() - R[j:j + 64]
                sd = torch.minimum(sd, d.amin(-1))
            out.append(torch.tanh(-1.4 * sd / a.width))
        elif a.media == "laminate":
            kk = nf / (3.0 * l * U(1, 1.0, 1.5, gen).item())                    # layer period 3-4.5 ell, so that the layers saturate
            th = U(1, 0.0, math.pi, gen).item()
            ka, kb = round(kk * math.cos(th)), round(kk * math.sin(th))
            if ka == 0 and kb == 0:
                ka = 1
            g = torch.sin(2 * math.pi * (ka * X + kb * Y) / nf); thr = math.cos(math.pi * frac[i].item())
            slope = 2 * math.pi * math.hypot(ka, kb) / nf * math.sqrt(max(1e-3, 1 - thr * thr))
            out.append(torch.tanh((g - thr) / (slope * a.width / 1.4)))
        elif a.media == "voronoi":
            ng = max(4, int(nf * nf / (9.0 * l * l)))
            c = torch.rand(ng, 2, device=dev, generator=gen) * nf; lev = U(ng, -1.0, 1.0, gen)
            best, idx = torch.full((nf, nf), 1e18, device=dev), torch.zeros(nf, nf, dtype=torch.long, device=dev)
            for j in range(0, ng, 64):
                d = pd(X.unsqueeze(-1) - c[j:j + 64, 0]) ** 2 + pd(Y.unsqueeze(-1) - c[j:j + 64, 1]) ** 2
                v, k = d.min(-1); upd = v < best
                best = torch.where(upd, v, best); idx = torch.where(upd, k + j, idx)
            out.append(blur(lev[idx], 0.5 * a.width).clamp(-1, 1))
        else:
            raise ValueError(a.media)
    return torch.stack(out)


def band(b, gen, kmax):
    """smooth random vector field [b, 2, NS, NS], wavenumbers |k| <= kmax L (same physical wavelengths on any domain), zero mean, unit rms"""
    k = torch.fft.fftfreq(NS, d=1.0 / NS, device=dev)
    mask = ((k.view(-1, 1) ** 2 + k.view(1, -1) ** 2).unsqueeze(0) <= (kmax * L).view(-1, 1, 1) ** 2).unsqueeze(1)
    g = torch.fft.ifft2(torch.fft.fft2(torch.randn(b, 2, NS, NS, device=dev, generator=gen)) * mask).real
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    return g / g.flatten(1).std(dim=1).view(-1, 1, 1, 1)


def patch(b, gen):
    """localised force: Gaussian patch (radius 0.03-0.06 of the unit cell) at a random place, random direction; zero mean, unit rms"""
    g = (torch.arange(NS, device=dev, dtype=torch.float32) / NS).view(1, -1)
    c = torch.rand(b, 2, device=dev, generator=gen); sg = U(b, 0.03, 0.06, gen).view(-1, 1) / L; th = U(b, 0.0, 2 * math.pi, gen)
    w = lambda x0: torch.exp(-0.5 * (torch.minimum((g - x0.view(-1, 1)).abs(), 1 - (g - x0.view(-1, 1)).abs()) / sg) ** 2)
    blob = w(c[:, 0]).unsqueeze(2) * w(c[:, 1]).unsqueeze(1)
    f = torch.stack([blob * torch.cos(th).view(-1, 1, 1), blob * torch.sin(th).view(-1, 1, 1)], 1)
    f = f - f.mean(dim=(-2, -1), keepdim=True)
    return f / f.flatten(1).std(dim=1).view(-1, 1, 1, 1)


keys = ("kappa", "f0", "ell", "frac", "sign", "width", "impact")
meta, t0 = {k: [] for k in keys}, time.time()
for s in range(0, a.n, a.batch):
    b = min(a.batch, a.n - s); m = b // a.per
    gen = torch.Generator(device=dev).manual_seed(a.seed * 100003 + s)
    kappa = U(1, a.kappa[0], a.kappa[1], gen, True).item()
    if a.width_range:
        a.width = U(1, a.width_range[0], a.width_range[1], gen, True).item()
    impact = a.load == "impact" or (a.load == "mixed" and torch.rand(1, device=dev, generator=gen).item() < 0.5)
    ell = U(m, a.ell[0], a.ell[1], gen, True); frac = U(m, 0.15, 0.55, gen)
    sign = torch.where(torch.rand(m, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    med = sign.view(-1, 1, 1) * media(m, gen, ell, frac)
    f0 = U(b, a.f0[0], a.f0[1], gen)
    kb = torch.randint(1, a.kmax + 1, (b,), device=dev, generator=gen).float()
    lam, mu = S.lame(kappa ** (0.5 * med.unsqueeze(1).repeat_interleave(a.per, 0)) / L ** 2)
    cmax = (lam + 2 * mu).amax().sqrt().item()
    z = torch.zeros(b, 2, nf, nf, device=dev)
    keep = lambda q: S.lowpass(q, NS).cpu()
    with torch.no_grad():
        if a.load == "velocity":
            v0 = band(b, gen, kb); force = torch.zeros_like(v0)
            y = S.rollout(z, S.upsample(v0, nf), (lam, mu), 1.0, a.frames, a.t_total / a.frames, cmax, keep=keep)
            F[s:s + b, 0, :, :, :2] = v0.permute(0, 2, 3, 1).cpu().numpy(); F[s:s + b, 0, :, :, 2:] = 0.0
        else:
            force = patch(b, gen) if impact else band(b, gen, kb)
            y = S.rollout(z, z, (lam, mu), 1.0, a.frames, a.t_total / a.frames, cmax, force=S.upsample(force, nf), f0=f0, keep=keep)
            F[s:s + b, 0] = 0.0
    F[s:s + b, 1:] = y.permute(0, 1, 3, 4, 2).numpy()
    M[s // a.per:s // a.per + m] = med.cpu().numpy().astype(np.float16); Q[s:s + b] = force.permute(0, 2, 3, 1).cpu().numpy()
    for k, v in zip(keys, (torch.full((b,), kappa), f0.cpu(), ell.repeat_interleave(a.per).cpu(), frac.repeat_interleave(a.per).cpu(), sign.repeat_interleave(a.per).cpu(), torch.full((b,), a.width), torch.full((b,), float(impact)))):
        meta[k].append(v.numpy())
    F.flush(); M.flush(); Q.flush()
    np.savez(os.path.join(a.out, "meta.npz"), done=s + b, t_total=a.t_total, nf=nf, per=a.per, domain=L, load=a.load, media=a.media, **{k: np.concatenate(v) for k, v in meta.items()})
    print(f"{s + b}/{a.n}  kappa {kappa:.2f}  {time.time() - t0:.0f}s  rms v at the end {y[:, -1, :2].pow(2).mean().sqrt():.3f}", flush=True)
