"""Three-dimensional reference corpus and test suites for the operator-predicting model: waves driven from rest by
a body force in heterogeneous solids on a periodic cube, solved on a fine grid (default 128^3) and stored low-passed
to the coarse grid (default 32^3).

    --media   grf (two phases cut from a random field) | levels (3-6 stiffness levels) | mix (one of the two per
              batch) | spheres (inclusions; kept for testing)
    --load    source (band-limited force pattern) | impact (localised force) | mixed (one of the two per batch)
Written, resumable:
    fields.npy  [N, frames + 1, ns, ns, ns, 6]  (v, u) low-passed, float32
    medium.npy  [N / per, nf, nf, nf]           log stiffness over half the log contrast, in (-1, 1), float16
    force.npy   [N, ns, ns, ns, 3]              spatial pattern of the body force, float32
    meta.npz    kappa, f0, ell, frac, sign, width, impact, levels per trajectory; t_total, nf, per, done
"""
import argparse, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op3 import spectral as S

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=400); p.add_argument("--per", type=int, default=2); p.add_argument("--batch", type=int, default=4)
p.add_argument("--nf", type=int, default=128); p.add_argument("--ns", type=int, default=32); p.add_argument("--frames", type=int, default=20); p.add_argument("--t_total", type=float, default=2.56)
p.add_argument("--kappa", type=float, nargs=2, default=[1.5, 20.0]); p.add_argument("--ell", type=float, nargs=2, default=[3.0, 8.0])
p.add_argument("--f0", type=float, nargs=2, default=[1.0, 2.0]); p.add_argument("--kmax", type=int, default=4); p.add_argument("--width", type=float, nargs=2, default=[1.5, 3.0])
p.add_argument("--media", default="mix"); p.add_argument("--load", default="mixed"); p.add_argument("--cfl", type=float, default=0.25)
p.add_argument("--seed", type=int, default=0); p.add_argument("--device", default="cuda:0"); p.add_argument("--out", required=True)
p.add_argument("--redo", type=int, nargs="*", default=None, help="regenerate only the batches that start at these indices (same random numbers), leave the rest")
a = p.parse_args()
dev, nf, NS = a.device, a.nf, a.ns
os.makedirs(a.out, exist_ok=True)
mp = os.path.join(a.out, "meta.npz")
keys = ("kappa", "f0", "ell", "frac", "sign", "width", "impact", "levels")
if os.path.exists(mp):
    old = np.load(mp); start = int(old["done"]); meta = {k: [old[k]] for k in keys}
    F = np.load(os.path.join(a.out, "fields.npy"), mmap_mode="r+"); M = np.load(os.path.join(a.out, "medium.npy"), mmap_mode="r+"); Q = np.load(os.path.join(a.out, "force.npy"), mmap_mode="r+")
    print(f"resuming at {start}", flush=True)
else:
    start, meta = 0, {k: [] for k in keys}
    om = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(a.out, name), mode="w+", dtype=dt, shape=shape)
    F = om("fields.npy", (a.n, a.frames + 1, NS, NS, NS, 6), np.float32); M = om("medium.npy", (a.n // a.per, nf, nf, nf), np.float16); Q = om("force.npy", (a.n, NS, NS, NS, 3), np.float32)
U = lambda b, lo, hi, gen, log=False: (torch.exp(math.log(lo) + torch.rand(b, device=dev, generator=gen) * (math.log(hi) - math.log(lo))) if log else lo + torch.rand(b, device=dev, generator=gen) * (hi - lo))
V5 = lambda q: q.view(-1, 1, 1, 1)


def k2(n, d):
    k = 2.0 * math.pi * torch.fft.fftfreq(n, d=d, device=dev)
    return k.view(-1, 1, 1) ** 2 + k.view(1, -1, 1) ** 2 + k.view(1, 1, -1) ** 2


def grf(m, gen, ell):
    g = torch.fft.ifftn(torch.fft.fftn(torch.randn(m, nf, nf, nf, device=dev, generator=gen), dim=S.D3) * torch.exp(-0.25 * k2(nf, 1.0).unsqueeze(0) * V5(ell) ** 2), dim=S.D3).real
    return g / V5(g.flatten(1).std(dim=1))


def media(kind, m, gen, ell, frac, width):
    """[m, nf, nf, nf] in (-1, 1), interfaces about `width` voxels wide; number of levels per medium"""
    if kind in ("grf", "levels"):
        g = grf(m, gen, ell); sl = ell / width; out, nl = [], []
        for i in range(m):
            sub = g[i].flatten()[::7]
            if kind == "grf":
                out.append(torch.tanh((g[i] - torch.quantile(sub, 1.0 - frac[i])) * sl[i])); nl.append(2)
            else:
                n_lev = int(torch.randint(3, 7, (1,), device=dev, generator=gen))
                th = torch.quantile(sub, torch.sort(0.05 + 0.9 * torch.rand(n_lev - 1, device=dev, generator=gen)).values)
                lev = torch.rand(n_lev, device=dev, generator=gen); lev = 2 * (lev - lev.min()) / (lev.max() - lev.min()) - 1
                out.append(lev[0] + sum((lev[j + 1] - lev[j]) * 0.5 * (1 + torch.tanh((g[i] - th[j]) * sl[i])) for j in range(n_lev - 1))); nl.append(n_lev)
        return torch.stack(out), nl
    if kind == "spheres":
        ar = torch.arange(nf, device=dev, dtype=torch.float32); pd = lambda d: torch.minimum(d.abs(), nf - d.abs()); out = []
        for i in range(m):
            rad = 1.5 * ell[i].item(); nd = max(1, int(frac[i].item() * nf ** 3 / (4.19 * rad ** 3)))
            c = torch.rand(nd, 3, device=dev, generator=gen) * nf; Rr = rad * U(nd, 0.75, 1.25, gen)
            sd = torch.full((nf, nf, nf), 1e9, device=dev)
            for j in range(nd):
                d = (pd(ar - c[j, 0]).view(-1, 1, 1) ** 2 + pd(ar - c[j, 1]).view(1, -1, 1) ** 2 + pd(ar - c[j, 2]).view(1, 1, -1) ** 2).sqrt() - Rr[j]
                sd = torch.minimum(sd, d)
            out.append(torch.tanh(-1.4 * sd / width))
        return torch.stack(out), [2] * m
    raise ValueError(kind)


def band(b, gen, kmax):
    """smooth random vector field [b, 3, NS, NS, NS], wavenumbers |k| <= kmax (per sample), zero mean, unit rms"""
    k = torch.fft.fftfreq(NS, d=1.0 / NS, device=dev)                                         # integer wavenumbers, exact comparison
    mask = ((k.view(-1, 1, 1) ** 2 + k.view(1, -1, 1) ** 2 + k.view(1, 1, -1) ** 2).unsqueeze(0) <= V5(kmax) ** 2 + 0.5).unsqueeze(1)
    g = torch.fft.ifftn(torch.fft.fftn(torch.randn(b, 3, NS, NS, NS, device=dev, generator=gen), dim=S.D3) * mask, dim=S.D3).real
    g = g - g.mean(dim=S.D3, keepdim=True)
    return g / g.flatten(1).std(dim=1).view(-1, 1, 1, 1, 1)


def patch(b, gen):
    """localised force: Gaussian blob (radius 0.05-0.09 of the cell) at a random place, random direction; zero mean, unit rms"""
    g = (torch.arange(NS, device=dev, dtype=torch.float32) / NS).view(1, -1)
    c = torch.rand(b, 3, device=dev, generator=gen); sg = U(b, 0.05, 0.09, gen).view(-1, 1)
    w = lambda x0: torch.exp(-0.5 * (torch.minimum((g - x0.view(-1, 1)).abs(), 1 - (g - x0.view(-1, 1)).abs()) / sg) ** 2)
    blob = w(c[:, 0]).view(b, NS, 1, 1) * w(c[:, 1]).view(b, 1, NS, 1) * w(c[:, 2]).view(b, 1, 1, NS)
    d = torch.randn(b, 3, device=dev, generator=gen); d = d / d.norm(dim=1, keepdim=True)
    f = blob.unsqueeze(1) * d.view(b, 3, 1, 1, 1)
    f = f - f.mean(dim=S.D3, keepdim=True)
    return f / f.flatten(1).std(dim=1).view(-1, 1, 1, 1, 1)


t0 = time.time()
for s in (range(start, a.n, a.batch) if a.redo is None else a.redo):
    b = min(a.batch, a.n - s); m = b // a.per
    gen = torch.Generator(device=dev).manual_seed(a.seed * 100003 + s)
    kappa = U(1, a.kappa[0], a.kappa[1], gen, True).item(); width = U(1, a.width[0], a.width[1], gen, True).item()
    ell = U(m, a.ell[0], a.ell[1], gen, True); frac = U(m, 0.15, 0.55, gen)
    sign = torch.where(torch.rand(m, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    kind = a.media if a.media != "mix" else ("grf" if torch.rand(1, device=dev, generator=gen).item() < 0.5 else "levels")
    impact = a.load == "impact" or (a.load == "mixed" and torch.rand(1, device=dev, generator=gen).item() < 0.5)
    med, nl = media(kind, m, gen, ell, frac, width); med = V5(sign) * med
    f0 = U(b, a.f0[0], a.f0[1], gen)
    kb = torch.randint(1, a.kmax + 1, (b,), device=dev, generator=gen).float()
    force = patch(b, gen) if impact else band(b, gen, kb)
    lam, mu = S.lame(kappa ** (0.5 * med.unsqueeze(1).repeat_interleave(a.per, 0)))
    cmax = (lam + 2 * mu).amax().sqrt().item() * 0.3 / a.cfl                 # time step cfl / (nf c): cfl 0.25 is 68 % of the stability limit in 3D
    z = torch.zeros(b, 3, nf, nf, nf, device=dev)
    with torch.no_grad():
        y = S.rollout(z, z, (lam, mu), a.frames, a.t_total / a.frames, cmax, force=S.upsample(force, nf), f0=f0, keep=lambda q: S.lowpass(q, NS).cpu())
    F[s:s + b, 0] = 0.0; F[s:s + b, 1:] = y.permute(0, 1, 3, 4, 5, 2).numpy()
    M[s // a.per:s // a.per + m] = med.cpu().numpy().astype(np.float16); Q[s:s + b] = force.permute(0, 2, 3, 4, 1).cpu().numpy()
    rep = lambda q: q.repeat_interleave(a.per).cpu()
    for k, v in zip(keys, (torch.full((b,), kappa), f0.cpu(), rep(ell), rep(frac), rep(sign), torch.full((b,), width), torch.full((b,), float(impact)), rep(torch.tensor(nl, dtype=torch.float32)))):
        meta[k].append(v.numpy())
    F.flush(); M.flush(); Q.flush()
    if a.redo is not None:
        print(f"redone batch at {s}: rms v at the end {y[:, -1, :3].pow(2).mean().sqrt():.3f}", flush=True); continue
    np.savez(mp, done=s + b, t_total=a.t_total, nf=nf, per=a.per, media=a.media, load=a.load, **{k: np.concatenate(v) for k, v in meta.items()})
    print(f"{s + b}/{a.n}  kappa {kappa:.2f}  {kind}  {'impact' if impact else 'source'}  {time.time() - t0:.0f}s  rms v at the end {y[:, -1, :3].pow(2).mean().sqrt():.3f}", flush=True)
