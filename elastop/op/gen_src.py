"""Reference corpus for the operator-predicting model: waves driven from rest by a band-limited body force in
two-phase solids whose microstructure is finer than the coarse grids the model will run on.

Per batch: one stiffness contrast and `per` forces for each of batch/per media.  Written, resumable:
    fields.npy  [N, frames + 1, 128, 128, 4]  (v_x, v_y, u_x, u_y), reference low-passed to 128^2, float32
    medium.npy  [N / per, nf, nf]             log stiffness over half the log contrast, in (-1, 1), float16
    force.npy   [N, 128, 128, 2]              spatial pattern of the body force (band-limited), float32
    meta.npz    kappa, f0, ell, frac, sign per trajectory; total time; done
"""
import argparse, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=1024); p.add_argument("--per", type=int, default=2); p.add_argument("--batch", type=int, default=16)
p.add_argument("--nf", type=int, default=512); p.add_argument("--frames", type=int, default=25); p.add_argument("--t_total", type=float, default=3.2)
p.add_argument("--kappa", type=float, nargs=2, default=[1.5, 20.0]); p.add_argument("--ell", type=float, nargs=2, default=[6.0, 16.0])
p.add_argument("--f0", type=float, nargs=2, default=[1.0, 2.0]); p.add_argument("--kmax", type=int, default=4); p.add_argument("--width", type=float, default=4.0)
p.add_argument("--seed", type=int, default=0); p.add_argument("--device", default="cuda:0"); p.add_argument("--out", required=True)
a = p.parse_args()
dev, NS = a.device, 128
os.makedirs(a.out, exist_ok=True)
mp = os.path.join(a.out, "meta.npz")
keys = ("kappa", "f0", "ell", "frac", "sign")
if os.path.exists(mp):
    old = np.load(mp); start = int(old["done"]); meta = {k: [old[k]] for k in keys}
    F = np.load(os.path.join(a.out, "fields.npy"), mmap_mode="r+"); M = np.load(os.path.join(a.out, "medium.npy"), mmap_mode="r+"); Q = np.load(os.path.join(a.out, "force.npy"), mmap_mode="r+")
    print(f"resuming at {start}", flush=True)
else:
    start, meta = 0, {k: [] for k in keys}
    om = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(a.out, name), mode="w+", dtype=dt, shape=shape)
    F = om("fields.npy", (a.n, a.frames + 1, NS, NS, 4), np.float32); M = om("medium.npy", (a.n // a.per, a.nf, a.nf), np.float16); Q = om("force.npy", (a.n, NS, NS, 2), np.float32)


def grf(batch, n, gen, ell):
    k = 2.0 * math.pi * torch.fft.fftfreq(n, d=1.0, device=dev)
    k2 = (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2).unsqueeze(0)
    g = torch.fft.ifft2(torch.fft.fft2(torch.randn(batch, n, n, device=dev, generator=gen)) * torch.exp(-0.25 * k2 * ell.view(-1, 1, 1) ** 2)).real
    return g / g.flatten(1).std(dim=1).view(-1, 1, 1)


def band(batch, gen, kmax):
    """smooth random vector field [batch, 2, NS, NS] with wavenumbers |k| <= kmax (per sample), zero mean, unit rms"""
    k = torch.fft.fftfreq(NS, d=1.0 / NS, device=dev)
    mask = ((k.view(-1, 1) ** 2 + k.view(1, -1) ** 2).unsqueeze(0) <= kmax.view(-1, 1, 1) ** 2).unsqueeze(1)
    g = torch.fft.ifft2(torch.fft.fft2(torch.randn(batch, 2, NS, NS, device=dev, generator=gen)) * mask).real
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    return g / g.flatten(1).std(dim=1).view(-1, 1, 1, 1)


U = lambda b, lo, hi, gen, log=False: (torch.exp(math.log(lo) + torch.rand(b, device=dev, generator=gen) * (math.log(hi) - math.log(lo))) if log else lo + torch.rand(b, device=dev, generator=gen) * (hi - lo))
t0 = time.time()
for s in range(start, a.n, a.batch):
    b = min(a.batch, a.n - s); m = b // a.per
    gen = torch.Generator(device=dev).manual_seed(a.seed * 100003 + s)
    kappa = U(1, a.kappa[0], a.kappa[1], gen, True).item()
    ell = U(m, a.ell[0], a.ell[1], gen, True)
    g = grf(m, a.nf, gen, ell); frac = U(m, 0.15, 0.55, gen)
    thr = torch.stack([torch.quantile(g[i].flatten()[::5], 1.0 - frac[i]) for i in range(m)])
    sign = torch.where(torch.rand(m, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    med = sign.view(-1, 1, 1) * torch.tanh((g - thr.view(-1, 1, 1)) / (a.width / ell).view(-1, 1, 1))                 # [m, nf, nf]
    f0 = U(b, a.f0[0], a.f0[1], gen)
    force = band(b, gen, torch.randint(1, a.kmax + 1, (b,), device=dev, generator=gen).float())
    lam, mu = S.lame(kappa ** (0.5 * med.unsqueeze(1).repeat_interleave(a.per, 0)))
    cmax = (lam + 2 * mu).amax().sqrt().item()
    keep = lambda q: S.lowpass(q, NS).cpu()
    with torch.no_grad():
        y = S.rollout(torch.zeros(b, 2, a.nf, a.nf, device=dev), torch.zeros(b, 2, a.nf, a.nf, device=dev), (lam, mu), 1.0, a.frames, a.t_total / a.frames, cmax,
                      force=S.upsample(force, a.nf), f0=f0, keep=keep)
    F[s:s + b, 0] = 0.0; F[s:s + b, 1:] = y.permute(0, 1, 3, 4, 2).numpy()
    M[s // a.per:s // a.per + m] = med.cpu().numpy().astype(np.float16); Q[s:s + b] = force.permute(0, 2, 3, 1).cpu().numpy()
    for k, v in zip(keys, (torch.full((b,), kappa), f0.cpu(), ell.repeat_interleave(a.per).cpu(), frac.repeat_interleave(a.per).cpu(), sign.repeat_interleave(a.per).cpu())):
        meta[k].append(v.numpy())
    F.flush(); M.flush(); Q.flush()
    np.savez(mp, done=s + b, t_total=a.t_total, nf=a.nf, per=a.per, **{k: np.concatenate(v) for k, v in meta.items()})
    print(f"{s + b}/{a.n}  kappa {kappa:.2f}  {time.time() - t0:.0f}s  rms v at the end {y[:, -1, :2].pow(2).mean().sqrt():.3f}", flush=True)
